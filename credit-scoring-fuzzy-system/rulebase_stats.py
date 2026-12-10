import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# Metrik dasar
# ----------------------------------------------------------------------------


def auc_score(y, s):
    """AUC via statistik Mann-Whitney (ties dihitung rata-rata)."""
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(s)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def roc_points(y, s):
    """Titik ROC (FPR, TPR) dengan penanganan ties lewat nilai skor unik."""
    y = np.asarray(y)
    s = np.asarray(s)
    n1 = y.sum()
    n0 = len(y) - n1
    thr = np.unique(s)[::-1]
    tpr = [0.0]
    fpr = [0.0]
    for t in thr:
        pred = s >= t
        tpr.append((pred & (y == 1)).sum() / n1)
        fpr.append((pred & (y == 0)).sum() / n0)
    return np.array(fpr), np.array(tpr)


def ks_stat(y, s):
    """KS = max(TPR - FPR). Secara matematis sama dengan indeks Youden maksimum."""
    fpr, tpr = roc_points(y, s)
    return float(np.max(tpr - fpr))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


# ----------------------------------------------------------------------------
# Pemuatan & validasi data
# ----------------------------------------------------------------------------


def load_data(path, mode):
    df = pd.read_csv(path, float_precision="round_trip")
    need = {"idx", "y", "model", "score"} | ({"repeat", "fold"} if mode == "cv" else set())
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"Kolom wajib tidak ada di CSV: {sorted(missing)}")
    if mode == "holdout":
        if "repeat" not in df.columns:
            df["repeat"] = 0
        if "fold" not in df.columns:
            df["fold"] = 0
    # y harus konsisten per pelamar
    ychk = df.groupby("idx")["y"].nunique()
    if (ychk > 1).any():
        sys.exit("Label y tidak konsisten untuk idx yang sama.")
    return df


def build_tensor(df):
    """Susun skor ke array S[model, repeat, applicant] dan vektor y[applicant]."""
    models = list(dict.fromkeys(df["model"]))  # urutan kemunculan
    reps = sorted(df["repeat"].unique())
    ids = np.sort(df["idx"].unique())
    pos = {v: i for i, v in enumerate(ids)}
    S = np.full((len(models), len(reps), len(ids)), np.nan)
    for mi, m in enumerate(models):
        for ri, r in enumerate(reps):
            sub = df[(df["model"] == m) & (df["repeat"] == r)]
            S[mi, ri, [pos[i] for i in sub["idx"]]] = sub["score"].values
    if np.isnan(S).any():
        bad = np.argwhere(np.isnan(S))[0]
        sys.exit(
            f"Ada pelamar tanpa prediksi (model='{models[bad[0]]}', repeat={reps[bad[1]]}). "
            "Setiap pelamar harus muncul tepat sekali per repeat per model."
        )
    y = df.drop_duplicates("idx").set_index("idx").loc[ids, "y"].values.astype(int)
    return models, reps, ids, S, y


def identical_groups(models, S):
    """Kelompokkan model dengan skor persis sama di semua repeat & pelamar."""
    groups, used = [], set()
    for i, m in enumerate(models):
        if i in used:
            continue
        g = [i]
        for j in range(i + 1, len(models)):
            if j not in used and np.array_equal(S[i], S[j]):
                g.append(j)
        used.update(g)
        groups.append([models[k] for k in g])
    return groups


# ----------------------------------------------------------------------------
# Bootstrap berpasangan
# ----------------------------------------------------------------------------


def bootstrap_auc(S, y, n_boot=2000, seed=42):
    """
    Resample pelamar dengan pengembalian; indeks resample SAMA untuk semua model
    dan semua repeat (sehingga selisih berpasangan valid).
    AUC pada tiap replika = rata-rata AUC pooled lintas repeat.
    Mengembalikan array (n_boot, M).
    """
    rng = np.random.default_rng(seed)
    M, R, N = S.shape
    out = np.empty((n_boot, M))
    for b in range(n_boot):
        ib = rng.integers(0, N, N)
        yb = y[ib]
        n1 = yb.sum()
        n0 = N - n1
        if n1 == 0 or n0 == 0:
            out[b] = np.nan
            continue
        ranks = stats.rankdata(S[:, :, ib], axis=-1)  # (M, R, N)
        a = (ranks[:, :, yb == 1].sum(-1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
        out[b] = a.mean(axis=1)
    return out


def pctl_ci(x, level=0.95):
    a = (1 - level) / 2
    return float(np.nanquantile(x, a)), float(np.nanquantile(x, 1 - a))


# ----------------------------------------------------------------------------
# AUC per lipatan & uji berpasangan
# ----------------------------------------------------------------------------


def fold_aucs(df):
    """DataFrame AUC per (model, repeat, fold) dan ukuran lipatan uji."""
    rows = []
    for (m, r, k), g in df.groupby(["model", "repeat", "fold"], sort=False):
        rows.append((m, r, k, auc_score(g["y"].values, g["score"].values), len(g)))
    return pd.DataFrame(rows, columns=["model", "repeat", "fold", "auc", "n_test"])


def corrected_t(d, test_train_ratio):
    """
    Corrected resampled t-test (Nadeau & Bengio, 2003).
    d : selisih AUC per lipatan (J nilai).
    Mengembalikan mean, SE terkoreksi, df.
    """
    J = len(d)
    var = np.var(d, ddof=1)
    se = np.sqrt((1.0 / J + test_train_ratio) * var)
    return float(np.mean(d)), float(se), J - 1


def holm(pvals):
    """Penyesuaian Holm-Bonferroni; mengembalikan p-value terkoreksi dalam urutan asli."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise_table(models, fa, boot, point_auc, ratio, pairs, margin, mode):
    """Bangun tabel perbandingan untuk daftar pasangan (A, B): selisih = A - B."""
    mi = {m: i for i, m in enumerate(models)}
    wide = fa.pivot_table(index=["repeat", "fold"], columns="model", values="auc")
    rows = []
    for a, b in pairs:
        diff_boot = boot[:, mi[a]] - boot[:, mi[b]]
        lo, hi = pctl_ci(diff_boot, 0.95)
        lo90, hi90 = pctl_ci(diff_boot, 0.90)
        p_boot = float(min(1.0, 2 * min(np.mean(diff_boot <= 0), np.mean(diff_boot >= 0))))
        row = {
            "A": a, "B": b,
            "AUC_A": point_auc[mi[a]], "AUC_B": point_auc[mi[b]],
            "diff_A_minus_B": point_auc[mi[a]] - point_auc[mi[b]],
            "boot_CI95_low": lo, "boot_CI95_high": hi,
            "boot_p_two_sided": p_boot,
            f"equiv_boot_90CI_within_pm{margin}": bool(lo90 > -margin and hi90 < margin),
        }
        if mode == "cv":
            d = (wide[a] - wide[b]).dropna().values
            mean_d, se, dfree = corrected_t(d, ratio)
            if se > 0:
                t = mean_d / se
                p_t = 2 * stats.t.sf(abs(t), dfree)
                p_lo = stats.t.sf((mean_d + margin) / se, dfree)  # H0: diff <= -margin
                p_hi = stats.t.cdf((mean_d - margin) / se, dfree)  # H0: diff >= +margin
                p_tost = max(p_lo, p_hi)
                ci = stats.t.ppf(0.975, dfree) * se
                ci_lo, ci_hi = mean_d - ci, mean_d + ci
            else:
                t = np.nan; p_t = 1.0; p_tost = np.nan
                ci_lo = ci_hi = mean_d
            row.update({
                "foldwise_mean_diff": mean_d,
                "corrected_SE": se,
                "corrected_t": t,
                "df": dfree,
                "corrected_p": p_t,
                "corrected_CI95_low": ci_lo,
                "corrected_CI95_high": ci_hi,
                f"TOST_p_pm{margin}": p_tost,
                "folds_A_higher": int((d > 0).sum()),
                "folds_total": len(d),
            })
        rows.append(row)
    out = pd.DataFrame(rows)
    pcol = "corrected_p" if mode == "cv" else "boot_p_two_sided"
    out["p_Holm"] = holm(out[pcol].values)
    return out


# ----------------------------------------------------------------------------
# Gambar
# ----------------------------------------------------------------------------


def group_label(g, max_len=34):
    """Label ringkas untuk kelompok model identik (anggota lengkap ditulis ke identical_groups.txt)."""
    full = " = ".join(g)
    if len(g) == 1 or len(full) <= max_len:
        return full
    return f"{g[0]} (+{len(g) - 1} identical)"


def make_figures(outdir, models, groups, point_auc, boot, df, S, y, mode):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[peringatan] matplotlib belum terpasang, gambar dilewati. "
              "Jalankan: python -m pip install matplotlib")
        return

    mi = {m: i for i, m in enumerate(models)}
    R = S.shape[1]
    reps = [g[0] for g in groups]
    label = {g[0]: group_label(g) for g in groups}

    # --- dot plot AUC + CI bootstrap -----------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 0.48 * len(reps) + 1.6), constrained_layout=True)
    for yi, m in enumerate(reps[::-1]):
        i = mi[m]
        lo, hi = pctl_ci(boot[:, i], 0.95)
        ax.plot([lo, hi], [yi, yi], color="black", lw=1.4)
        ax.plot(point_auc[i], yi, "o", color="black", ms=6)
        ax.annotate(f"{point_auc[i]:.3f}", (hi, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8)
    ax.set_yticks(range(len(reps)))
    ax.set_yticklabels([label[m] for m in reps[::-1]], fontsize=8)
    ax.axvline(0.5, ls=":", color="gray")
    if R > 1:
        ax.set_xlabel(f"AUC (pooled out-of-fold, mean of {R} repeats) with 95% bootstrap CI")
    else:
        ax.set_xlabel("AUC on the test set (dot) with 95% bootstrap CI (line)")
    ax.margins(x=0.08)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(outdir, "fig_auc_dotplot.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- kurva ROC (repeat pertama; pooled out-of-fold) ----------------------
    fig, ax = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
    styles = ["-", "--", "-.", ":"]
    for gi, m in enumerate(reps):
        fpr, tpr = roc_points(y, S[mi[m], 0])
        ax.plot(fpr, tpr, styles[gi % 4], lw=1.4,
                label=f"{label[m]} ({auc_score(y, S[mi[m], 0]):.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_aspect("equal")
    ax.legend(title="Model (AUC, first repeat)" if R > 1 else "Model (AUC, test set)",
              fontsize=7, title_fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=1)
    fig.savefig(os.path.join(outdir, "fig_roc.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Data demo (sintetis) agar skrip bisa diuji tanpa data asli
# ----------------------------------------------------------------------------


def make_demo(path, mode="cv", seed=0):
    rng = np.random.default_rng(seed)
    N = 1000
    y = (rng.random(N) < 0.30).astype(int)
    # skor tetap (diskret, banyak ties) untuk basis aturan non-data
    base = rng.normal(size=N)
    fixed_weak = np.round(0.25 * y + 0.35 * base, 1)
    expert = fixed_weak
    llm_a = fixed_weak.copy()
    llm_b = np.round(fixed_weak + (rng.random(N) < 0.05) * 0.1, 1)
    # model berbasis data: skor berubah per lipatan
    rows = []
    reps = 5 if mode == "cv" else 1
    K = 10 if mode == "cv" else 1
    for r in range(reps):
        if mode == "cv":
            folds = np.empty(N, int)
            for cls in (0, 1):  # stratified
                ii = np.where(y == cls)[0]
                rng.shuffle(ii)
                folds[ii] = np.arange(len(ii)) % K
        else:
            folds = np.zeros(N, int)
            test = rng.choice(N, 300, replace=False)
            mask = np.zeros(N, bool); mask[test] = True
        for k in range(K):
            te = np.where(folds == k)[0] if mode == "cv" else test
            dt = np.round(0.9 * y[te] + 0.6 * rng.normal(size=len(te)), 1)
            lr = 1 / (1 + np.exp(-(1.0 * y[te] - 1 + 0.7 * rng.normal(size=len(te)))))
            for j, i in enumerate(te):
                for m, sc in (("Expert", expert[i]), ("LLM gen 1", llm_a[i]), ("LLM gen 2", llm_a[i]),
                              ("LLM gen 3", llm_b[i]), ("Decision Tree", dt[j]),
                              ("Logistic Regression", lr[j])):
                    rows.append((r, k, i, y[i], m, sc))
    pd.DataFrame(rows, columns=["repeat", "fold", "idx", "y", "model", "score"]).to_csv(path, index=False)


# ----------------------------------------------------------------------------
# Program utama
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="CSV prediksi (lihat format di atas)")
    ap.add_argument("--mode", choices=["cv", "holdout"], default="cv")
    ap.add_argument("--ref", help="Model referensi; semua model lain dibandingkan dengannya")
    ap.add_argument("--pairs", help='Pasangan tambahan "A:B,C:D" (selisih = A - B)')
    ap.add_argument("--equiv-margin", type=float, default=0.03, help="Margin ekuivalensi AUC (default 0.03)")
    ap.add_argument("--prob-models", help="Model dengan keluaran probabilitas (untuk Brier), dipisah koma")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="stats_out")
    ap.add_argument("--demo", action="store_true", help="Buat data sintetis & jalankan seluruh pipeline")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    if args.demo:
        args.csv = os.path.join(args.outdir, "demo_predictions.csv")
        make_demo(args.csv, args.mode)
        args.ref = args.ref or "Decision Tree"
        args.pairs = args.pairs or "Expert:LLM gen 3"
        print(f"[demo] data sintetis ditulis ke {args.csv}\n")
    if not args.csv:
        ap.error("berikan CSV atau gunakan --demo")

    df = load_data(args.csv, args.mode)
    models, reps, ids, S, y = build_tensor(df)
    M, R, N = S.shape
    print(f"Model: {M} | repeat: {R} | pelamar: {N} | proporsi bad: {y.mean():.3f}\n")

    # --- basis aturan identik --------------------------------------------------
    groups = identical_groups(models, S)
    dup = [g for g in groups if len(g) > 1]
    print("Basis aturan identik (skor sama persis di semua prediksi):")
    print("  " + ("; ".join(" = ".join(g) for g in dup) if dup else "tidak ada"))
    print(f"  -> {len(groups)} model unik dari {M}\n")
    with open(os.path.join(args.outdir, "identical_groups.txt"), "w", encoding="utf-8") as fh:
        for g in groups:
            fh.write(" = ".join(g) + "\n")

    # --- AUC per lipatan, pooled, bootstrap ------------------------------------
    fa = fold_aucs(df)
    boot = bootstrap_auc(S, y, args.n_boot, args.seed)
    point_auc = np.array([np.mean([auc_score(y, S[m, r]) for r in range(R)]) for m in range(M)])

    prob_models = set(x.strip() for x in args.prob_models.split(",")) if args.prob_models else set()
    summ = []
    for mi_, m in enumerate(models):
        lo, hi = pctl_ci(boot[:, mi_])
        fm = fa[fa["model"] == m]["auc"]
        row = {
            "model": m,
            "n_folds": len(fm),
            "mean_fold_AUC": fm.mean(),
            "SD_fold_AUC": fm.std(ddof=1) if len(fm) > 1 else np.nan,
            "pooled_AUC": point_auc[mi_],
            "boot_CI95_low": lo,
            "boot_CI95_high": hi,
            "KS": np.mean([ks_stat(y, S[mi_, r]) for r in range(R)]),
        }
        if m in prob_models:
            row["Brier"] = np.mean([brier(y, S[mi_, r]) for r in range(R)])
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(args.outdir, "summary_per_model.csv"), index=False)
    print("Ringkasan per model:")
    print(summ.round(4).to_string(index=False), "\n")

    # --- uji berpasangan ---------------------------------------------------------
    pairs = []
    if args.ref:
        if args.ref not in models:
            sys.exit(f"--ref '{args.ref}' tidak ada. Pilihan: {models}")
        reps_ref = [g[0] for g in groups]  # satu wakil per grup identik
        pairs += [(args.ref, m) for m in reps_ref if m != args.ref and args.ref not in
                  next(g for g in groups if m in g)]
    if args.pairs:
        for p in args.pairs.split(","):
            a, b = [s.strip() for s in p.split(":")]
            for nm in (a, b):
                if nm not in models:
                    sys.exit(f"Model '{nm}' pada --pairs tidak ada. Pilihan: {models}")
            pairs.append((a, b))
    if pairs:
        if args.mode == "cv":
            n_test = fa.groupby(["repeat", "fold"])["n_test"].first().mean()
            ratio = n_test / (N - n_test)
        else:
            ratio = np.nan
        pw = pairwise_table(models, fa, boot, point_auc, ratio, pairs, args.equiv_margin, args.mode)
        pw.to_csv(os.path.join(args.outdir, "pairwise_tests.csv"), index=False)
        print("Uji berpasangan (selisih = A - B):")
        print(pw.round(4).to_string(index=False), "\n")
        if args.mode == "cv":
            print(f"Catatan: corrected t memakai n_test/n_train = {ratio:.4f}, df = J-1 = {int(pw['df'].iloc[0])}.")
    else:
        print("Tidak ada pasangan untuk diuji (gunakan --ref dan/atau --pairs).")

    # --- gambar ----------------------------------------------------------------
    make_figures(args.outdir, models, groups, point_auc, boot, df, S, y, args.mode)
    print(f"\nSelesai. File ada di: {os.path.abspath(args.outdir)}")
    print("  summary_per_model.csv, pairwise_tests.csv, fig_auc_dotplot.png, fig_roc.png")


if __name__ == "__main__":
    main()