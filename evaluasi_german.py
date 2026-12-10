import argparse
import csv
import glob
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- KONFIGURASI
# SAMAKAN dengan fis_scikit_fuzzy.py Anda (lihat pemeriksaan kecocokan di bawah).
DUR_PTS = (12.0, 18.0, 24.0)          # bulan (kuartil)
AMT_PTS = (1365.0, 2320.0, 3972.0)    # DM (kuartil)
DUR_TERMS = ["short", "medium", "long"]
AMT_TERMS = ["small", "medium", "large"]
ACC_GROUPS = ["A", "B", "C", "D"]
OUT_TERMS = ["low", "medium", "high"]
ACC_MAP = {"A11": "A", "A12": "B", "A13": "C", "A14": "D"}
COST_BAD_APPROVED = 5.0               # kredit buruk disetujui
COST_GOOD_REJECTED = 1.0              # kredit baik ditolak
GRID = np.linspace(0.0, 1.0, 1001)
# Himpunan keluaran: Low (0,0,.5), Medium (0,.5,1), High (.5,1,1)
OUT_MF = {
    "low": np.clip((0.5 - GRID) / 0.5, 0, 1),
    "medium": np.clip(1 - np.abs(GRID - 0.5) / 0.5, 0, 1),
    "high": np.clip((GRID - 0.5) / 0.5, 0, 1),
}


# ------------------------------------------------------------ FUNGSI KEANGGOTAAN
def mf3(x, pts):
    """3 istilah dari 3 titik (p1,p2,p3): bahu kiri, segitiga, bahu kanan."""
    p1, p2, p3 = pts
    x = np.asarray(x, dtype=float)
    low = np.clip((p2 - x) / (p2 - p1), 0, 1)
    mid = np.clip(np.minimum((x - p1) / (p2 - p1), (p3 - x) / (p3 - p2)), 0, 1)
    high = np.clip((x - p2) / (p3 - p2), 0, 1)
    return np.stack([low, mid, high], axis=1)


def membership(dur, amt, acc):
    return mf3(dur, DUR_PTS), mf3(amt, AMT_PTS), \
        np.stack([(acc == g).astype(float) for g in ACC_GROUPS], axis=1)


# --------------------------------------------------------------------- MAMDANI
def cells():
    return [(d, a, g) for d in range(3) for a in range(3) for g in range(4)]


CELLS = cells()  # 36 sel; indeks (durasi, jumlah, rekening)


def mamdani(mu_d, mu_a, mu_g, rule_out):
    """rule_out: array panjang 36 berisi indeks keluaran (0=low,1=med,2=high)
    sesuai urutan CELLS. Mengembalikan skor risiko (n,)."""
    n = mu_d.shape[0]
    strength = np.stack([np.minimum(np.minimum(mu_d[:, d], mu_a[:, a]), mu_g[:, g])
                         for d, a, g in CELLS], axis=1)               # (n,36)
    rule_out = np.asarray(rule_out)
    term_strength = np.zeros((n, 3))
    for k in range(3):
        idx = np.where(rule_out == k)[0]
        if len(idx):
            term_strength[:, k] = strength[:, idx].max(axis=1)        # max-agregasi
    mfs = np.stack([OUT_MF[t] for t in OUT_TERMS])                    # (3,G)
    agg = np.minimum(term_strength[:, :, None], mfs[None]).max(axis=1)  # (n,G)
    den = agg.sum(axis=1)
    num = (agg * GRID).sum(axis=1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)


# ---------------------------------------------------------------- MEMBACA ATURAN
def _find(header, keys):
    for h in header:
        hl = h.lower()
        if any(k in hl for k in keys):
            return h
    return None


def load_rule_csv(path):
    """Membaca CSV aturan -> array 36 indeks keluaran (urutan CELLS)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(2048)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.DictReader(f, dialect=dialect))
    header = list(rows[0].keys())
    c_d = _find(header, ["durasi", "duration", "dur"])
    c_a = _find(header, ["jumlah", "amount", "credit", "amt"])
    c_g = _find(header, ["rekening", "account", "checking", "acc", "grup", "group"])
    c_o = _find(header, ["risk", "risiko", "output", "keluaran", "consequent", "then"])
    if None in (c_d, c_a, c_g, c_o):
        raise ValueError(f"Kolom tidak dikenali di {path}. Header: {header}. "
                         "Ubah fungsi load_rule_csv sesuai nama kolom Anda.")
    out = [None] * 36
    for r in rows:
        d = r[c_d].strip().lower()
        a = r[c_a].strip().lower()
        g = r[c_g].strip().upper()
        g = ACC_MAP.get(g, g)
        o = r[c_o].strip().lower()
        i = CELLS.index((DUR_TERMS.index(d), AMT_TERMS.index(a), ACC_GROUPS.index(g)))
        out[i] = OUT_TERMS.index(o)
    if any(v is None for v in out):
        raise ValueError(f"{path}: kombinasi aturan tidak lengkap (harus 36).")
    return np.array(out)


# ---------------------------------------------------------------------- DATA
def load_german(path):
    cols = ["status", "duration", "history", "purpose", "amount"] + \
           [f"a{i}" for i in range(6, 21)] + ["cls"]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
    assert len(df) == 1000, f"Harapan 1000 baris, dapat {len(df)}"
    df["acc"] = df["status"].map(ACC_MAP)
    df["bad"] = (df["cls"] == 2).astype(int)
    return df


def crisp_terms(mu_d, mu_a, mu_g):
    """Penetapan istilah tegas = istilah dengan keanggotaan tertinggi."""
    return mu_d.argmax(axis=1), mu_a.argmax(axis=1), mu_g.argmax(axis=1)


# -------------------------------------------------------------- DECISION TREE
def dt_rule_base(tr_d, tr_a, tr_g, y_tr, max_depth, min_leaf, seed):
    """Latih CART pada tiga variabel (istilah tegas), ubah ke 36 aturan.
    Tingkat risiko sel ditentukan dari probabilitas kredit buruk hasil pohon,
    dipotong pada persentil 33% dan 67% (terboboti jumlah data latih)."""
    def feats(d, a, g):
        return np.column_stack([d, a] + [(g == k).astype(int) for k in range(4)])
    clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf,
                                 random_state=seed)
    clf.fit(feats(tr_d, tr_a, tr_g), y_tr)
    cell_p = clf.predict_proba(
        feats(np.array([c[0] for c in CELLS]), np.array([c[1] for c in CELLS]),
              np.array([c[2] for c in CELLS])))[:, 1]
    p_tr = clf.predict_proba(feats(tr_d, tr_a, tr_g))[:, 1]
    q1, q2 = np.quantile(p_tr, [1 / 3, 2 / 3])
    levels = np.where(cell_p <= q1, 0, np.where(cell_p <= q2, 1, 2))
    # jika q1==q2 (pohon sangat dangkal) tetap valid, hanya level lebih sedikit
    return levels, clf


# ------------------------------------------------------------------- METRIK
CRITERION = "cost"


def best_threshold(score, y):
    """Ambang (prediksi buruk jika skor >= t) di data latih.
    CRITERION='cost'  : biaya minimum (matriks 5:1)
    CRITERION='youden': memaksimalkan recall_buruk + spesifisitas - 1"""
    cand = np.unique(score)
    best_t, best_c = cand[0], np.inf
    for t in cand:
        pred = score >= t
        if CRITERION == "youden":
            c = -(np.mean(pred[y == 1]) - np.mean(pred[y == 0]))
        else:
            c = COST_BAD_APPROVED * np.sum((~pred) & (y == 1)) + \
                COST_GOOD_REJECTED * np.sum(pred & (y == 0))
        if c < best_c:
            best_c, best_t = c, t
    return best_t


def metrics(score, y, t):
    pred = (score >= t).astype(int)
    tp = np.sum((pred == 1) & (y == 1))
    fn = np.sum((pred == 0) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    cost = COST_BAD_APPROVED * fn + COST_GOOD_REJECTED * fp
    auc = roc_auc_score(y, score) if len(np.unique(score)) > 1 else 0.5
    return dict(auc=auc, accuracy=np.mean(pred == y),
                recall_bad=tp / max(tp + fn, 1), cost=cost,
                cost_per_case=cost / len(y), threshold=t)


# ----------------------------------------------------------------------- MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/german.data")
    ap.add_argument("--rules", default="hasil/rules_clean")
    ap.add_argument("--out", default="hasil_eval")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--criterion", choices=["cost", "youden"], default="cost",
                    help="kriteria pemilihan ambang pada data latih")
    ap.add_argument("--dt-depth", type=int, default=4)
    ap.add_argument("--dt-minleaf", type=int, default=20)
    args = ap.parse_args()
    global CRITERION
    CRITERION = args.criterion
    os.makedirs(args.out, exist_ok=True)

    df = load_german(args.data)
    y = df["bad"].values
    mu_d, mu_a, mu_g = membership(df["duration"].values, df["amount"].values,
                                  df["acc"].values)
    cd, ca, cg = crisp_terms(mu_d, mu_a, mu_g)

    # Aturan tetap (pakar, LLM): skor dihitung sekali
    fixed = {}
    files = sorted(glob.glob(os.path.join(args.rules, "gen*.csv"))) + \
        [os.path.join(args.rules, "consensus.csv"), os.path.join(args.rules, "expert.csv")]
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        fixed[name] = mamdani(mu_d, mu_a, mu_g, load_rule_csv(p))
    print("Basis aturan tetap dimuat:", ", ".join(fixed))

    # Pemeriksaan kecocokan dengan fis_scikit_fuzzy.py (lima contoh sebelumnya)
    if "consensus" in fixed:
        ex = [(6, 800, "C"), (12, 2300, "B"), (24, 3500, "A"), (48, 9000, "D"), (60, 15000, "D")]
        a, b, c = membership(np.array([e[0] for e in ex], float),
                             np.array([e[1] for e in ex], float),
                             np.array([e[2] for e in ex]))
        s = mamdani(a, b, c, load_rule_csv(os.path.join(args.rules, "consensus.csv")))
        print("Cek kecocokan MF (skrip sebelumnya: 0.167, 0.500, 0.823, 0.833[A14], 0.833):")
        print("   ", np.round(s, 3))

    rows, pooled = [], {k: np.zeros(len(df)) for k in list(fixed) + ["decision_tree"]}
    for rep in range(args.repeats):
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed + rep)
        for fold, (tr, te) in enumerate(skf.split(df, y), 1):
            systems = {k: v for k, v in fixed.items()}
            levels, _ = dt_rule_base(cd[tr], ca[tr], cg[tr], y[tr],
                                     args.dt_depth, args.dt_minleaf, args.seed)
            systems["decision_tree"] = mamdani(mu_d, mu_a, mu_g, levels)
            for name, sc in systems.items():
                t = best_threshold(sc[tr], y[tr])          # hanya data latih
                m = metrics(sc[te], y[te], t)
                m.update(system=name, repeat=rep + 1, fold=fold)
                rows.append(m)
                if rep == 0:
                    pooled[name][te] = sc[te]

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "fold_metrics.csv"), index=False)
    agg = res.groupby("system")[["auc", "accuracy", "recall_bad", "cost_per_case"]] \
        .agg(["mean", "std"]).round(4)
    agg.to_csv(os.path.join(args.out, "summary_metrics.csv"))
    # Pooled AUC (out-of-fold, repeat pertama) sebagai pelengkap
    pooled_auc = {k: round(roc_auc_score(y, v), 4) for k, v in pooled.items()}
    pd.Series(pooled_auc, name="pooled_auc").to_csv(os.path.join(args.out, "pooled_auc.csv"))

    # DT yang dilatih pada SELURUH data hanya untuk melaporkan aturan (deskriptif)
    levels, clf = dt_rule_base(cd, ca, cg, y, args.dt_depth, args.dt_minleaf, args.seed)
    with open(os.path.join(args.out, "dt_rules_fulldata.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["durasi", "jumlah", "rekening", "risiko"])
        for (d, a, g), lv in zip(CELLS, levels):
            w.writerow([DUR_TERMS[d].title(), AMT_TERMS[a].title(), ACC_GROUPS[g],
                        OUT_TERMS[lv].title()])

    pd.set_option("display.width", 200)
    print("\n=== RINGKASAN (rata-rata ± SD antar fold) ===")
    print(agg)
    print("\nPooled out-of-fold AUC:", pooled_auc)
    print("\nBaseline 'tolak semua' = biaya/kasus %.3f; 'setujui semua' = %.3f"
          % (COST_GOOD_REJECTED * np.mean(y == 0), COST_BAD_APPROVED * np.mean(y == 1)))
    print("Keluaran di:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
