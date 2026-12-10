"""
Langkah 3 eksperimen "LLM diberi ringkasan data latih".

Mengevaluasi pada data uji 30% (pembagian yang sama dengan buat_ringkasan_latih.py):
  - pakar, LLM tanpa data (v1), LLM dengan ringkasan data latih (informed),
  - Decision Tree dan tabel empiris (keduanya dilatih pada data latih yang sama).
Ambang dipilih hanya dari data latih. Interval kepercayaan 95% lewat bootstrap data uji.

Pemakaian (evaluasi_german.py harus ada di folder yang sama):
    python evaluasi_informed.py --data data/german.data --split data_informed/split_seed42.csv ^
        --rules-v1 hasil/rules_clean --rules-informed hasil_informed/rules_clean --out hasil_eval_informed
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import evaluasi_german as eg


def cell_index(cd, ca, cg):
    return cd * 12 + ca * 4 + cg            # urutan eg.CELLS: durasi, jumlah, rekening


def levels_from_probs(cell_p, p_train_rows):
    q1, q2 = np.quantile(p_train_rows, [1 / 3, 2 / 3])
    return np.where(cell_p <= q1, 0, np.where(cell_p <= q2, 1, 2))


def lookup_rule_base(cd, ca, cg, y, prior_weight=10.0):
    """Tabel empiris: peluang kredit buruk per sel (dihaluskan), dipotong pada persentil 33% dan 67%."""
    idx = cell_index(cd, ca, cg)
    prior = y.mean()
    cell_p = np.zeros(36)
    for c in range(36):
        m = idx == c
        cell_p[c] = (y[m].sum() + prior_weight * prior) / (m.sum() + prior_weight)
    return levels_from_probs(cell_p, cell_p[idx])


def load_fixed(folder, prefix, keep_expert):
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name == "expert":
            if keep_expert:                        # pakar hanya dimuat sekali, dari folder v1
                out["expert"] = eg.load_rule_csv(p)
            continue
        out[prefix + name] = eg.load_rule_csv(p)
    return out


def boot_ci(values, alpha=0.05):
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/german.data")
    ap.add_argument("--split", default="data_informed/split_seed42.csv")
    ap.add_argument("--rules-v1", default="hasil/rules_clean")
    ap.add_argument("--rules-informed", default="hasil_informed/rules_clean")
    ap.add_argument("--out", default="hasil_eval_informed")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dt-depth", type=int, default=4)
    ap.add_argument("--dt-minleaf", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = eg.load_german(args.data)
    y = df["bad"].values
    sp = pd.read_csv(args.split).sort_values("row")
    tr = sp.loc[sp["set"] == "train", "row"].values
    te = sp.loc[sp["set"] == "test", "row"].values

    mu_d, mu_a, mu_g = eg.membership(df["duration"].values, df["amount"].values, df["acc"].values)
    cd, ca, cg = eg.crisp_terms(mu_d, mu_a, mu_g)

    rule_sets = {}
    rule_sets.update(load_fixed(args.rules_v1, "llm_v1_", True))
    rule_sets.update(load_fixed(args.rules_informed, "llm_informed_", False))
    if "expert" not in rule_sets:
        raise SystemExit("expert.csv tidak ditemukan di --rules-v1")
    scores = {name: eg.mamdani(mu_d, mu_a, mu_g, rules) for name, rules in rule_sets.items()}

    dt_levels, _ = eg.dt_rule_base(cd[tr], ca[tr], cg[tr], y[tr], args.dt_depth, args.dt_minleaf, args.seed)
    scores["decision_tree"] = eg.mamdani(mu_d, mu_a, mu_g, dt_levels)
    lk_levels = lookup_rule_base(cd[tr], ca[tr], cg[tr], y[tr])
    scores["lookup_table"] = eg.mamdani(mu_d, mu_a, mu_g, lk_levels)

    order = (["expert"] + sorted(k for k in scores if k.startswith("llm_v1_"))
             + sorted(k for k in scores if k.startswith("llm_informed_")) + ["decision_tree", "lookup_table"])

    rng = np.random.default_rng(args.seed)
    yte = y[te]
    boots = []
    while len(boots) < args.boot:
        b = rng.integers(0, len(te), len(te))
        if 0 < yte[b].sum() < len(b):
            boots.append(b)
    boots = np.array(boots)

    # AUC dan selisih AUC berpasangan (tidak bergantung pada kriteria ambang)
    auc_point, auc_boot = {}, {}
    for name in order:
        s = scores[name][te]
        auc_point[name] = roc_auc_score(yte, s) if len(np.unique(s)) > 1 else 0.5
        auc_boot[name] = np.array([roc_auc_score(yte[b], s[b]) if len(np.unique(s[b])) > 1 else 0.5 for b in boots])

    rows = []
    for crit in ("cost", "youden"):
        eg.CRITERION = crit
        for name in order:
            sc = scores[name]
            t = eg.best_threshold(sc[tr], y[tr])
            m = eg.metrics(sc[te], yte, t)
            pred = (sc[te] >= t).astype(int)
            costs = []
            for b in boots:
                fn = np.sum((pred[b] == 0) & (yte[b] == 1)); fp = np.sum((pred[b] == 1) & (yte[b] == 0))
                costs.append((eg.COST_BAD_APPROVED * fn + eg.COST_GOOD_REJECTED * fp) / len(b))
            lo_a, hi_a = boot_ci(auc_boot[name])
            lo_c, hi_c = boot_ci(costs)
            rows.append(dict(criterion=crit, system=name, auc=m["auc"], auc_lo=lo_a, auc_hi=hi_a,
                             accuracy=m["accuracy"], recall_bad=m["recall_bad"], cost_per_case=m["cost_per_case"],
                             cost_lo=lo_c, cost_hi=hi_c, threshold=t))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "results_test.csv"), index=False)

    # selisih AUC berpasangan (bootstrap pada data uji yang sama)
    def mean_group(prefix):
        names = [k for k in order if k.startswith(prefix) and not k.endswith("consensus")]
        return names
    inf_consensus = "llm_informed_consensus" if "llm_informed_consensus" in scores else None
    v1_consensus = "llm_v1_consensus" if "llm_v1_consensus" in scores else None
    pairs = [("decision_tree", "expert"), ("decision_tree", v1_consensus), ("lookup_table", "decision_tree"),
             (inf_consensus, "expert"), (inf_consensus, v1_consensus), (inf_consensus, "decision_tree"),
             (inf_consensus, "lookup_table")]
    prow = []
    for a, b_ in pairs:
        if a is None or b_ is None:
            continue
        d = auc_boot[a] - auc_boot[b_]
        lo, hi = boot_ci(d)
        prow.append(dict(a=a, b=b_, auc_diff=auc_point[a] - auc_point[b_], lo95=lo, hi95=hi,
                         excludes_zero="ya" if (lo > 0 or hi < 0) else "tidak"))
    pd.DataFrame(prow).to_csv(os.path.join(args.out, "paired_auc_diff.csv"), index=False)

    # skor yang berbeda per sistem (menjawab soal "skor terlalu kasar")
    nuniq = pd.DataFrame({"system": order, "distinct_scores_test": [len(np.unique(np.round(scores[n][te], 4))) for n in order]})
    nuniq.to_csv(os.path.join(args.out, "distinct_scores.csv"), index=False)

    pd.set_option("display.width", 220)
    print(f"Latih {len(tr)} / uji {len(te)} (kredit buruk uji {yte.mean() * 100:.1f}%)")
    print("\n=== AUC uji dengan CI 95% (bootstrap) ===")
    print(res[res.criterion == "cost"][["system", "auc", "auc_lo", "auc_hi"]].round(3).to_string(index=False))
    for crit in ("cost", "youden"):
        print(f"\n=== Kriteria ambang: {crit} ===")
        print(res[res.criterion == crit][["system", "accuracy", "recall_bad", "cost_per_case", "cost_lo", "cost_hi"]]
              .round(3).to_string(index=False))
    print("\n=== Selisih AUC berpasangan ===")
    print(pd.DataFrame(prow).round(3).to_string(index=False))
    print("\nBaseline tolak semua = %.3f, setujui semua = %.3f (data uji)"
          % (eg.COST_GOOD_REJECTED * np.mean(yte == 0), eg.COST_BAD_APPROVED * np.mean(yte == 1)))
    print("Keluaran di:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
