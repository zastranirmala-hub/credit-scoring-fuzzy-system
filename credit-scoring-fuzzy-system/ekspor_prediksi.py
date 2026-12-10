import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import baseline_logreg as bl
import evaluasi_german as eg
import evaluasi_informed as ei

warnings.filterwarnings("ignore")

BASELINE_NAME = {"logreg_3var": "LR_3var", "logreg_terms": "LR_terms",
                 "tree_3var": "Tree_3var", "logreg_all20": "LR_all20"}


def nama_cv(stem):
    if stem == "expert":
        return "Expert"
    if stem == "consensus":
        return "LLM_consensus"
    return "LLM_" + stem if stem.startswith("gen") else stem


def nama_holdout(key):
    if key == "expert":
        return "Expert"
    if key == "decision_tree":
        return "Fuzzy_DT"
    if key == "lookup_table":
        return "Lookup"
    if key.startswith("llm_v1_"):
        return "LLM_noData_" + key[len("llm_v1_"):]
    if key.startswith("llm_informed_"):
        return "LLM_data_" + key[len("llm_informed_"):]
    return key


def chunk(rep, fold, idx, y, model, score):
    return pd.DataFrame({"repeat": rep, "fold": fold, "idx": idx.astype(int),
                         "y": y[idx].astype(int), "model": model, "score": np.asarray(score, float)})


# ----------------------------------------------------------------------------
# Eksperimen utama (CV berulang)
# ----------------------------------------------------------------------------
def export_cv(a):
    df = eg.load_german(a.data)
    y = df["bad"].values
    mu_d, mu_a, mu_g = eg.membership(df["duration"].values, df["amount"].values, df["acc"].values)
    cd, ca, cg = eg.crisp_terms(mu_d, mu_a, mu_g)

    paths = sorted(glob.glob(os.path.join(a.rules, "gen*.csv")))
    paths += [p for p in (os.path.join(a.rules, "consensus.csv"), os.path.join(a.rules, "expert.csv"))
              if os.path.exists(p)]
    fixed = {nama_cv(os.path.splitext(os.path.basename(p))[0]):
             eg.mamdani(mu_d, mu_a, mu_g, eg.load_rule_csv(p)) for p in paths}
    print("Basis aturan tetap:", ", ".join(fixed))
    base = bl.build_models(df, cd, ca, cg, a.all_features)

    parts = []
    for rep in range(a.repeats):
        skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed + rep)
        for fold, (tr, te) in enumerate(skf.split(df, y), 1):
            sc = {n: s[te] for n, s in fixed.items()}
            lv, _ = eg.dt_rule_base(cd[tr], ca[tr], cg[tr], y[tr], a.dt_depth, a.dt_minleaf, a.seed)
            sc["Fuzzy_DT"] = eg.mamdani(mu_d, mu_a, mu_g, lv)[te]
            for n, (X, make) in base.items():
                sc[BASELINE_NAME[n]] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            for n, s in sc.items():
                parts.append(chunk(rep, fold, te, y, n, s))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(a.out_cv, index=False)

    # Pemeriksaan silang: bandingkan dengan mean AUC di summary_metrics*.csv Anda
    chk = (out.groupby(["model", "repeat", "fold"])
              .apply(lambda g: roc_auc_score(g["y"], g["score"]) if g["score"].nunique() > 1 else 0.5)
              .groupby("model").agg(["mean", "std"]).round(4))
    print(f"\nDitulis: {a.out_cv}  ({len(out)} baris)")
    print("\nPEMERIKSAAN: mean/SD AUC per lipatan (harus sama dengan summary_metrics.csv dan "
          "summary_metrics_baseline.csv Anda):")
    print(chk.to_string())


# ----------------------------------------------------------------------------
# Eksperimen 2 (holdout 300)
# ----------------------------------------------------------------------------
def export_holdout(a):
    df = eg.load_german(a.data)
    y = df["bad"].values
    sp = pd.read_csv(a.split).sort_values("row")
    tr = sp.loc[sp["set"] == "train", "row"].values
    te = sp.loc[sp["set"] == "test", "row"].values
    mu_d, mu_a, mu_g = eg.membership(df["duration"].values, df["amount"].values, df["acc"].values)
    cd, ca, cg = eg.crisp_terms(mu_d, mu_a, mu_g)

    rs = {}
    rs.update(ei.load_fixed(a.rules_v1, "llm_v1_", True))
    rs.update(ei.load_fixed(a.rules_informed, "llm_informed_", False))
    if "expert" not in rs:
        raise SystemExit("expert.csv tidak ditemukan di --rules-v1")
    scores = {k: eg.mamdani(mu_d, mu_a, mu_g, r) for k, r in rs.items()}
    lv, _ = eg.dt_rule_base(cd[tr], ca[tr], cg[tr], y[tr], a.dt_depth, a.dt_minleaf, a.seed)
    scores["decision_tree"] = eg.mamdani(mu_d, mu_a, mu_g, lv)
    scores["lookup_table"] = eg.mamdani(mu_d, mu_a, mu_g, ei.lookup_rule_base(cd[tr], ca[tr], cg[tr], y[tr]))

    out = pd.concat([chunk(0, 0, te, y, nama_holdout(k), s[te]) for k, s in scores.items()], ignore_index=True)
    out.to_csv(a.out_holdout, index=False)
    chk = out.groupby("model").apply(lambda g: roc_auc_score(g["y"], g["score"])).round(3)
    print(f"\nDitulis: {a.out_holdout}  ({len(out)} baris; uji {len(te)} pelamar)")
    print("\nPEMERIKSAAN: AUC uji (harus sama dengan results_test.csv dari evaluasi_informed.py):")
    print(chk.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cv", "holdout", "both"], default="cv")
    ap.add_argument("--data", default="data/german.data")
    ap.add_argument("--rules", default="hasil/rules_clean", help="folder aturan bersih (CV)")
    ap.add_argument("--split", default="data_informed/split_seed42.csv")
    ap.add_argument("--rules-v1", default="hasil/rules_clean")
    ap.add_argument("--rules-informed", default="hasil_informed/rules_clean")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dt-depth", type=int, default=4)
    ap.add_argument("--dt-minleaf", type=int, default=20)
    ap.add_argument("--all-features", action="store_true", help="sertakan LR 20 variabel")
    ap.add_argument("--out-cv", default="predictions_cv.csv")
    ap.add_argument("--out-holdout", default="predictions_holdout.csv")
    a = ap.parse_args()
    if a.part in ("cv", "both"):
        export_cv(a)
    if a.part in ("holdout", "both"):
        export_holdout(a)


if __name__ == "__main__":
    main()
