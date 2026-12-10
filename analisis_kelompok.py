"""
Analysis by checking-account group (manuscript Section 4.4 and Table 2).

Uses the same folds, rule bases and threshold search as evaluasi_german.py.
Mean risk scores are averaged over the 50 test folds. Flag rate, miss rate,
false-positive rate and cost use Youden thresholds chosen on the training folds.
auc_repeat1 is a descriptive within-group AUC from the first repeat only.

Usage (from the repository root):
    python analisis_kelompok.py
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import evaluasi_german as eg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/german.data")
    ap.add_argument("--rules", default="hasil/rules_clean")
    ap.add_argument("--out", default="hasil_kelompok")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dt-depth", type=int, default=4)
    ap.add_argument("--dt-minleaf", type=int, default=20)
    a = ap.parse_args()
    eg.CRITERION = "youden"

    df = eg.load_german(a.data)
    y = df["bad"].values
    acc = df["acc"].values
    mu = eg.membership(df["duration"].values, df["amount"].values, acc)
    cd, ca, cg = eg.crisp_terms(*mu)
    fixed = {name: eg.mamdani(*mu, eg.load_rule_csv(os.path.join(a.rules, f"{name}.csv")))
             for name in ("expert", "consensus")}

    names = ["expert", "consensus", "decision_tree"]
    score = {n: np.zeros((a.repeats, len(y))) for n in names}
    flag = {n: np.zeros((a.repeats, len(y))) for n in names}
    for rep in range(a.repeats):
        skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed + rep)
        for tr, te in skf.split(df, y):
            levels, _ = eg.dt_rule_base(cd[tr], ca[tr], cg[tr], y[tr],
                                        a.dt_depth, a.dt_minleaf, a.seed)
            systems = dict(fixed, decision_tree=eg.mamdani(*mu, levels))
            for n in names:
                s = systems[n]
                t = eg.best_threshold(s[tr], y[tr])
                score[n][rep, te] = s[te]
                flag[n][rep, te] = s[te] >= t

    rows = []
    for g in eg.ACC_GROUPS:
        m = acc == g
        yy = y[m]
        for n in names:
            p = flag[n][:, m]
            cost = (eg.COST_BAD_APPROVED * ((1 - p) * yy).sum()
                    + eg.COST_GOOD_REJECTED * (p * (1 - yy)).sum()) / (a.repeats * m.sum())
            rows.append(dict(
                group=g, n=int(m.sum()), bad_rate=yy.mean(), system=n,
                mean_score=score[n][:, m].mean(),
                flag_rate=p.mean(),
                miss_rate=1 - p[:, yy == 1].mean(),
                false_positive_rate=p[:, yy == 0].mean(),
                cost_per_case=cost,
                reject_all_cost=eg.COST_GOOD_REJECTED * (1 - yy).mean(),
                auc_repeat1=roc_auc_score(yy, score[n][0, m])))

    out = pd.DataFrame(rows).round(4)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "group_summary.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
