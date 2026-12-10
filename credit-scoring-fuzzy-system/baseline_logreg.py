
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import evaluasi_german as eg

warnings.filterwarnings("ignore")


def build_models(df, cd, ca, cg, all_features):
    """Mengembalikan {nama: (matriks fitur DataFrame, pembuat model)}."""
    X3 = pd.DataFrame({"duration": df["duration"].astype(float), "amount": df["amount"].astype(float),
                       "acc": df["acc"].astype(str)})
    pre3 = ColumnTransformer([("num", StandardScaler(), ["duration", "amount"]),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), ["acc"])])
    Xt = pd.DataFrame({"d": cd.astype(str), "a": ca.astype(str), "g": cg.astype(str)})
    pret = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["d", "a", "g"])])
    models = {
        "logreg_3var": (X3, lambda: make_pipeline(pre3, LogisticRegression(max_iter=1000))),
        "logreg_terms": (Xt, lambda: make_pipeline(pret, LogisticRegression(max_iter=1000))),
        "tree_3var": (X3, lambda: make_pipeline(pre3, DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42))),
    }
    if all_features:
        feat = df.drop(columns=["cls", "bad", "acc"]).copy()
        num = [c for c in feat.columns if pd.api.types.is_numeric_dtype(feat[c]) and feat[c].nunique() > 5]
        cat = [c for c in feat.columns if c not in num]
        feat[cat] = feat[cat].astype(str)
        pre_all = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        models["logreg_all20"] = (feat, lambda: make_pipeline(pre_all, LogisticRegression(max_iter=2000)))
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/german.data")
    ap.add_argument("--out", default="hasil_baseline")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--criterion", choices=["cost", "youden"], default="cost")
    ap.add_argument("--all-features", action="store_true")
    ap.add_argument("--fuzzy-folds", default=None,
                    help="fold_metrics.csv dari evaluasi_german.py (kriteria yang sama) untuk selisih berpasangan")
    args = ap.parse_args()
    eg.CRITERION = args.criterion
    os.makedirs(args.out, exist_ok=True)

    df = eg.load_german(args.data)
    y = df["bad"].values
    mu_d, mu_a, mu_g = eg.membership(df["duration"].values, df["amount"].values, df["acc"].values)
    cd, ca, cg = eg.crisp_terms(mu_d, mu_a, mu_g)
    models = build_models(df, cd, ca, cg, args.all_features)

    rows, pooled = [], {k: np.zeros(len(df)) for k in models}
    for rep in range(args.repeats):
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed + rep)
        for fold, (tr, te) in enumerate(skf.split(df, y), 1):
            for name, (X, make) in models.items():
                mdl = make().fit(X.iloc[tr], y[tr])
                s_tr = mdl.predict_proba(X.iloc[tr])[:, 1]
                s_te = mdl.predict_proba(X.iloc[te])[:, 1]
                t = eg.best_threshold(s_tr, y[tr])
                m = eg.metrics(s_te, y[te], t)
                m.update(system=name, repeat=rep + 1, fold=fold)
                rows.append(m)
                if rep == 0:
                    pooled[name][te] = s_te
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "fold_metrics_baseline.csv"), index=False)
    agg = res.groupby("system")[["auc", "accuracy", "recall_bad", "cost_per_case"]].agg(["mean", "std"]).round(4)
    agg.to_csv(os.path.join(args.out, "summary_metrics_baseline.csv"))
    pd.Series({k: round(roc_auc_score(y, v), 4) for k, v in pooled.items()}, name="pooled_auc") \
        .to_csv(os.path.join(args.out, "pooled_auc_baseline.csv"))

    pd.set_option("display.width", 200)
    print(f"Kriteria ambang: {args.criterion}")
    print("\n=== RINGKASAN BASELINE (rata-rata ± SD antar fold) ===")
    print(agg)

    if args.fuzzy_folds and os.path.exists(args.fuzzy_folds):
        fz = pd.read_csv(args.fuzzy_folds)
        fz = fz[fz["system"] == "decision_tree"].set_index(["repeat", "fold"])
        out = []
        for name in models:
            b = res[res["system"] == name].set_index(["repeat", "fold"])
            j = b.join(fz, lsuffix="_base", rsuffix="_fuzzydt", how="inner")
            d_auc = j["auc_fuzzydt"] - j["auc_base"]
            d_cost = j["cost_per_case_fuzzydt"] - j["cost_per_case_base"]
            out.append(dict(baseline=name, n_folds=len(j), mean_auc_fuzzy_dt_minus_baseline=d_auc.mean(),
                            sd=d_auc.std(), folds_fuzzy_dt_higher=int((d_auc > 0).sum()),
                            mean_cost_fuzzy_dt_minus_baseline=d_cost.mean(),
                            folds_fuzzy_dt_cheaper=int((d_cost < 0).sum())))
        pdiff = pd.DataFrame(out).round(4)
        pdiff.to_csv(os.path.join(args.out, "paired_vs_fuzzy_dt.csv"), index=False)
        print("\n=== Decision Tree fuzzy dikurangi baseline (per fold berpasangan) ===")
        print(pdiff.to_string(index=False))
    else:
        print("\n(Lewati selisih berpasangan: berikan --fuzzy-folds dengan fold_metrics.csv yang sesuai.)")
    print("\nBaseline 'tolak semua' = %.3f; 'setujui semua' = %.3f"
          % (eg.COST_GOOD_REJECTED * np.mean(y == 0), eg.COST_BAD_APPROVED * np.mean(y == 1)))
    print("Keluaran di:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
