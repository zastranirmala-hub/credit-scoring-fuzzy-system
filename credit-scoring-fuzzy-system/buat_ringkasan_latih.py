import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import evaluasi_german as eg

DUR_LABELS = ["Short", "Medium", "Long"]
AMT_LABELS = ["Small", "Medium", "Large"]


def crisp_cutoffs(pts, grid):
    """Batas nilai tempat istilah tegas (keanggotaan tertinggi) berganti."""
    terms = eg.mf3(grid, pts).argmax(axis=1)
    cuts = []
    for k in (1, 2):
        cuts.append(float(grid[np.argmax(terms >= k)]))
    return cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/german.data")
    ap.add_argument("--prompt", default="data/prompt_v1.txt")
    ap.add_argument("--out", default="data_informed")
    ap.add_argument("--test-size", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = eg.load_german(args.data)
    y = df["bad"].values
    mu_d, mu_a, mu_g = eg.membership(df["duration"].values, df["amount"].values, df["acc"].values)
    cd, ca, cg = eg.crisp_terms(mu_d, mu_a, mu_g)

    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=args.test_size, stratify=y, random_state=args.seed)
    split = pd.DataFrame({"row": np.concatenate([tr, te]),
                          "set": ["train"] * len(tr) + ["test"] * len(te)}).sort_values("row")
    split.to_csv(out / f"split_seed{args.seed}.csv", index=False)

    ytr = y[tr]
    n_tr, bad_tr = len(tr), ytr.mean() * 100

    # ringkasan per istilah (hanya data latih)
    rows_term = []
    for name, codes, labels in (("duration", cd[tr], DUR_LABELS), ("credit_amount", ca[tr], AMT_LABELS),
                                ("checking_status", cg[tr], eg.ACC_GROUPS)):
        for k, lab in enumerate(labels):
            m = codes == k
            rows_term.append([name, lab, int(m.sum()), round(100 * ytr[m].mean(), 1) if m.sum() else np.nan])
    term_df = pd.DataFrame(rows_term, columns=["variable", "term", "n", "bad_rate_pct"])

    # ringkasan per sel (36 kombinasi)
    rows_cell = []
    for i, (d, a, g) in enumerate(eg.CELLS):
        m = (cd[tr] == d) & (ca[tr] == a) & (cg[tr] == g)
        rows_cell.append([f"R{i + 1:02d}", DUR_LABELS[d], AMT_LABELS[a], eg.ACC_GROUPS[g], int(m.sum()),
                          round(100 * ytr[m].mean(), 1) if m.sum() else np.nan])
    cell_df = pd.DataFrame(rows_cell, columns=["id", "duration", "credit_amount", "checking_status", "n", "bad_rate_pct"])
    term_df.to_csv(out / "train_summary_terms.csv", index=False)
    cell_df.to_csv(out / "train_summary_cells.csv", index=False)

    dur_cuts = crisp_cutoffs(eg.DUR_PTS, np.arange(4, 73, 0.5))
    amt_cuts = crisp_cutoffs(eg.AMT_PTS, np.arange(250, 18501, 5.0))

    def fmt(v):
        return "n/a (no applicants)" if pd.isna(v) else f"{v:.1f}%"

    lines = []
    lines.append("")
    lines.append("ADDITIONAL INFORMATION: TRAINING DATA SUMMARY")
    lines.append(f"You are also given summary statistics from a training sample of {n_tr} past loan applicants, "
                 f"of whom {bad_tr:.1f}% later defaulted (bad credit). Each applicant is assigned to the term with the "
                 "highest membership: "
                 f"duration is Short below about {dur_cuts[0]:.0f} months, Medium from about {dur_cuts[0]:.0f} to {dur_cuts[1]:.0f}, "
                 f"Long from about {dur_cuts[1]:.0f}; credit amount is Small below about {amt_cuts[0]:.0f}, Medium from about "
                 f"{amt_cuts[0]:.0f} to {amt_cuts[1]:.0f}, Large from about {amt_cuts[1]:.0f}. "
                 "Checking status A to D is as defined above.")
    lines.append("")
    lines.append("Default rate by single variable (variable | term | applicants | default rate):")
    for _, r in term_df.iterrows():
        lines.append(f"{r['variable']} | {r['term']} | {r['n']} | {fmt(r['bad_rate_pct'])}")
    lines.append("")
    lines.append("Default rate by rule cell (ID | duration | credit_amount | checking_status | applicants | default rate):")
    for _, r in cell_df.iterrows():
        lines.append(f"{r['id']} | {r['duration']} | {r['credit_amount']} | {r['checking_status']} | {r['n']} | {fmt(r['bad_rate_pct'])}")
    lines.append("")
    lines.append("Use this evidence together with your credit-risk expertise to set the risk level of each of the 36 "
                 "combinations. Cells with few applicants are unreliable; use judgement there. "
                 "Keep exactly the same output format as before: 36 rows, the same columns, and a rationale of at most 15 words.")

    base = Path(args.prompt).read_text(encoding="utf-8-sig").rstrip()
    (out / "prompt_v2_informed.txt").write_text(base + "\n" + "\n".join(lines) + "\n", encoding="utf-8")

    print(f"Latih: {n_tr} (kredit buruk {bad_tr:.1f}%), uji: {len(te)} (kredit buruk {y[te].mean() * 100:.1f}%)")
    print(f"Berkas di: {out.resolve()}")
    print("  prompt_v2_informed.txt, split_seed%d.csv, train_summary_terms.csv, train_summary_cells.csv" % args.seed)
    print("Sel dengan < 10 pemohon latih:", int((cell_df['n'] < 10).sum()), "dari 36")


if __name__ == "__main__":
    main()
