# Comparing Expert, Decision Tree, and LLM Rule Bases in a Mamdani Fuzzy Inference System for Credit Scoring

Code, prompts, raw LLM outputs, rule tables and results for the manuscript of the same title.

## Contents

| Path | Content |
| --- | --- |
| `evaluasi_german.py` | Mamdani engine (NumPy), Decision Tree rule base, repeated cross-validation |
| `evaluasi_informed.py` | 700/300 holdout experiment (data-informed LLM) |
| `analisis_aturan.py` | Validation of LLM outputs, consensus, agreement measures |
| `analisis_kelompok.py` | Errors by checking-account group (Section 4.4, Table 2) |
| `baseline_logreg.py` | Non-fuzzy baselines |
| `ekspor_prediksi.py` | Export of prediction scores |
| `rulebase_stats.py` | Bootstrap, corrected resampled t-test, TOST, Holm adjustment, figures |
| `buat_ringkasan_latih.py` | Train/test split, training summary and informed prompt |
| `fis_scikit_fuzzy.py` | scikit-fuzzy implementation used to check the NumPy engine |
| `data/` | German Credit data, expert rules, prompt, five LLM outputs |
| `data_informed/` | Informed prompt, five LLM outputs, split and training summaries |
| `hasil*/` | Result files |
| `stats_cv/`, `stats_holdout/` | Statistical tests and plots |
| `predictions_*.csv` | Prediction scores |

## Installation

```bash
python -m pip install -r requirements.txt
```

`requirements_freeze.txt` records the package versions of the study environment (Python 3.14). It does not record the matplotlib version.

## Reproducing the results

Run from the repository root. The commands overwrite the result files in place.

```bash
# 1. Rule bases: validation, consensus, agreement
python analisis_aturan.py --data data --out hasil --prompt prompt_v1.txt
python analisis_aturan.py --data data_informed --out hasil_informed --prompt prompt_v2_informed.txt

# 2. Repeated cross-validation (10 folds x 5)
python evaluasi_german.py --repeats 5 --criterion cost --out hasil_eval
python evaluasi_german.py --repeats 5 --criterion youden --out hasil_eval_youden

# 3. Non-fuzzy baselines
python baseline_logreg.py --criterion cost --all-features --fuzzy-folds hasil_eval/fold_metrics.csv --out hasil_baseline
python baseline_logreg.py --criterion youden --all-features --fuzzy-folds hasil_eval_youden/fold_metrics.csv --out hasil_baseline_youden

# 4. Holdout experiment
python evaluasi_informed.py

# 5. Group analysis
python analisis_kelompok.py

# 6. Predictions and statistics
python ekspor_prediksi.py --part both --all-features
python rulebase_stats.py predictions_cv.csv --mode cv --ref Fuzzy_DT --pairs "Expert:LLM_consensus" --prob-models "LR_3var,LR_terms,Tree_3var,LR_all20" --outdir stats_cv
python rulebase_stats.py predictions_holdout.csv --mode holdout --ref LLM_data_consensus --pairs "Expert:LLM_noData_consensus,Fuzzy_DT:Lookup" --outdir stats_holdout
```

The data-informed prompt was generated with `python buat_ringkasan_latih.py`.

The scikit-fuzzy check is separate: see `python fis_scikit_fuzzy.py --help`.

## Reproducibility details

- **Folds:** stratified 10-fold, seeds 42 to 46. **Holdout split:** stratified 70/30, seed 42 (`data_informed/split_seed42.csv`).
- **Decision Tree:** depth 4, at least 20 samples per leaf, random state 42. Cell probabilities are cut at the 33rd and 67th percentiles of the training predictions.
- **Output membership functions (triangular):** Low (0, 0, 0.5), Medium (0, 0.5, 1), High (0.5, 1, 1). Centroid on 1,001 points of [0, 1].
- **Threshold search:** every distinct training score is a candidate; an applicant is predicted bad when score >= threshold. The criterion is the minimum 5:1 cost, or the maximum Youden index.
- **LLM:** Gemini web chat. Sampling parameters cannot be fixed, so new generations may differ. The raw outputs used in the study are included.
- Platform differences in floating-point arithmetic can change scores or thresholds in about the eighth decimal.

## Data

Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77. Licensed by the source under CC BY 4.0; `data/german.data` is included unchanged.

## Licence

Code: MIT License (see [LICENSE](LICENSE)). Data: CC BY 4.0 (UCI), included unchanged.
