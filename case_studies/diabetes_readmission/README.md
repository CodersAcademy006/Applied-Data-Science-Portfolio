# Diabetes 130-US Hospitals: who comes back within 30 days?

**Data source:** [UCI, Diabetes 130-US hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

A case study on real hospital data. It predicts whether a diabetes patient is readmitted within 30 days of leaving the hospital, and checks how far the answer can be trusted.

**Data.** UCI dataset 296: 101,766 stays of 71,518 patients at 130 US hospitals, 1999 to 2008 (CC BY 4.0). Run `python get_data.py` to download it into `data/` (git-ignored).

## What to open
* `reports/report.html`: all 60 figures, each with a one-line takeaway built from computed numbers. Click a figure to zoom.
* `reports/report.pdf`: the same figures as a PDF.
* `notebooks/`: four executed notebooks (also kept as `.py` sources). Each step says why it is done.
* `NOTES.md`: the findings in short, the Kaggle log and where the run can be made faster.

## Headline numbers (all from the locked test set of 13,951 patients, opened once)
| Measure | Value | 95% range (patient-level bootstrap) |
|---|---|---|
| Base rate of 30-day returns | 11.6% | |
| PR-AUC (a model with no skill scores 0.116) | 0.224 | 0.206 to 0.243 |
| ROC-AUC | 0.671 | 0.659 to 0.682 |
| Recall at the threshold that gave precision 0.20 on practice data | 0.493 (exam precision 0.201) | 28.0% of discharges flagged |
| Recall in the riskiest 10% of discharges | 0.236 (lift 2.4 over random) | 0.218 to 0.253 |
| Calibration error (ECE) | 0.006 | |

Plain reading: the model ranks patients better than chance and better than the one-line rule "any inpatient stay last year" (PR-AUC 0.142), and its risk numbers can be read as probabilities. It stays a weak predictor, since most of the signal sits in one clue: earlier inpatient stays.

## Caveats
* A PR-AUC of 0.22 is modest. The logistic regression gets 0.210 on the same exam, and the gap to LightGBM (0.014) is small next to the bootstrap range (0.206 to 0.243). On practice folds LightGBM won all five folds.
* Subgroups: recall at the threshold runs from 0.35 to 0.53 across race groups (lowest for race recorded as Unknown) and from 0.45 (50-59) to 0.53 (70-79) across age bands. Women 0.50, men 0.48. Small groups have wide ranges (see figures 48 to 51).
* Race and age are recorded as they appear in the table (age in ten-year bands). The checks describe the model's behaviour and say nothing about causes.
* The data stops at 2008 and covers only 130 hospitals. The model has not been tested on other years or other systems.

## What was done
1. **Audit** (notebooks 00 and 01): `?` read as text and counted (weight 97% missing), died and hospice stays removed (2,423 stays), ICD-9 codes grouped, target defined as a return within 30 days.
2. **Split by patient**: 20% of patients locked away, 5-fold patient-grouped cross-validation on the rest (notebook 02).
3. **Baselines and experiments** (notebook 02): six models, row split against patient split, keeping died stays, group ablations, class weights, a small tuning grid, learning curve, split-seed stability, threshold choice.
4. **Exam and interpretation** (notebook 03): final score, calibration, age/race/gender checks, error analysis, permutation importance, SHAP, partial dependence.

## Layout
* `src/` data cleaning, features, models and helpers. `tests/` quick checks (`pytest tests`).
* `kaggle/run_all.py` runs all four notebooks on a private Kaggle CPU kernel (about 31 minutes, smoke pass included). `smoke.sh` runs one notebook on a 20,000-row sample for a quick code check.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
