# Diabetes 130-US Hospitals: who comes back within 30 days?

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
| PR-AUC (a model with no skill scores 0.116) | 0.224 | 0.206 to 0.246 |
| ROC-AUC | 0.666 | 0.653 to 0.680 |
| Recall at the threshold that gave precision 0.20 on practice data | 0.491 (exam precision 0.202) | 28% of discharges flagged |
| Recall in the riskiest 10% of discharges | 0.234 (lift 2.3 over random) | 0.218 to 0.252 |
| Calibration error (ECE) | 0.004 | |

Plain reading: the model ranks patients better than chance and better than the one-line rule "any inpatient stay last year" (PR-AUC 0.144), and its risk numbers can be read as probabilities. It stays a weak predictor, since most of the signal sits in one clue: earlier inpatient stays.

## Caveats
* A PR-AUC of 0.22 is modest. The logistic regression gets 0.206 on the same exam, and the gap to LightGBM (0.018) is inside the bootstrap range (half-range 0.020). On practice folds LightGBM won all five folds.
* Subgroups: recall at the threshold is about 0.5 for the larger race groups, and 0.25 for the 449 stays with race recorded as '?'. The age groups run from 0.46 (80+) to 0.60 (under 40). Small groups have wide ranges (see figures 48 to 51).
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
