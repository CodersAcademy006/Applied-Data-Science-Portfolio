# Backblaze Drive Stats: how long do hard drives live, and can SMART warn 30 days ahead?

Issue #17. Branch `case/backblaze`. Status: the full Kaggle run on two quarters of 2025 (Q1 and Q2) finished with every stage passing and 57 figures. Executed notebooks are in `notebooks/*.ipynb`, figures, captions, `results.json` and the HTML and PDF report are in `reports/`. A few code fixes made after reading the figures are waiting for a rerun (see the end of this file and NOTES.md), so the numbers below are from the run before those fixes.

## The question in plain words
Backblaze writes one line per drive per day: model, size and the drive's own health counters (SMART). When a drive dies its last line carries `failure = 1`. Two questions:
1. **How long do drives live**, and does it depend on maker, model, size and age? This is a time-to-event question, so drives that are still running are handled as censored and kept in the analysis for exactly as long as they were watched.
2. **Given today's readings, will this drive fail in the next 30 days?** Judged with whole-drive and later-day splits, alerts per 1,000 drive-days, lead time and a labelled cost story.

## How it differs from the other case studies
The data is rebuilt into one row per drive (first day, last day, failed or censored) and analysed with survival tools written by hand: Kaplan-Meier with delayed entry (drives enter the files at their own age), log-rank test, hazard by age (bathtub check), exact Poisson ranges for the annual failure rate, a funnel plot for small fleets and a Cox model. The prediction part is built around alert budgets, lead time and cost, with a leak check on the failure-day row.

## Notebooks (`notebooks/*.py`, jupytext percent format)
| file | what it does |
|---|---|
| 00_what_we_have | raw rows, columns, junk codes, weights, fleet size, example drive lives |
| 01_audit_and_eda | one row per drive, censoring and delayed entry, KM curves, hazard by age, AFR per model, Cox, SMART audit, leak check, hypotheses with computed verdicts |
| 02_models_on_development_data | dumb rules, random-versus-drive split demo, logistic regression and boosted trees, ablations, alert budget, lead time, cost, frozen choices in `reports/chosen.json` |
| 03_final_exam_and_interpretation | sealed exam opened once, bootstrap by drive, error analysis, cost with assumptions, permutation, SHAP, partial dependence |

## Data and licence
Backblaze Drive Stats, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data . Free to use with credit to Backblaze; the data itself may not be sold. This repo holds code and figures only. `get_data.py` downloads the quarters in `BB_QUARTERS` (default `Q1_2025,Q2_2025`, about 1 GB each), reads every daily file twice, and keeps one line for every drive plus every row of failed drives plus a 1-in-40 hashed sample of healthy drives (weight 40). The raw download happens on Kaggle only.

## Run
- Tests (Mac, made-up frame): `BACKBLAZE_SAMPLE=1 python -m pytest -q tests`.
- Full run: `kaggle/runner.py` (private script kernel `srijan1upadhyay/backblaze-case-study`). It smokes all notebooks first, then runs them on the real data and builds `reports/report.html` and `report.pdf`.

## Results
All numbers come from `reports/results.json`. Figure 42 and the other figures in `reports/figures/` hold the 95% ranges.

**The fleet.** 327,906 drives and 2,128 failures over 181 days (Jan to Jun 2025). 327,466 drives had a usable age and 2,127 of those failed, over 154,771 drive-years watched. The whole-fleet yearly failure rate is 1.37%.

**How long drives live.** Chance a drive is still alive: 97.7% at age 3 years and 95.2% at age 5 years (Kaplan-Meier with delayed entry). Failure rate rises with age: an old-versus-middle-aged comparison confirms that drives past 5 years fail more (hypothesis H2), while young drives are not clearly worse than mid-life ones (H1, unclear). The bathtub verdict from the code is "a rising curve: old drives fail more, young drives are not clearly worse". Makers differ (log-rank p = 3.9e-18, H3 confirmed). Hazard ratios against Seagate in the Cox model: HGST 1.52, Toshiba 1.50, Western Digital 0.92. Drives with SMART 5 above zero on their first day have a failure rate 6.5 times higher, SMART 197 above zero 10.1 times, SMART 187 above zero 2.5 times. Small fleets scatter more (H6 confirmed). The guess that 12 TB and larger drives fail more was rejected on the simple comparison (H4), although the Cox model gives a ratio of 1.19 per 4 TB once maker and the day-one counters are held fixed. Counters 187 and 188 exist for only some makers (H7 confirmed). Reading the failure-day row would be a leak risk (H8 confirmed).

**Can SMART warn 30 days ahead?** Only about 0.126% of drive-days have a failure in the next 30 days, so a model with no skill scores an average precision of 0.0016 on the exam. Development results with whole-drive folds: best dumb rule average precision 0.045 (the rule "any of five counters above zero" catches 84% of failing drives), chosen model logistic regression with 0.121 (boosted trees 0.055 to 0.073 depending on the table). A random row split would have looked 0.31 better than the honest whole-drive split, which is why every later number uses whole drives.

**Final exam (opened once).** Champion logistic regression: average precision 0.093, AUC 0.851, against 0.043 for the best rule and 0.0016 for no skill. It catches 39% of failing drives with a median warning of 14.5 days, while the "any of five" rule catches 83% of them but rings far more false alarms. Of the failures the champion missed, 29% had all five warning counters at zero. At assumed prices of $1,500 for a surprise failure and $150 for an early swap, the champion saves about $8,273 per 1,000 drive-years on the exam, and it breaks even when a surprise failure costs 4.4 times an early swap. Permutation and SHAP importance agree on the main drivers (rank correlation 0.82).

**Read this first.** The exam set holds 302 failing drives, so the ranges are wide (figure 42). Two defects were found after the run: the last month of the exam had no healthy-drive rows, which inflates the weighted exam rates, and the dollar figures in the development tables were scaled wrongly. Both are fixed in the code and the numbers above will move after the rerun. Treat the exam average precision, the weighted rates and every dollar figure as provisional.

## Limits (known before the run)
Two quarters show a slice of each drive's life; age comes from SMART 9 and the survival curve joins different drives at different ages, so cohort effects (a model that is old and also a bad batch) mix into the age curve. Cost figures are assumed prices. Drives that leave the files without a failure flag are treated as censored or healthy. SMART 187 and 188 are filled only for some makers, so a missing value is read as zero by the logistic regression. The hand-written Cox fit did not match the lifelines cross-check (see NOTES.md), so the hazard ratios are unverified against a second implementation.
