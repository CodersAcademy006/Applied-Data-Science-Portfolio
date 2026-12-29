# Backblaze Drive Stats: how long do hard drives live, and can SMART warn 30 days ahead?

**Data source:** [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)

Issue #17. Branch `case/backblaze`. Status: full local rerun on the Mac of two quarters of 2025 (Q1 and Q2), every stage passing, 57 figures. Executed notebooks are in `notebooks/*.ipynb`; figures, captions, `results.json` and the HTML and PDF report are in `reports/`. All numbers below come from that run.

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

**Can SMART warn 30 days ahead?** Only about 0.124% of drive-days have a failure in the next 30 days, so a model with no skill scores an average precision of 0.0012 on development data and 0.0010 on the exam. Development results with whole-drive folds: best dumb rule average precision 0.048 (the rule "any of five counters above zero" catches 82% of failing drives), chosen model logistic regression with 0.116 in the tuning folds (0.105 out-of-fold; boosted trees 0.060 to 0.068 depending on the table). A random row split would have looked 0.32 better than the honest whole-drive split, which is why every later number uses whole drives. The chosen alert budget stayed at 5 alerts per 1,000 drive-days; the frozen threshold moved from 0.0321 to 0.0298.

**Final exam (opened once).** Exam size: 179,555 rows and 381 failing drives. Champion logistic regression: average precision 0.075 (95% range 0.053 to 0.160), AUC 0.846, against 0.029 for the best rule and 0.0010 for no skill. The champion's range and the rule's range overlap, so the exam cannot rank them on average precision. The champion catches 37% of failing drives with a median warning of 19.5 days, while the "any of five" rule catches 79% of them but rings far more false alarms. The other model family (boosted trees) scored 0.039, below the champion. Of the failures the champion missed, 34% had all five warning counters at zero on their last day. The frozen threshold rang 3.3 alerts per 1,000 drive-days on the exam against the budget of 5, and the weekly alert rate in figure 45 stayed between 3.1 and 3.5. At assumed prices of $1,500 for a surprise failure and $150 for an early swap, doing nothing costs about $31,360 per 1,000 drive-years on the exam ($34,389 on development data) and the champion saves about $7,392 (range $4,578 to $9,806). It breaks even when a surprise failure costs 3.8 times an early swap. The counter rule loses money at these prices (about $50,053 per 1,000 drive-years). Permutation and SHAP importance only partly agree (rank correlation 0.42); both put SMART 198 first and SMART 197 and 187 in the top four.

**Read this first.** The exam set holds 381 failing drives, so the ranges are wide (figure 42). SHAP pushes for SMART 198 reach tens of log-odds (figure 56) because the straight-line model extrapolates on raw counter values, so the order of the columns is the useful part of that figure and the size of the pushes is an artefact. The hand-written Cox fit and lifelines agree on the 40,000-drive cross-check (largest coefficient difference 0.040; lifelines needed a smaller step size on its second try), so the hazard ratios are confirmed by a second implementation on that subset.

## Limits
Two quarters show a slice of each drive's life; age comes from SMART 9 and the survival curve joins different drives at different ages, so cohort effects (a model that is old and also a bad batch) mix into the age curve. Cost figures are assumed prices. Drives that leave the files without a failure flag are treated as censored or healthy. SMART 187 and 188 are filled only for some makers, so a missing value is read as zero by the logistic regression. The Cox cross-check with lifelines ran on a 40,000-drive subset, not on all drives.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
