# Backblaze Drive Stats: how long do hard drives live, and can SMART warn 30 days ahead?

Issue #17. Branch `case/backblaze`. Status: code written and smoke-tested on a made-up frame. The full run on Kaggle is TODO-after-run, so this README holds no result numbers yet.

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
TODO-after-run: fill from `reports/results.json` (fleet failure rate, survival at 3 and 5 years, bathtub verdict, hypothesis verdicts, exam average precision and drive recall with ranges, break-even cost ratio).

## Limits (known before the run)
One or two quarters show a slice of each drive's life; age comes from SMART 9 and the survival curve joins different drives at different ages. Cost figures are assumed prices. Drives that leave the files without a failure flag are treated as censored or healthy.
