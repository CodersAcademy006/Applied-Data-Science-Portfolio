# Online Retail II: who will buy again within 90 days?

**Data source:** [UCI, Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

A UK online wholesaler of gifts and homeware, every invoice line from 1 Dec 2009 to 9 Dec 2011 (UCI "Online Retail II", 1,067,371 rows). I clean the data, explore it with written-down guesses, group customers (RFM and clustering), look at cohorts and lifetime value, then build and honestly test a model that predicts whether a customer orders again in the next 90 days.

**Read first:** `reports/report.html` (every figure with its takeaway, click to zoom) or `reports/report.pdf`. The story is in four notebooks under `notebooks/` (run top to bottom, executed copies are included).

## Results in plain words
- **22.8% of the rows have no Customer ID** (guest checkouts, 13.1% of sales money). They are left out because they cannot be followed over time. 5,852 registered customers remain.
- The top 20% of customers bring 77% of revenue.
- Four customer groups (chosen by silhouette inside a 4 to 6 range and by what a marketing team can act on). "Champions" are 19% of customers and 72% of revenue. Each group has a plain description and a suggested action in notebook 01.
- A customer's first month is when most are lost: 21% of a cohort is still active in month 1.
- A simple lifetime-value formula ranks customers about as well as "spend over the last 12 months" and is slightly worse (0.59 against 0.62 rank correlation).
- **Final exam** (cutoff 9 Sep 2011, opened once, 5,253 customers): AUC 0.794 (95% range 0.782 to 0.806) for logistic regression against 0.747 for the best simple rule ("most orders so far"). AUC is the chance the model ranks a returning customer above a non-returning one; 0.5 is a coin flip. The gain is real but modest: contacting the 20% least likely to return reaches 30% of true lapsers with the model and 28% with the rule.
- The model's own percentages are slightly too pessimistic (average gap 0.080). A recalibration I tried made it worse, so I kept the raw ones.
- Total spend drives the prediction most (permutation importance, SHAP and partial dependence agree).

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | read raw rows, write notes |
| `notebooks/01_audit_and_eda` | audit with logged rules, 11 hypotheses with verdicts, RFM clusters, cohorts, CLV |
| `notebooks/02_repeat_purchase_model` | time-ordered validation, baselines, experiments, tuning, learning curve |
| `notebooks/03_final_exam_and_interpretation` | exam, bootstrap, calibration, mistakes, permutation importance, SHAP, partial dependence |
| `src/` | data cleaning, features, models |
| `tests/test_smoke.py` | pipeline check on a small sample |
| `get_data.py` | downloads the file and caches it as parquet |
| `kaggle/` | runner for the full run (private Kaggle kernel) |
| `NOTES.md` | findings in order, failures and their guards |
| `reports/` | 52 figures, `captions.json`, `results.json`, `report.html`, `report.pdf` |

## Run it
```
python get_data.py                       # about 100 s, about 3 GB RAM
jupytext --to ipynb notebooks/*.py && jupyter nbconvert --execute --inplace notebooks/0*.ipynb
python build_report.py
RETAIL_SAMPLE=1 python -m pytest -q tests   # small-sample smoke test
```
For a quick code check on a small machine run `python get_data.py --sample` and set `RETAIL_SAMPLE=1`. Metrics from the sample are noise.

## Limits
One exam window (Sep to Dec 2011, includes the Christmas run-up); guest checkouts excluded; the CLV formula is crude; see `NOTES.md`.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
