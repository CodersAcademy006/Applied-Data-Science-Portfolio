# 2015 US flight delays: what can be known 2 hours before departure?

**Data source:** [Kaggle, usdot/flight-delays (US DOT on-time data)](https://www.kaggle.com/datasets/usdot/flight-delays)

About 5.8 million domestic US flights in 2015 (DOT on-time file, Kaggle `usdot/flight-delays`). An airline operations desk has to decide two hours before a flight leaves whether to rebook, hold a gate or add a crew. This study asks what a model may legitimately know at that moment and how well it does with it.

**Status: full run finished on Kaggle (all stages ok, no error cells). Numbers below come from `reports/results.json`.**

**Read first (after the run):** `reports/report.html` (every figure with its takeaway, click to zoom) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## The way this study thinks
1. **The moment of prediction.** I fix it at 2 hours before the scheduled departure and list every column by when it exists. Taxi time, departure delay and the five delay-cause columns only exist after the flight starts, so they are leaks. Notebook 00 measures how much each leaks.
2. **Delay cascades.** One aircraft flies several legs a day. A feature built from the same aircraft's previous leg uses only what had finished by 2 hours before this flight. The previous leg is visible for only part of the flights, and the study measures how large that part is.
3. **Airport and airline effects, time of day, season, routes.** Late rate by hour, airline, airport, route, month and holiday, each with a written hypothesis and a computed verdict.
4. **Cancellations are their own, rarer question** with winter storms and weather, scored by how many true cancellations sit among the flights a team watches most closely.
5. **Two targets:** delayed 15+ minutes (classification) and minutes late as a 10th-50th-90th percentile range with measured coverage and a calibration step.
6. **Validation that matches use.** Train January to September, tune October, exam November to December (opened once). Experiments use three forward folds by month. Simple rule tables (airline by hour and others) are the baseline to beat.

## Sampling
Every departure from ATL, ORD and DFW (weight 1) plus a random 5% of all other departures (weight 20). Chain and airport features are computed on **all** rows before sampling, so a sampled flight still knows about its unsampled earlier leg. Notebook 00 checks that the weights recover the true monthly and airport totals.

## Results in plain words
Exam = November and December 2015, opened once. 193,168 sampled flights; 18.2% of them landed 15 or more minutes late.

* **Late or not.** The model reaches exam AUC 0.758 (95% range 0.747 to 0.771). AUC is the chance that a random late flight gets a higher score than a random on-time one (0.5 is a coin flip). The best simple rule table, airline by hour plus a late previous leg, reaches 0.622. The gain is +0.137 (range +0.125 to +0.148) and the model came out ahead in all 200 redraws of the exam days.
* **The champion beats the simple rival by a wide margin.** On the October tuning month logistic regression scores 0.698 and boosting 0.735, and tuning moved boosting by only 0.004. The last step up in training rows (60,000 to 400,000) adds +0.013 AUC.
* **What carries the signal.** The previous leg of the same aircraft: adding the aircraft chain lifts schedule-only AUC (0.634) by +0.098, the airport state by +0.032. Dropping the chain costs the full model 0.080 AUC. The top feature by shuffling and by SHAP is `prev_dep_delay` (a previous leg that left late). The two rankings agree with a rank correlation of 0.68 and share 3 of their top 5.
* **The leak.** `DEPARTURE_DELAY` alone scores AUC 0.925 and lifts the October model from 0.735 to 0.926. It does not exist at the prediction moment, so it stays out.
* **Calibration.** The predicted late rate is 16.8% against 18.2% real, so the model is a little optimistic. Decile gaps average 1.5 points. Daily predicted and actual late rates correlate at 0.94 (0.83 for the rule); the worst day is 23 December (actual 42%, predicted 29%).
* **Minutes late as a range.** The 10th to 90th percentile range is meant to cover 80%. After a calibration step it covers 77.6% of exam flights (it covered 71.7% before), so it still falls short. Its average width is 48 minutes.
* **Cancellations.** The cancellation rate is 1.34%. The model has PR-AUC 0.542 (average precision for a rare event) and its riskiest 1% of flights hold 41% of the cancellations.
* **Where the model is weaker.** It ranks flights better than the rule inside 25 of 25 busy airports and 13 of 13 big airlines, but its late-rate bias reaches -8.1 points at SLC. Gains over the rule are smallest when the previous leg had already landed (+0.022).
* **Hypotheses.** Of 12 written before testing, 8 were confirmed. H2 (late previous leg doubles the late rate) was not: the ratio is 1.31. H4 (hubs differ by 2 points or more) was not: +1.4 points. H7 (five worst days hold 20% of cancellations) was not: 16.7%. H11 (the best single feature is an airport-state one) was not: it is `prev_dep_delay`.

## Kaggle run time
Seconds on a Kaggle CPU: data build 57, notebook 00 = 27, 01 = 65, 02 = 175, 03 = 116 (whole run 547 s including the smoke checks). Notebooks 01, 02 and 03 run above the 60 second target; 02 is the slowest by far (many model fits and the quantile models) and 03 comes next (200 bootstrap redraws, SHAP, partial dependence).

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | timeline of one flight, raw rows, empty cells, junk airport codes and their repair, sample weights checked against the full file, the leak table with proof |
| `notebooks/01_audit_and_eda` | audit, 12 hypotheses with computed verdicts, time of day, aircraft cascades, airlines, airports, routes, season, cancellations, feature screening |
| `notebooks/02_baselines_and_models` | rule baselines, random against time split, feature-group ladder and drop-one test, leak demo, logistic and boosting, tuning, weights, quantile ranges with conformal calibration, cancellation rare-event model |
| `notebooks/03_final_exam_and_interpretation` | exam with day-bootstrap ranges, calibration, gain curve, daily drift, minutes-late coverage, airport-level error table, cancellations, permutation importance, SHAP, partial dependence |
| `src/` | data repair and clocks, features and rules, models and scores, `synth.py` (made-up frame for smoke runs only) |
| `tests/test_smoke.py` | checks clock conversion, code repair, that chain and airport features use only the past, weights, splits |
| `get_data.py` | builds the weighted sample from `flights.csv` |
| `kaggle/` | runner and metadata for the full run (private kernel) |
| `NOTES.md`, `HANDOFF.md` | working notes and next steps |

## Run it
```
python get_data.py                      # needs flights.csv (Kaggle input or data/raw/), about 6 GB RAM, run on Kaggle
jupytext --to ipynb notebooks/*.py && jupyter nbconvert --execute --inplace notebooks/0*.ipynb
python build_report.py
FLIGHTS_SAMPLE=1 python get_data.py --synthetic && FLIGHTS_SAMPLE=1 python -m pytest -q tests   # smoke on made-up data
```
Smoke mode (`FLIGHTS_SAMPLE=1`) writes figures to `/tmp/flights_smoke`, never into the project. Its numbers are noise.

## Limits
One lead time (2 hours), one year (2015), no weather forecast as an input, noise at small airports because of the 5% sample, and the cancellation timing assumption described in notebook 03 section 7. The minutes-late range under-covers (77.6% against a target of 80%).

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
