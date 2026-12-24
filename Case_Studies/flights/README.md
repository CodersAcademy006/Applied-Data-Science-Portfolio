# 2015 US flight delays: what can be known 2 hours before departure?

About 5.8 million domestic US flights in 2015 (DOT on-time file, Kaggle `usdot/flight-delays`). An airline operations desk has to decide two hours before a flight leaves whether to rebook, hold a gate or add a crew. This study asks what a model may legitimately know at that moment and how well it does with it.

**Status: code complete and smoke-tested on a small made-up frame. Full numbers: TODO-after-run (the full run happens on Kaggle). Every figure below this line is a placeholder until `reports/results.json` exists.**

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
TODO-after-run. Fill from `reports/results.json` (keys that start with `EXAM`, plus `H1` to `H12` verdict lines in notebook 01).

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
TODO-after-run (the list in notebook 03 section 7 is the starting point: one lead time, one year, no weather forecast, noise at small airports, cancellation timing assumption).
