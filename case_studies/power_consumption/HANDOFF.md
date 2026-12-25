# Handoff: Household power case study (issue #9, branch case/power_consumption)

## Status
Code complete and smoked. No full run yet and nothing pushed to Kaggle by me. README and NOTES hold TODO-after-run placeholders.

## What was checked on the Mac
* `POWER_SAMPLE=1 pytest tests`: 7 tests pass (no zero fill, features, rules and Holt-Winters use only the past, folds keep the gap and stay out of the exam, backtest, conformal width, hourly features).
* All four notebooks run in smoke mode: 60 figures total. build_report.py builds html and pdf from the smoke output in /tmp/power_smoke.
* Smoke data is the REAL hourly series (get_data.py streams the 20 MB zip in chunks and keeps small tables built from all 2,075,259 rows; the 133 MB text is never saved). Only the minute-level cells of notebook 00 use a 20,753-row sample. Smoke sizes: 2x2 tuning grid, 20 bootstrap draws, 40 SHAP rows, 3 horizons.
* Smoke timings (seconds): nb00 6, nb01 10, nb02 40, nb03 33.

## Next steps for the lead
1. `mkdir /tmp/pk && cp kaggle/runner.py kaggle/kernel-metadata.json /tmp/pk && cd /tmp/pk && kaggle kernels push -p .` (id srijan1upadhyay/power-consumption-case-study, private, CPU, internet on). The branch is already on origin.
2. Poll `kaggle kernels status srijan1upadhyay/power-consumption-case-study`, then `kaggle kernels output srijan1upadhyay/power-consumption-case-study -p /tmp/pk_out` (never into the repo).
3. Check `out/status.json` and `out/run_log.txt` (the smoke stages come first). Copy `out/notebooks/*.ipynb` into `notebooks/` and `out/reports/` into `reports/`.
4. Open at least 12 real PNGs from reports/figures and read each caption against its picture. Captions are f-strings, so numbers match, but words like "above" or "below" need a look.
5. Fill the README results table and NOTES findings from reports/results.json (search TODO-after-run). No PR unless asked.

## Known risks
* Full-run time is not measured. Heavy parts: nb02 tuning grid (12 settings x 3 folds), ablations (16 fits), horizon loop (7 horizons), nb03 SHAP permutation explainer on 180 rows. Per-notebook timeout 900 s, whole-run deadline 90 minutes.
* HistGradientBoosting hung on this Mac with several OpenMP threads. The Kaggle runner uses OMP_NUM_THREADS=2 (Linux, should be fine); set it to 1 if a stage times out.
* In smoke the exam holds no odd day, so the odd-day comparison figure shows text only. The full run may differ.
* The "same day last year" rule has no value in the first year; rules are scored only where they have a value.
* Notebook 01 describes the exam days too (STL, odd days). No model choice uses it; the notebook says so.
