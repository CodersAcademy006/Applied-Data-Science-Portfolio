# Flights project: working notes

Plain notes in the order I found things. The notebooks hold the evidence; this file is the short version. **TODO-after-run: fill every line below from `reports/results.json` after the Kaggle run.** Nothing here may carry a number that was not computed.

## What the raw file looked like (notebook 00)
- TODO rows, months, tail numbers missing.
- Numeric airport codes: first month, how many repaired, how many remain (`airport numbers found`, `airport numbers repaired`, `origin rows still numeric after repair %`).
- Rule A (cancelled rows have empty times) and rule B (cause columns only filled when 15+ late): shares in results.json.
- Weights: `max monthly total error of weighted sample %`, `late-rate miss, weighted/unweighted`.
- Leaks: `best single leak column`, `best single leak AUC`.

## Hypotheses (notebook 01)
- H1 to H12: copy each verdict line from the executed notebook.

## Models (notebook 02)
- Best simple rule and its AUC; random-split optimism; ladder gains of airport state and aircraft chain; leaked-column AUC; tuned settings; weights decision; quantile coverage before and after calibration; cancellation PR-AUC and recall at the riskiest 1%.

## Exam (notebook 03)
- `EXAM AUC model` against `EXAM AUC best rule` with the range of the gain; calibration gap; daily correlation; coverage; airport table (`reports/airport_error_table.csv`); cancellation catch rate; top features by permutation and SHAP and their agreement.

## Failures and guards
- Smoke run (made-up data) found no failures that would not show on real data. Real-run failures: TODO (add each with its guard, and add to the repo's kaggle/KAGGLE_PITFALLS.md when one exists).
- Guard: `get_data.py` asserts nothing about row count yet. TODO: after the first full run, add `EXPECT_ROWS = 5,819,079` check if the count matches.
