# PaySim project: working notes

TODO-after-run: fill from `reports/results.json` after the Kaggle run. The notebooks hold the evidence; this file is the short version.

## Design decisions (made before the run)
- Scope: TRANSFER and CASH_OUT only. Notebook 01 tests this on all rows and counts frauds lost by dropping the other types.
- Sample: every fraud, 5% of normals, weights 1 and 20. All metrics use the weights. Past-only account features are computed on the full file, then sampled.
- Time split: hours 1-600 development (three forward folds 301-400, 401-500, 501-600), hours 601-743 sealed exam opened once in notebook 03.
- Same-hour rows never count as "past" (order inside an hour is unknown). Fraud labels feed the receiver history only after a 24 hour delay.
- Post-event columns (new balances and anything from them) are separated; the headline model uses only pre-event columns.
- Alert threshold is chosen from development out-of-fold scores and applied unchanged to the exam.

## Failures and guards
- Smoke on the Mac uses a synthetic frame (the file is 470 MB). Guard: kaggle/runner.py smokes all notebooks first, then runs real.
- matplotlib `boxplot(labels=...)` is gone in new versions and `tick_labels` is missing in old ones: use `set_xticklabels`.
- sklearn partial dependence refuses integer columns: cast to float first.
- Caption text that states a conclusion is built with `pick(condition, yes, no)` from computed numbers, never typed.
