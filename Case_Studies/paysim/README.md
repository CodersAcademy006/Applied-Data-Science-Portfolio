# PaySim: finding fraud in synthetic mobile-money transfers

PaySim is a **simulated** month of mobile-money traffic (cash in, cash out, transfers, payments), with sender and receiver balances and a fraud label. This study is about method on honest terms: what the file's built-in fraud flag really catches, where fraud can live at all, which columns give the answer away, and how a very small readable rule list compares with boosted trees. Because the data is made up, a score here says how well a method finds the simulator's pattern, not how a real bank would do.

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`, produced by the Kaggle run. TODO-after-run: results below.

## What is different from the card-fraud study in this repo
That study works on anonymous PCA columns. PaySim has account ids and balances, so this one asks different questions:
1. How much does the built-in `isFlaggedFraud` rule catch? (notebook 00, figure `flag_catch`)
2. Fraud in which transaction types? A chi-square check and a "frauds lost if I drop the rest" count restrict the scope (notebook 01).
3. Do the balance books add up, and which columns are only known after the money moves (post-event)? Every model is scored with and without them (notebooks 01, 02, 03).
4. Account history built from earlier hours only (receiver activity, receiver's confirmed past frauds with a 24 hour label delay), with a forward-in-time split by hour.
5. Fraud share by hour of day and the analyst workload it implies (notebooks 01, 03).
6. A rule list with a handful of leaves against boosted trees, on a fixed review budget.

## Sampling and weights
The full file is read on Kaggle (it is too big for a laptop). Only `TRANSFER` and `CASH_OUT` rows are modelled (proof in notebook 01). The sample keeps **every** fraud and a fixed 5% of normal rows. Each kept normal row has weight 20 (1 divided by the share), each fraud weight 1. Every score (PR score, AUC, recall at a review budget, precision) is computed with these weights, so it describes real traffic. Notebook 00 shows the weighted fraud rate matches the full file; notebook 02 shows what the numbers would look like without weights and whether training on fewer normals changes the score. Account history features are computed on the full file before sampling.

## Results in plain words
TODO-after-run. Numbers come from `reports/results.json` after the Kaggle run (flag recall, exam PR score with its 95% range, recall at a 0.5% review budget, post-event leak size, rule list against boosted trees).

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | raw rows, types, zeros, account repeats, the flag, Benford check, sample design |
| `notebooks/01_audit_and_eda` | ten written-down guesses with computed verdicts, books-add-up checks, hour rhythm, mule accounts, leak hunt |
| `notebooks/02_models_on_dev_period` | forward folds, dumb-rule baselines, idea ladder, leak ablation, tuning, weights check, rule list |
| `notebooks/03_sealed_exam_and_interpretation` | exam opened once, bootstrap ranges, alerts at real scale, calibration, errors, permutation and SHAP, partial dependence |
| `src/` | data loading and past-only features, feature groups, weighted models, text helpers |
| `tests/test_smoke.py` | pipeline check on a synthetic frame (no leakage, weights restore the real mix) |
| `get_data.py` | builds `data/full.parquet` and `data/sample.parquet` from the Kaggle csv |
| `kaggle/` | private CPU kernel runner (smokes first, then runs everything) |
| `build_report.py` | writes `reports/report.html` and `reports/report.pdf` |
| `NOTES.md`, `HANDOFF.md` | running notes and next steps |

## Run it
```
python get_data.py                 # on Kaggle with dataset ealaxi/paysim1 attached; needs several GB of RAM
jupytext --to ipynb notebooks/*.py && jupyter nbconvert --execute --inplace notebooks/0*.ipynb
python build_report.py
PAYSIM_SAMPLE=1 python -m pytest -q tests     # synthetic stand-in, writes only under /tmp/paysim_smoke
```
`PAYSIM_SAMPLE=1` swaps the real file for a 60,000-row made-up frame so the code can be checked on a small machine. Its metrics are noise.

## Limits
- Synthetic data: no real fraudster behaviour, no drift beyond the simulator's rules. Do not quote a score as a promise for real traffic.
- The fraud label is the simulator's, and several columns follow from how the simulator writes balances. That is why post-event columns are separated out.
- One month only, so the exam is 143 hours of one simulated period.
