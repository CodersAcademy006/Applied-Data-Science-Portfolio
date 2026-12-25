# PaySim: finding fraud in synthetic mobile-money transfers

**Data source:** [Kaggle, ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1)

PaySim is a **simulated** month of mobile-money traffic (cash in, cash out, transfers, payments), with sender and receiver balances and a fraud label. This study is about method on honest terms: what the file's built-in fraud flag really catches, where fraud can live at all, which columns give the answer away, and how a very small readable rule list compares with boosted trees. Because the data is made up, a score here says how well a method finds the simulator's pattern and nothing about how a real bank would do.

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`, produced by the Kaggle run.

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
Numbers come from `reports/results.json` and the figure captions (full Kaggle rerun, 61 figures). The data is simulated, so these numbers say how well each method finds the simulator's pattern. They say nothing about how a real bank would do.

* **The file's own flag is almost useless.** It marks 16 rows, all fraud, but that is 0.195% of the 8,213 frauds. On the exam it scores a PR score of 0.041.
* **Fraud lives in two transaction types only.** All 8,213 frauds sit in TRANSFER and CASH_OUT (43.5% of rows), so the study keeps just those two.
* **The simulator gives the fraud away.** In 97.6% of fraud rows the amount equals the sender's whole old balance, against 0.00% of normal rows. One plain rule, "sender emptied", scores a PR score of 0.968 on the exam (range 0.958 to 0.975).
* **Headline model:** boosted trees on columns known before the money moves scored 0.9995 on the exam (range 0.999 to 1.000). That beats the best plain rule by about 0.03, and the ranges do not overlap. On the development folds a 4-leaf tree matched or slightly beat boosted trees (1.000 against 0.999), so the extra machinery earns very little here. A 2-leaf rule list scored 0.965 on the exam.
* **Without any balance column** the score drops to 0.674 (range 0.624 to 0.712). Columns written after the transfer add almost nothing on top of the before-the-transfer ones (0.9998 against 0.9995 on the exam).
* **Alerts at the threshold picked on development (0.285):** the exam alerts on 3.62% of real traffic, 1,592 alerts, all fraud, with 8 frauds missed (recall 99.5%). All of the missed frauds are zero-amount rows.
* **Review budget of 0.5% of traffic:** recall is 0.138 for every model that works. That ceiling comes from the budget. Fraud is 3.64% of exam traffic, so 0.5% of reviews can never find more than 14% of it.
* **The period changed.** Fraud is 0.243% of development rows and 3.64% of exam rows (about 15 times more), so PR scores in the two periods are not directly comparable.
* **Hour of day:** fraud share is 7.11% in hours 0 to 5 and 0.18% in hours 8 to 19.
* **Importance:** permutation and SHAP agree (rank correlation 0.83) and both put `amount_eq_old` first. Shuffling it costs 0.941 PR. Nine of the 13 columns cost nothing when shuffled.
* **Calibration is not claimed.** Scores pile up at the two ends, only 2 score groups have enough rows, and the figure cannot say whether the probabilities mean what they say. Use the scores for ranking only.
* **Kaggle time:** notebook 00 took 39 s, 01 took 28 s, 02 took 92 s and 03 took 23 s. Notebook 02 misses the 60 second target; the data build took another 88 s.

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

## Where this was last run
Last full run: Kaggle CPU. Library versions were not recorded for that run (Kaggle images carry an older scikit-learn than the Mac's 1.9.1). `reports/environment.json` says so.
