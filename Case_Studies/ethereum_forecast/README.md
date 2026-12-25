# Ethereum: can a forecast beat "tomorrow equals today"?

**Data source:** [CoinMarketCap daily export, shipped in this repository (original download page not recorded)](https://coinmarketcap.com/currencies/ethereum/historical-data/)

Daily Ethereum prices from 8 April 2018 to 29 August 2024 (2,336 days). The study asks one question: once a forecast of tomorrow's price or return is tested honestly in time order, does it beat the lazy rule "tomorrow's price equals today's close"? Tracked in issue #53.

Data: a CoinMarketCap daily export that already ships in this repository (`Featured Projects/Ethereum_LSTM_Forecasting/data/`, 0.47 MB, 12 columns, one row per day, no missing or duplicate days). I found no licence statement for the export, so this study republishes no rows, only summary numbers and charts. The file name says "4_7_2018-6_6_2018" but the rows cover six and a half years; the original project text described about two months of data.

## What is different here
Most public Ethereum notebooks (including this repository's original one) scale all prices together, cut windows of the last few days, train an LSTM to predict the next scaled close, split train and test (often at random), and show a plot plus an R-squared near 1. Few of them print what "tomorrow equals today" scores on the same rows, so a high number reads as skill.

This study is built as a leak audit. I rebuild that usual notebook (ridge, boosting and a tiny LSTM on price levels), then switch each shortcut off one at a time and measure how much it flattered the score: random split, scaler fitted on all rows, price level as the target. After that I measure how much real skill is left over naive at 1, 7 and 30 days, and whether any edge survives stated trading costs (fees from 0 to 1% per trade, with a break-even table). The rules, ridge, boosting and LSTM on returns, the sealed 365-day exam and the other checks are the supporting cast.

## Other things in this study
* Every score comes from a time-ordered test. Four rolling folds of 180 days each, then a sealed final exam of the last 365 days that is opened once.
* The target is tomorrow's log return (about the percent change). A price forecast is today's close times exp(forecast), so naive is exactly "forecast return 0". Scores are given on the percent scale and in dollars.
* Rules first: naive, same weekday last week, drift, moving averages, "repeat" and "reverse" today's move. Then a one-lag linear model (AR(1)), ridge regression, small gradient boosting trees and a tiny LSTM.
* The LSTM is written in numpy (8 or fewer memory units), because PyTorch is not installed in the project environment and the disk has about 2 GB free. Its gradients are checked against numerical gradients in `tests/`. A fit takes well under a second.
* Extra checks: the leak audit, shuffled-target null test, group-ablation, training-window length, calibration slope, direction accuracy, horizon curve (1, 3, 7, 14, 30 days), a fee sweep with break-even table, block-bootstrap ranges, Diebold-Mariano tests, volatility-regime errors, prediction intervals with coverage, a toy fee-aware trading test, coefficients, permutation importance and partial dependence.

## Notebooks (jupytext percent files in `notebooks/`)
| file | what it does |
|---|---|
| 00_what_we_have | raw rows, calendar completeness, sanity checks, overnight gaps, volume and market cap, the file-name mismatch |
| 01_returns_and_hypotheses | return shape and tails, autocorrelation, weekday and month effects, volume and range, variance ratio, ten written-down guesses with computed verdicts |
| 02_backtests_and_models | test design, rules, ridge, boosting, LSTM, tuning grids, ablation, window length, shuffled null, calibration, direction, horizon curve, the leak audit (four figures), finalists |
| 03_sealed_exam | the exam, block bootstrap, regimes, weekdays, worst days, intervals, direction, fee-aware trading, fee sweep at 1, 7 and 30 days, interpretation, the answer table |

## Results
Short answer: no. The usual set-up prints an R-squared of 0.995 and still misses by 1.05 to 1.18 times what "tomorrow equals today" misses by; the honest walk-forward version lands at 1.00 to 1.01 times naive, so the skill left over is about zero. On the sealed exam no model's average miss is clearly below naive's. The best average miss (the lag-1 linear model, picked as best on development days before the exam) is 0.44% smaller than naive's, and a range from resampling the exam days comfortably includes zero.

| quantity | value |
|---|---|
| naive average miss, sealed exam (365 days) | 2.13% of price a day (60 dollars), 95% range 1.85 to 2.47 |
| best development model, lag-1 linear (AR(1)) | 2.12%, skill +0.44% vs naive, gain range -0.006 to +0.028 points of price, Diebold-Mariano p 0.32 |
| ridge, boosting, LSTM on the exam | skill +0.22%, -0.07%, -0.08% (Diebold-Mariano p 0.08, 0.89, 0.86) |
| same weekday last week | 6.24% a day, about three times worse than naive |
| development folds (720 days) | AR(1) +0.15%, ridge -0.13%, boosting -0.49%, LSTM -0.80%, best rule (drift) -0.20% |
| shuffled-target test | models trained on scrambled targets score as well as the real ones (share of shuffles at least as good: 0.48 ridge, 0.28 boosting) |
| direction, exam | always "up" 53.4%; best model (ridge) 55.1%, binomial p 0.06 against a coin |
| 90% interval coverage, exam | 95.1% (constant width), 89.6% (scaled by recent volatility) |
| toy trading test with 0.1% fees, exam | 1 dollar becomes 1.48 buy and hold, 1.51 ridge signal, 1.55 boosting signal, 0.88 LSTM signal |
| leak audit, usual set-up (random split, scaler on all rows, price level) | R-squared 0.995 to 0.996, dollar miss 1.05 (ridge), 1.18 (boosting), 1.15 (LSTM) times naive; naive itself scores R-squared 0.996 on the same rows |
| leak audit, time order | R-squared 0.92 to 0.96, dollar miss 1.09, 1.57, 1.48 times naive. The random split flattered ridge by 0.04, boosting by 0.39 and the LSTM by 0.34 ratio points |
| leak audit, scaler on all rows | changes nothing here (0.000), since the last quarter of development days stays inside the earlier price range |
| leak audit, walk-forward on returns | 1.00, 1.00, 1.01 times naive |
| 79% of random-split test targets | appear as the newest input of a training window |
| skill over naive by horizon (development folds, ridge / boosting) | 1 day -0.20% / -0.49%; 7 days -0.80% / -7.15%; 30 days -3.28% / -20.27% |
| trading costs, signal vs buy and hold (fee 0.1%) | 1 day AR(1) 1.57 on development folds and 0.90 on the exam; 1 day ridge 1.28 and 1.02; 7 day AR(1) 1.02 and 0.98. The 7-day ridge and all 30-day signals never leave the market, so they equal buy and hold. Break-even fee of the 1-day ridge on the exam: 0.10% |
| ten written-down guesses | 6 confirmed (H4, H5, H6, H7, H9, H10), 4 rejected (H1, H2, H3, H8) |

What does carry information is the size of moves: after the wildest fifth of days the next day moves 3.9% on average, after the calmest fifth 2.7%. That helps with interval width (the volatility-scaled interval holds its 90% on the exam) but gives no edge on direction or on the level of tomorrow's price.

Full details, figures and the list of things that went wrong are in `NOTES.md` and `reports/report.html` (65 figures, each with a takeaway computed from the numbers).

## How to run
```
python get_data.py            # copies the repo's CSV into data/ and writes file facts
cd notebooks && jupytext --to ipynb *.py && jupyter nbconvert --to notebook --execute --inplace *.ipynb
python build_report.py        # html and pdf from the saved figures
pytest tests                  # 7 quick checks (ETH_SAMPLE=1 shrinks the heavy loops)
```
Each notebook runs in under 40 seconds on a laptop CPU; no GPU or Kaggle is needed.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
