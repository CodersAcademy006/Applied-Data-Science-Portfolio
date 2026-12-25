# Notes: Ethereum forecast study (issue #53)

## Findings
* **The data is bigger than the old description said.** The file is named "April to June 2018" and the old README described about two months. It holds 2,336 consecutive days (2018-04-08 to 2024-08-29). No missing days, no duplicates, no rows that break the high-low-open-close rules.
* **Returns are close to a random walk with a faint reversal.** On the development days (1,970 returns) the lag-1 autocorrelation is -0.063 (Ljung-Box p 0.0003, so H1 "no memory" is rejected) but the explained share of variance is far under 1%. The 5-day variance ratio is 1.00.
* **Move sizes cluster, directions do not.** Lag-1 autocorrelation of absolute returns is 0.13 (below the 0.2 line I wrote for H2, so H2 is rejected as stated), but the next day moves 3.9% after the wildest fifth of days against 2.7% after the calmest fifth. Excess kurtosis is 12.2: a few giant days (the worst is -55% on 2020-03-12) dominate any squared-error number.
* **No weekday pattern in the average return** (Kruskal-Wallis p 0.49), but a clear weekday pattern in move size (p below 0.001, weekends calmer).
* **On the development folds** the best average miss belongs to AR(1) at +0.15% against naive. Ridge (-0.13%), boosting (-0.49%) and the LSTM (-0.80%, five-seed average forecast) are below naive. The shuffled-target test says ridge and boosting do about as well on scrambled targets, so their numbers are what noise gives.
* **On the sealed exam** (365 days, opened once, settings fixed before) AR(1) +0.44%, ridge +0.22%, boosting -0.07%, LSTM -0.08%. None has a 95% block-bootstrap range fully above zero. The rank order of development skill and exam skill agrees (Spearman 1.0) but there are only five candidates and all sit within half a percent of naive.
* **Direction:** the exam had 53.4% up days, so "always up" scores 53.4%. The best model gets 55.1% (binomial p 0.06 against a coin), inside the noise width of 5.1 points. On development days the "reverse today's move" rule scored 54.3% (the best), on the exam it scored 52.3%, below the 53.4% of always saying up: the small dev edge shrank to noise.
* **Trading toy test:** with 0.1% fees, boosting and ridge signals ended near buy and hold (1.55 and 1.51 against 1.48); the LSTM signal lost money (0.88). One path over one year, so the ordering says little.
* **Intervals:** a constant 90% half-width of 6.5% covers 95.1% of exam days (too wide on calm days, 100% on wild days); a half-width scaled by the 20-day volatility covers 89.6%.
* **Horizon:** the models fall further behind naive as the horizon grows. Ridge: -0.20% at 1 day, -0.80% at 7, -3.28% at 30. Boosting: -0.49%, -7.15%, -20.27%. The average of the last 30 returns as a drift rule is worse still at every horizon.
* **Leak audit (the central idea):** the usual notebook (random split, scaler on all rows, price level) prints an R-squared of 0.995 to 0.996. Naive scores 0.996 on the same rows, so the number mostly says that prices are smooth. In dollars the usual set-up misses by 1.05 (ridge), 1.18 (boosting) and 1.15 (LSTM) times what naive misses. Switching to a time split raises those to 1.09, 1.57 and 1.48, so the random split flattered ridge by 0.04, boosting by 0.39 and the LSTM by 0.34 ratio points. 79% of random-split test targets show up as the newest input of a training window, and 63% have a training window on both sides. Fitting the scaler on all rows changed nothing here (0.000) because the later test quarter stays inside the earlier price range; a test period at a new high would change that, and I did not use the exam to try. Predicting returns instead of price levels brings the ratio to 1.00, 1.00 and 1.01.
* **Trading costs:** 1-day signals look good on the development folds (AR(1) 1.57 times buy and hold at a 0.1% fee, ridge 1.28) but the exam gives 0.90 and 1.02, and the break-even fee of the 1-day ridge on the exam is 0.10%. The 7-day AR(1) signal is 1.02 on development and 0.98 on the exam. The 7-day ridge and all 30-day signals forecast up on every day, so they never trade and equal buy and hold. Samples are small (6 to 321 changes of position), so none of these ratios is proven.

## What went wrong along the way (and what I did about it)
* The seasonal naive rule ("same weekday last week") is about three times worse than naive (6.24% against 2.13% on the exam). It stretched the axis of two scoreboard figures so the other models looked identical; I removed it from those two plots and kept its numbers in the captions.
* My first quick price-level demo used the ridge and boosting settings tuned for returns (a huge penalty and 50 shrunken trees). Those predicted close to the average price and showed ratios of 13 and 6 times naive. That mismatch of settings explains those ratios; they say nothing about the data. The leak audit uses settings suited to price levels (a tiny penalty; 300 trees with a higher learning rate).
* I first wrote the audit heading as "how the old style flatters a model" and expected the scaler to matter. The numbers show the random split flatters boosting and the LSTM a lot, ridge a little, and the scaler not at all on these rows. I kept what the numbers say.
* The first version of the cost table counted never-trading signals (always forecast up) as "never beats buy and hold". They equal buy and hold, so the table now says so.
* `rep.result` could not save numpy integers (a JSON error on the first full run). Fixed by casting the chosen grid settings to plain ints.
* Edge-of-grid picks: boosting chose the smallest forest (50 trees, 5 leaves) and ridge chose a large penalty. Both say that less model capacity was better, which agrees with the shuffled-target test.
* Exam notebook ran once to completion before I read its output. After reading it I changed only caption wording, one plot (dropping seasonal naive from the forest figures) and text; model settings and numbers were not touched, and a clean rerun reproduced every number in `results.json` exactly. Later the owner asked for the leak audit and the cost sweep; those were added after I had seen the exam. The audit uses development days only, and the 7 and 30 day fits and the fee sweep reuse the settings fixed before the exam, with nothing retuned.

## Honest limits
* Tuning used the same four folds that the development scoreboard reports, so development numbers are a little optimistic for tuned models (the exam is the check).
* The exam is one year in one market regime. The volatility cut points come from the development part, where markets were wilder, so 71% of exam days count as calm.
* The LSTM is tiny (4 to 16 units, 3 inputs) and trained for at most 40 epochs with early stopping. A bigger network, more inputs or a longer history were not tried; this study says nothing about those.
* The CSV has no licence statement. Only summary numbers and figures are published.
* Library versions of the last run are in `reports/environment.json`.

## Not done
* No Kaggle or GPU run, no PyTorch or TensorFlow (not installed; installing would have used most of the free disk).
* Each model was fitted once per fold and once for the exam. A monthly refit was not tested.
* A test period that sets new highs, where a scaler fitted on all rows would matter, was not examined.
* Prices of other coins, on-chain data, news and funding rates were not tried.
