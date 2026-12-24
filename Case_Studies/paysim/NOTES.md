# Notes: PaySim

Plain notes from the full Kaggle run. Numbers come from `reports/results.json` and the figure captions. The data is simulated.

## Findings
* 7 of my 10 written-down guesses were confirmed; 3 were rejected (H3 sender books add up for normal rows: only 9.5% do; H8 fraud goes to busy receivers: 63.3% of fraud receivers are brand new; H9 a receiver with earlier fraud is riskier: 0.30% against 0.2%, on 19,822 rows).
* The built-in flag marks 16 rows (all fraud) and so catches 0.195% of the 8,213 frauds.
* "Sender emptied" (amount equals the old sender balance) holds in 97.6% of fraud rows and 0.00% of normal rows. That one rule scores PR 0.968 on the exam.
* Headline boosted trees on before-the-transfer columns: exam PR 0.9995 (0.999 to 1.000). The lead over the best plain rule is +0.032 and the ranges do not overlap, but on development a 4-leaf tree matched boosted trees (1.000 against 0.999). The champion does not clearly beat a simple tree.
* With no balance column the exam PR is 0.674 (0.624 to 0.712).
* At the development threshold (0.285) the exam alerts on 3.62% of rows, 1,592 alerts, all fraud, 8 missed (recall 99.5%).
* The 0.5% review budget caps recall at about 14% when fraud is 3.64% of traffic, so every working model shows recall 0.138 there. Recall at that budget cannot separate the models.
* Exam fraud rate (3.64%) is about 15 times the development rate (0.243%). PR score depends on how common fraud is, so dev and exam PR are not a clean like-for-like pair.
* Permutation and SHAP agree at 0.83 and both put `amount_eq_old` first. 9 of 13 columns tie at zero cost when shuffled.

## Claims removed or softened after looking at the figures
* Calibration (figure 49): only 2 score groups have enough rows, so the old line "probabilities are usable as real-traffic risks" is gone. Scores are for ranking only. Nothing here says anything about risk in real traffic.
* Figure 43 named "bigger amount" (0.245) as the best simple baseline. The best is "sender emptied" (0.968).
* Figure 44 said the validation setup was honest because dev and exam PR match. The fraud rate moved 15 times, so that match is partly luck of prevalence.
* Figure 46 showed "recall 100%" next to 8 missed frauds. It is 99.5%.
* Figure 51 said false alerts look like cash-outs, but there are no false alerts in the sample.
* Figure 35 said recent data scores higher. The three windows differ by about 0.001, which shows nothing.
* Figure 22 said the past-fraud lift "helps a few cases". It can only matter for a small set of rows.
* Figures 8 and 17 report different spread numbers for traffic and fraud (0.85 and 0.07 against 1.63 and 0.45). Figure 8 groups by hour of day (24 points); figure 17 uses each of the 743 hours. The verdict is the same; the numbers should not be compared.

## Speed
Kaggle seconds from the rerun `status.json`: notebook 00 took 39.3 s, 01 took 28.4 s, 02 took 92.4 s, 03 took 22.7 s, data build 87.5 s. Only notebook 02 misses the 60 second target. Speed-up candidates for 02: fewer tuning cells, fewer models in the family comparison, and a smaller sample for the window and normal-share checks. Notebook 00 at 39 s is under target.

## Design decisions (made before the run)
- Scope: TRANSFER and CASH_OUT only. Notebook 01 tests this on all rows and counts frauds lost by dropping the other types (0).
- Sample: every fraud, 5% of normals, weights 1 and 20. All metrics use the weights. Past-only account features are computed on the full file, then sampled.
- Time split: hours 1-600 development (three forward folds 301-400, 401-500, 501-600), hours 601-743 sealed exam opened once in notebook 03.
- Same-hour rows never count as "past" (order inside an hour is unknown). Fraud labels feed the receiver history only after a 24 hour delay.
- Post-event columns (new balances and anything from them) are separated; the headline model uses only pre-event columns.
- Alert threshold is chosen from development out-of-fold scores and applied unchanged to the exam.

## Kaggle failures and guards
- Empty score bands crashed the calibration table (a band with no rows has zero weight). The grouping now returns missing values for an empty band and the table drops it (commit f6f0462); a smoke sample with no scored group is also tolerated (6ea9a15).
- The runner now smokes every notebook on a real-data sample and collects all failures before stopping (6830f0a).
- Smoke on the Mac uses a synthetic frame (the file is 470 MB). Guard: kaggle/runner.py smokes all notebooks first, then runs real.
- matplotlib `boxplot(labels=...)` is gone in new versions and `tick_labels` is missing in old ones: use `set_xticklabels`.
- sklearn partial dependence refuses integer columns: cast to float first.
- Caption text that states a conclusion is built with `pick(condition, yes, no)` from computed numbers, never typed.

## Checked after the rerun
- Figure 61 (scoreboard): model names fit now. Fixed.
- Figure 51 (false alerts): no placeholder bar; the left panel shows only normal rows and the caption says there are no false alerts. Fixed.
- Figure 49 (calibration): still only 2 score groups with enough rows, now computed in the caption (typical gap a factor of 1.6) and the caption says scores are for ranking only. Verdict unchanged.
- Captions for figures 22, 35, 38, 43 to 47, 49, 50, 53 and 61 are now computed by the code. Figures 35, 50 and 58 captions now compute the window gap (within fold noise), the share of missed frauds with zero amount (100%) and the tied-column count (9 of 13). The hand edits are gone.

## Figure problems still open (fixed in code, awaiting rerun)
- Figure 46 (confusion counts): the 2 by 2 grid was transposed. It showed 8 in "alerted, normal" and 0 in "not alerted, fraud", while the caption says 1,592 alerts all fraud and 8 missed frauds. The matrix is now built as alerted row [fraud, normal] and not-alerted row [fraud, normal].
- Figure 59 (partial dependence): the first panel's x axis shows -0.05 to 1.05 for a yes/no column; the code now puts ticks only at 0 and 1.
- Figure 58 (importance agreement): labels of the nine tied columns overprinted each other; the code now prints them once in a corner note.

## Figure problems still open (not fixed)
- Figures 32 and 35: bars all sit at 1.00 on a zero-to-one axis, which hides the differences. Captions say so; a zoomed axis is a possible later change.
- Figure 59 y values are model scores on a log-odds scale (negative numbers), described as "average model score" in the caption.
- Figure 51 left panel: the legend overlaps the top of the last bar.
