# Notes: household power study (issue #9)

Findings are filled in after the full Kaggle run. Everything here comes from `reports/results.json` and the figure captions.

## Decisions made before the run (all from the code)
* Measured hour = at least 45 of 60 minutes with a reading. Measured day = at least 90% of 1,440 minutes. Below that the value is unknown (NaN).
* Target = energy per day in kWh (average power on measured minutes times 24).
* Backtest = three 90-day blocks, 7-day gap, expanding training. Exam = last 180 days, 7-day gap before it.
* Rules use the last value known at forecast time. Boosting sees NaN as NaN; ridge and forest get a median fill fitted on the training part of each fold.
* Final settings (depth, learning rate, loss, feature groups, window) are written to results.json by notebook 02 and read by notebook 03.

## Findings
Full Kaggle run took about 2.5 minutes for all four notebooks, no errors, 60 figures.
* Development backtest: best simple rule is the 7-day average (4.75 kWh a day), gradient boosting 4.34 (4.24 after tuning), Holt-Winters 4.41. Tuning moved the score by only 0.53 across the whole grid.
* Missing days: zero-filling, carrying forward and keeping the hole all give about the same score (4.25, 4.25 and 4.24).
* Exam (last 170 measured days): model 3.91 kWh against 4.12 for the rule. The model wins in 83% of resamples and the range of the gap includes zero.
* Intervals: on the exam, conformal 94%, normal 94%, quantile boosting 91% at the 90% promise.
* Checked 4 of 60 PNGs against captions (8, 36, 45, 48). Fixed 48: the lowest month bar (0.44 kWh, month 5) holds only 2 exam days, so the caption now gives day counts.

## Failures and guards
* HistGradientBoosting hung on the Mac with more than one OpenMP thread. Smoke runs set OMP_NUM_THREADS=1.
* For horizon 7 the weekly lag and the recent lag are the same column, which gave a duplicate-column error. `groups()` now removes the duplicate.
* The Mac smoke needs the notebooks in order (00, 01, 02, 03) because 03 reads results.json and the odd-day list written by 01 and 02.

## Local rerun on the Mac (24 Dec)
Reran all four notebooks locally after merging the label-wrapping fix: no failed cells, 60 figures, no figure with cut-off labels (figures 2 and 50 are fixed). The Mac has a newer scikit-learn, so several numbers moved a little (exam average miss 3.91 against 4.00 kWh, model wins 83% of resamples against 69%, the interval method closest to its promise on development is now quantile boosting). README and the exam lines above quote the Mac run; the verdict (a small edge whose range includes zero) is the same.
