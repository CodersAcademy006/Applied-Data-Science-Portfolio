# Notes: Covertype

Fill in after the Kaggle run, from `reports/results.json` and the figure captions. Nothing below is a result yet.

## Findings
TODO-after-run: one line per verdict in the two scorecards (figures "hypothesis_scorecard" and "model_guess_scorecard"), with the numbers from the captions.

## Failures and guards
* A smoke run of scikit-learn HistGradientBoosting took 445 s on the Mac because its threads fight with the other libraries. `smoke.sh` sets `OMP_NUM_THREADS=1`, and the runner sets thread counts too.
* The sample file is read with a fresh index, otherwise exam-mask indexing fails (found and fixed in notebook 01).
* Learning-curve row counts differ per fold, so the curve is grouped by share of rows.

## Decisions
* Blocks come from k-means on elevation and the three distances (no coordinates exist). Exam = 20% of blocks, redrawn with fixed seeds until every type has 20+ cells in both parts.
* Tuning uses a fixed 50,000-cell development sample and 3 block folds. The final model trains on 200,000 development cells.
