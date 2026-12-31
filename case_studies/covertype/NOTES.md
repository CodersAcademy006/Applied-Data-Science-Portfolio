# Notes: Covertype

Plain notes from the full local Mac run. Numbers come from `reports/results.json` and the figure captions.

## Findings
* My ten guesses before testing: 7 of 10 turned out right. My seven guesses about models: 4 of 7.
* Elevation alone names the tree type 64.51% of the time on unseen blocks. Always answering the biggest type is right 49.1% of the time on the same blocks (48.76% over the whole file).
* Neighbouring cells copy each other: the nearest look-alike has the same type 74.83% of the time, and 63.87% when it must come from another block. That is why a random split gives 82.72% and a block split 74.24% for the same forest.
* On the unseen blocks the tuned LightGBM scored 85.13% accuracy and 71.75% macro F1. A random forest scored 82.5% accuracy and 64.2% macro F1 on the exam. The accuracy range (82.8 to 88.8) comes from only 20 exam blocks.
* Adding all nine made columns to the published 54 changed accuracy by -2.34 points, so the final model uses the published 54 only. One family alone helped: road and fire sums and gaps gained +0.99 points in 3 of 3 folds, while the water columns cost 2.24 points. The notebook only tests the all-in set for the final model, so the road/fire family on its own is an untested lead.
* Merging the most confused pair of types would lift accuracy to 92.15%, which shows how much of the error sits in one pair: Spruce/Fir / Lodgepole Pine (52% of exam mistakes).
* Elevation is the top column by both permutation and SHAP (the two rankings agree at a rank correlation of 0.883).

## Failures and guards
* A smoke run of scikit-learn HistGradientBoosting took 445 s on the Mac because its threads fight with the other libraries. `smoke.sh` sets `OMP_NUM_THREADS=1`, and the runner sets thread counts too.
* The sample file is read with a fresh index, otherwise exam-mask indexing fails (found and fixed in notebook 01).
* Learning-curve row counts differ per fold, so the curve is grouped by share of rows.

## Decisions
* Blocks come from k-means on elevation and the three distances (no coordinates exist). Exam = 20% of blocks, redrawn with fixed seeds until every type has 20+ cells in both parts.
* Tuning uses a fixed 25,000-cell development sample and 3 block folds. The final model trains on 200,000 development cells.

* Tuning used 25,000 rows. It moved block-fold macro F1 by +1.76 points over the default settings, on a spread of 13.64 across the 8 settings, so one bad setting is far worse than the rest.
* The earlier Kaggle run chose 127 leaves, learning rate 0.03, 100 trees and balanced class weights, and scored 77.67% on the exam (behind the random forest at 82.5%). This run chose 255 leaves, learning rate 0.1, 200 trees and no weights, and scored 85.13%. Library versions were not recorded on Kaggle, so the cause is not pinned down.
* Notebook run times on Kaggle CPU (full run): 00 12.7 s, 01 23.5 s, 02 661 s, 03 279 s (whole run 1,287 s, smoke pass included). Notebooks 00 and 01 are inside the 60 second target. Speed-up candidates: 02 (model zoo, feature families, group ablation, merge ladder with refits, 8 tuning settings, learning curve; cut fold counts and forest sizes) and 03 (200,000-cell kNN and random forest fits, SHAP, 200 block redraws; lower COVER_FIT_ROWS).
* Figures checked after the rerun (all 17 earlier problem figures opened and read against their captions): the layout fixes for figures 2, 6, 11, 16, 19, 23, 25, 26, 29, 31, 36, 39, 41, 42, 43 and 59 worked; their notes are deleted.
* Checked in the second Kaggle rerun: figure 58 names now sit in one stacked list with leader lines, and the left panels of figures 31 and 43 say "Where each true type was sent (rows add to 1)". Only one number in `results.json` moved (the gain of all made columns, -0.82 to -1.09 points).
