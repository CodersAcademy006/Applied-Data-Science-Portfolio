# Notes: Covertype

Plain notes from the full Kaggle run. Numbers come from `reports/results.json` and the figure captions.

## Findings
* My ten guesses before testing: 7 of 10 turned out right. My seven guesses about models: 5 of 7.
* Elevation alone names the tree type 64.77% of the time on unseen blocks. Always answering the biggest type is right 49.1% of the time on the same blocks (48.76% over the whole file).
* Neighbouring cells copy each other: the nearest look-alike has the same type 74.83% of the time, and 63.87% when it must come from another block. That is why a random split gives 82.6% and a block split 73.99% for the same forest.
* On the unseen blocks the tuned LightGBM scored 77.67% accuracy and 67.78% macro F1. A random forest scored 82.5% accuracy on the exam but 64.4% macro F1, so the forest wins on the big types and the boosting model does better on the small ones. The accuracy range (74.5 to 82.4) is wide because only 20 blocks sit in the exam.
* Adding all nine made columns to the published 54 changed accuracy by -0.82 points, so the final model uses the published 54 only. One family alone helped: road and fire sums and gaps gained +1.36 points in 3 of 3 folds, while the water columns cost 1.78 points. The notebook only tests the all-in set for the final model, so the road/fire family on its own is an untested lead.
* Merging the most confused pair of types would lift accuracy to 91.94%, which shows how much of the error sits in one pair: Spruce/Fir / Lodgepole Pine (50% of mistakes).
* Elevation is the top column by both permutation and SHAP (the two rankings agree at a rank correlation of 0.687).

## Failures and guards
* A smoke run of scikit-learn HistGradientBoosting took 445 s on the Mac because its threads fight with the other libraries. `smoke.sh` sets `OMP_NUM_THREADS=1`, and the runner sets thread counts too.
* The sample file is read with a fresh index, otherwise exam-mask indexing fails (found and fixed in notebook 01).
* Learning-curve row counts differ per fold, so the curve is grouped by share of rows.

## Decisions
* Blocks come from k-means on elevation and the three distances (no coordinates exist). Exam = 20% of blocks, redrawn with fixed seeds until every type has 20+ cells in both parts.
* Tuning uses a fixed 25,000-cell development sample and 3 block folds. The final model trains on 200,000 development cells.

* Kaggle run: tuning used 25,000 rows, so the tuned LightGBM did not beat an untuned random forest on exam accuracy (77.67% against 82.5%). Tuning moved block-fold macro F1 by only +0.09 points on a spread of 0.77 across settings.
* Notebook run times on Kaggle CPU (full run): 00 12.7 s, 01 23.5 s, 02 661 s, 03 279 s (whole run 1,287 s, smoke pass included). Notebooks 00 and 01 are inside the 60 second target. Speed-up candidates: 02 (model zoo, feature families, group ablation, merge ladder with refits, 8 tuning settings, learning curve; cut fold counts and forest sizes) and 03 (200,000-cell kNN and random forest fits, SHAP, 200 block redraws; lower COVER_FIT_ROWS).
* Figures checked after the rerun (all 17 earlier problem figures opened and read against their captions): the layout fixes for figures 2, 6, 11, 16, 19, 23, 25, 26, 29, 31, 36, 39, 41, 42, 43 and 59 worked; their notes are deleted.
* Code fixed, awaiting Kaggle rerun. Figure 58 (two methods agree): the five column names were placed relative to each point, so Wilderness_Area1 and H_Roadways printed on top of each other; they now sit in one stacked list at fixed positions. Figures 31 and 43: the left panel title said "share of each true type given each answer" although each row is a true type and shows where its cells went; the title now says so. Only notebooks 02 and 03 change.
