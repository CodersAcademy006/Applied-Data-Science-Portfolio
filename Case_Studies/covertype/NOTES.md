# Notes: Covertype

Plain notes from the full Kaggle run. Numbers come from `reports/results.json` and the figure captions.

## Findings
* My ten guesses before testing: 7 of 10 turned out right. My seven guesses about models: 5 of 7.
* Elevation alone names the tree type 64.77% of the time. The biggest single type would be right 48.76% of the time.
* Neighbouring cells copy each other: the nearest look-alike has the same type 74.83% of the time, and 63.87% when it must come from another block. That is why a random split gives 82.6% and a block split 73.99% for the same forest.
* On the unseen blocks the tuned LightGBM scored 77.67% accuracy and 67.78% macro F1. A random forest scored 82.5% accuracy on the exam but 64.4% macro F1, so the forest wins on the big types and the boosting model does better on the small ones. The accuracy range (74.5 to 82.4) is wide because only a few dozen blocks sit in the exam.
* Making extra columns from the 54 published ones did not help (-1.072 points), so the final model uses the published 54 only.
* Merging the most confused pair of types would lift accuracy to 91.94%, which shows how much of the error sits in one pair: Spruce/Fir / Lodgepole Pine (50% of mistakes).
* Elevation is the top column by both permutation and SHAP (the two rankings agree at a rank correlation of 0.687).

## Failures and guards
* A smoke run of scikit-learn HistGradientBoosting took 445 s on the Mac because its threads fight with the other libraries. `smoke.sh` sets `OMP_NUM_THREADS=1`, and the runner sets thread counts too.
* The sample file is read with a fresh index, otherwise exam-mask indexing fails (found and fixed in notebook 01).
* Learning-curve row counts differ per fold, so the curve is grouped by share of rows.

## Decisions
* Blocks come from k-means on elevation and the three distances (no coordinates exist). Exam = 20% of blocks, redrawn with fixed seeds until every type has 20+ cells in both parts.
* Tuning uses a fixed 50,000-cell development sample and 3 block folds. The final model trains on 200,000 development cells.

* Kaggle run: tuning used 25,000 rows (halved to hit the speed target), so the tuned LightGBM did not beat an untuned random forest on exam accuracy. Notebook 02 took 620 s and notebook 03 took 253 s, so the 60 second target is still missed; a later pass should cut fold counts and forest sizes.
* Code fixed, awaiting Kaggle rerun. Figure 39 (exam scoreboard) now shares the model names between its two panels and leaves room for the value labels. The same pass fixed the legend over the right panel in figure 2, the legend on the last bar in figure 6, crowded compass labels in figure 11, rotated soil numbers in figure 16, a clipped axis label in figure 19, labels and legends sitting on bars or whiskers in figures 23, 26, 29, 36, 41, 42 and 59, model names running into the left panel in figures 25, 31, 41 and 43, and the stacked names in the top corner of figure 58.
