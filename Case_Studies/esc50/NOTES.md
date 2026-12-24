# ESC-50 project: working notes

Plain notes in the order of the notebooks. Numbers are filled in from `reports/results.json` after the Kaggle run (marked TODO-after-run). Nothing below is a result yet.

## What the raw folder looked like (notebook 00)
- TODO-after-run: clip count, sample rate and length (expected one value each), file name versus table agreement, clips per class and fold.
- Short sounds are padded with exact zeros to 5 seconds. TODO-after-run: share of clips over a quarter silent, classes with the most padding.
- Source recordings: the table says clips from one recording stay in one fold. The published metadata has sources that appear in two folds (I saw this in the table before writing code: `max folds per source = 2`). TODO-after-run: how many sources and clips, and which classes.

## Hypotheses (notebook 01), written before the checks
H1 padding is common; H2 same-source clips are closer than random same-class clips; H3 no source is in two folds (I expect this to be rejected, see above); H4 peak level says little about the class; H5 clipping is rare; H6 exterior sounds are lower in pitch than animals; H7 steady classes are active longer than burst classes; H8 no near duplicates; H9 no DC offset; H10 silence-aware numbers differ little for most clips.
TODO-after-run: verdict for each, from `results.json` keys `H1 confirmed` and so on.

## Models (notebook 02)
- Development uses folds 1-4 with leave one fold out (4 test folds, one per development fold, since the official folds define the validation).
- Hypotheses A to G are listed at the top of the notebook. TODO-after-run: which held.
- Decisions made in code: active-frame features are used only if they are at least as good as plain averages; augmentation is used only if the best variant gains at least 1 point and is better in at least 3 of 4 folds; the final model is the best tuned model by development accuracy.
- Boosted trees are left out on purpose (50 classes make them about 50 times slower for no expected gain on a table this small).

## Final exam (notebook 03)
- Fold 5 is scored once. The CNN uses its last epoch, never its best.
- Probabilities come from logistic regression (the SVM gives scores only); no recalibration, because the exam is closed.
- TODO-after-run: exam accuracy and range, top-3 and top-5, most confused pairs, whether the sound-alike map predicts the mistakes, noise curve, group importance by two methods.

## Failures and guards
- Real-data smoke only. Row counts are asserted loosely (at least half of the expected size) and printed.
- Plotting code is plain matplotlib. Partial dependence is computed by hand. Error bars are clipped at zero.
- Groups with one class or too few clips are skipped (calibration bins need at least 5 clips).
- TODO-after-run: add every new failure from the Kaggle run here with its guard.
