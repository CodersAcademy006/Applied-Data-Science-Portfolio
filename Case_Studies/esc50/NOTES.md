# ESC-50 project: working notes

Plain notes in the order of the notebooks. Numbers come from `reports/results.json` of the local Mac run (one thread, CNN skipped because torch is not installed).

## What the raw folder looked like (notebook 00)
- 2000 clips, 50 classes, all 44,100 Hz and exactly 5.0 seconds, 8 clips per class per fold.
- Short sounds are padded with exact zeros to 5 seconds. 19.2% of clips are more than a quarter silent; glass breaking, sneezing and coughing have the most padding (58% to 44% silence).
- Source recordings: the table says clips from one recording stay in one fold. The published metadata has sources that appear in two folds (I saw this in the table before writing code: `max folds per source = 2`). Result: 1,524 source recordings; 4 of them span two folds (9 clips, 0.45% of the data). Only 3 exam clips share a recording with training folds, and they score 66.7% against 62.0% overall, so the effect on the exam is tiny.

## Hypotheses (notebook 01), written before the checks
H1 padding is common; H2 same-source clips are closer than random same-class clips; H3 no source is in two folds (I expect this to be rejected, see above); H4 peak level says little about the class; H5 clipping is rare; H6 exterior sounds are lower in pitch than animals; H7 steady classes are active longer than burst classes; H8 no near duplicates; H9 no DC offset; H10 silence-aware numbers differ little for most clips.
Verdicts: H1, H2, H6, H7, H8, H10 confirmed. H3 rejected (as expected), H4 rejected (class explains 31% of peak level and 46% of loudness), H5 rejected (9.75% of clips clip, guessed under 1%), H9 rejected (19 clips have a DC offset above 1%).

## Models (notebook 02)
- Development uses folds 1-4 with leave one fold out (4 test folds, one per development fold, since the official folds define the validation).
- Hypotheses A to G are listed at the top of the notebook. A (silence-aware features, +2.5 points), B (random split leak, 12.2 points), C, E (shift and gain +1.0) and F (noise copies help at 20, 10 and 0 dB) held. D rejected: removing the mfcc_delta group costs 4.5 points. G (CNN) not run.
- Decisions made in code: active-frame features are used only if they are at least as good as plain averages; augmentation is used only if the best variant gains at least 1 point and is better in at least 3 of 4 folds; the final model is the best tuned model by development accuracy.
- Boosted trees are left out on purpose (50 classes make them about 50 times slower for no expected gain on a table this small).

## Final exam (notebook 03)
- Fold 5 is scored once. The CNN uses its last epoch, never its best.
- Probabilities come from logistic regression (the SVM gives scores only); no recalibration, because the exam is closed.
- Exam 62.0% (range 56.9% to 67.4%), top-3 83.8%, top-5 89.5%. Most confused pair: door wood creaks and fireworks. The sound-alike map predicts mistakes weakly (rank correlation -0.29). At 0 dB white noise the final model falls to 2.2%. Permutation and SHAP disagree on group order (rank correlation -0.37).
- Surprise: the easy ESC-10 subset is not easier for this model (58.8% against 62.8% on the other classes).

## Failures and guards
- Real-data smoke only. Row counts are asserted loosely (at least half of the expected size) and printed.
- Plotting code is plain matplotlib. Partial dependence is computed by hand. Error bars are clipped at zero.
- Groups with one class or too few clips are skipped (calibration bins need at least 5 clips).
- Local run: no failures. The CNN part was skipped by its own guard because torch is missing; the report says "not run" in results.json.
- Caption wording such as "from 8 to 8 clips" appears when a range has one value; left as computed.
