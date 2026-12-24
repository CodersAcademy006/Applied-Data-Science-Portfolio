# Notes: Census-Income (KDD)

Written decisions and guards. Each result sentence was checked against its figure after the Kaggle run.

## Decisions
* Official train file = development data. Official test file = exam, opened once in part 3.
* `?` becomes a missing value. `Not in universe` stays a category because it means the question did not apply (children, people outside the job market).
* Instance weights stay out of the model inputs (the file's documentation says so). They are used to score (weighted AUC, AP, selection and error rates) and as an experiment (fit with weights).
* Twins (identical answers in every column but the weight) share a group id. Cross-validation is grouped by it.
* Encodings compared inside each fold: native (LightGBM categories), ordinal, one-hot, target (cross-fitted), frequency. A leaky target encoding is shown next to the proper one.
* Sex, race and Hispanic origin are tested in and out of the model. The part 2 rule: drop them when the AUC cost is below 0.003. Both variants are scored on the exam.
* Threshold = best F1 on out-of-fold scores in part 2, frozen before the exam.

## Guards (each came from something that went wrong while building)
* `rate_by` clamps the 95% range to contain the rate. Without it, a rate of zero gave a tiny negative error bar and matplotlib raised an error.
* The native encoder keeps only the columns the model may see. Without it, dropping columns still passed the raw text columns to LightGBM and crashed.
* Disk cache keys include a hash of `models.py` and of the size settings, so changed code cannot reuse old results.
* `TargetEncoder(random_state=...)` is avoided because newer scikit-learn deprecates it.
* `rep.result(...)` is the only call that writes `results.json`; assigning into the dict directly lost the final settings once.

## Findings
* Final model: boosted trees, native encoding, sex, race and Hispanic origin dropped. Exam AUC 0.9530 (95% range 0.9509 to 0.9553), average precision 0.673, Brier score 0.0326.
* The champion beats logistic regression by +0.0045 AUC (range +0.0035 to +0.0054). Logistic regression already reaches 0.9485, so most of the skill comes from simple signals.
* The best simple rule is "worked all 52 weeks" at 0.7605. The hand-made points rule (0.7340) is worse than that single rule.
* The encodings differ by 0.0010 AUC in total, smaller than the fold noise (about 0.0023). Target encoding computed on all rows before the folds are split inflates AUC by 0.0053.
* Fitting with instance weights (-0.0004 weighted AUC) and training on one row per twin group (-0.0001) change almost nothing.
* Dropping sex, race and Hispanic origin costs 0.0029 AUC on the development folds and 0.0023 on the exam. Other columns still rebuild sex with AUC 0.819 (household detail, occupation code, marital status).
* Exam, men vs women: true-positive gap 17.2 points and flagged-rate gap 7.6 points for the final model. The model that sees sex has gaps of 29.9 and 10.1 points. Dropping the columns narrows the gaps and keeps a big part of them.
* 26.9% of the exam rows have a twin in training. AUC is 0.9804 on them and 0.9377 on the rest, so the headline number is flattered by lookalikes.
* The like-for-like sex gap grows as the comparison gets narrower (7.7 points for everyone, 27.5 points for ages 25-64 with 52 weeks worked and a bachelors degree or higher).
* The man-woman odds ratio is 4.66 with no controls and 3.82 after controls.

## What did not work
* Five hand-made yes/no questions (the points rule) scored below one rule.
* No encoding beat the others by more than the noise, so that experiment gave no winner.
* Up-weighting high earners by 8 left AUC about the same (0.9495 to 0.9482) and made the probabilities much worse (Brier 0.0338 to 0.0569).
* Dropping the migration column family costs nothing (-0.0003).
* Guess G1 (largest weight above 20 times the median) was wrong: it is 11.5 times, though the effective sample size (75% of rows) matches the second half of the guess. Guess G5 (the man-woman ratio shrinks when comparing like for like but stays above 1) held: 3.86 down to 2.41.

## Figure problems that need a rerun to fix
* Also found while fixing `55_exam_ladder` and notebook 02 `35_ladder_auc`: the points rule bar was too low (about 0.73 where the true value is about 0.90 on the smoke sample) because the scoring helper squashed the 0 to 5 points into one value before ranking. The helper now ranks on the raw scores. Every points rule number, its caption and the ladder verdict change after the rerun. Code fixed, awaiting Kaggle rerun.
* `55_exam_ladder`: the black 95% range line for one row sits at about 0.895, away from its bar end, because the categorical y axis and the line indexes are mixed up in notebook 03. Code fixed, awaiting Kaggle rerun.
* `35_ladder_auc`: the legend overlaps the last two bars. Code fixed, awaiting Kaggle rerun.
* `65_exam_tpr_fpr_by_group`: bottom-row titles collide with the top-row x labels, and the sex panels have a big empty gap between the two groups. Code fixed, awaiting Kaggle rerun.
* `79_partial_dependence`: the grey lines on the age panel run up to 100%, so the average curve looks flat; panel titles all read "partial dependence". Code fixed, awaiting Kaggle rerun.
* `62_calibration_three_views`: symlog axes make the low end hard to read. Code fixed, awaiting Kaggle rerun.
