# Notes: Census-Income (KDD)

Written decisions and guards. Result sentences are added after the Kaggle run (TODO-after-run) and each is checked against its figure.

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
TODO-after-run.

## What did not work
TODO-after-run.
