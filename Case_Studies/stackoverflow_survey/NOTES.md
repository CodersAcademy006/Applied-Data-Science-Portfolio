# Notes

Findings, failures and guards are written here after the full run (TODO-after-run). Design decisions made while writing the code:

- **Data file.** The newest public results file in the official archive, which has `Currency`, `Compensation` and a dollar column `ConvertedCompYearly`. The older 2018 Kaggle copy has no currency column, so currency handling could not be audited. The file starts with a byte-order mark and is read with `utf-8-sig`.
- **Mode.** LIGHT. The file is about 120 MB and each notebook builds from one table. The 0/1 option columns take about 20 seconds to build, so `data.load_prepared` caches them in `data/`.
- **Splits.** `data.is_exam` is a pure function of `ResponseId`, so the salary table and the satisfaction table agree on who is in the exam.
- **Country encoding.** Always done inside each training fold (`models.WithCountry`), with out-of-fold encoding of the training rows, so a row's own pay never sits in its own feature.
- **Satisfaction leakage rule.** `JobSatComplacent`, `JobEase` and `JobDifficulty` are answered in the same block as `JobSat`. They are described in a figure and kept out of every model.
- **Relative pay.** `rel_pay` = actual log pay minus the salary model's expectation (out-of-fold on dev, a dev-fitted prediction on exam).
- **Choices made by the numbers.** Outlier training policy, whether to train with answer-weights, and whether the tuned LightGBM beats the default are decided in notebook 02 and stored in `reports/results.json`; notebook 03 reads them.

## Failure log and guards
(fill after the full run; carry new entries into `kaggle/KAGGLE_PITFALLS.md` if that file exists on main)
