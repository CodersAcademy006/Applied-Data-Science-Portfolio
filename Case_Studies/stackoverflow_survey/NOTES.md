# Notes

Findings below come from `reports/results.json` after the full local run. Design decisions made while writing the code:

- **Data file.** The newest public results file in the official archive, which has `Currency`, `Compensation` and a dollar column `ConvertedCompYearly`. The older 2018 Kaggle copy has no currency column, so currency handling could not be audited. The file starts with a byte-order mark and is read with `utf-8-sig`.
- **Mode.** LIGHT. The file is about 120 MB and each notebook builds from one table. The 0/1 option columns take about 20 seconds to build, so `data.load_prepared` caches them in `data/`.
- **Splits.** `data.is_exam` is a pure function of `ResponseId`, so the salary table and the satisfaction table agree on who is in the exam.
- **Country encoding.** Always done inside each training fold (`models.WithCountry`), with out-of-fold encoding of the training rows, so a row's own pay never sits in its own feature.
- **Satisfaction leakage rule.** `JobSatComplacent`, `JobEase` and `JobDifficulty` are answered in the same block as `JobSat`. They are described in a figure and kept out of every model.
- **Relative pay.** `rel_pay` = actual log pay minus the salary model's expectation (out-of-fold on dev, a dev-fitted prediction on exam).
- **Choices made by the numbers.** Outlier training policy, whether to train with answer-weights, and whether the tuned LightGBM beats the default are decided in notebook 02 and stored in `reports/results.json`; notebook 03 reads them.

## Failure log and guards
The full local run finished with no failed notebook. Notebook 03 reads decisions that notebook 02 saves, so the notebooks must run in order, one at a time.

## Findings from the full run
* Outlier policy chosen by the numbers: Huber loss. Training with answer-weights was not chosen. The largest shift any weighting made to a country median was 5.3%.
* Best rung on the model ladder: 7 trees plus the plain country mean (dev CV typical miss 31.5%, R2 0.554). Shrinking small countries toward the overall mean gained little (0.0066 in log miss).
* Between-country spread of log pay is 1.02 against 0.76 within a country.
* Raw 80% ranges covered 71.6% on dev; the widened ones covered 79.3%, and 79.3% on the exam.
* Exam calibration slope is 1.10, (a slope above 1 means predictions are a bit too bunched together).
* Satisfaction: best model is a tree model (dev R2 0.058, exam R2 0.074). The biggest mover in the partial dependence is the AI-sentiment answer.

## Figure review
Opened 8 of 75 figures (a random sample). They read correctly, with three cosmetic items left as they are: the job-role names in figure 31 and the age-band names in figure 14 are cut at the edge, and the "if digits were random" bars in figure 20 are too small to see on that axis (they are about 0.1% against 50% to 90%). The other figures were not opened.
