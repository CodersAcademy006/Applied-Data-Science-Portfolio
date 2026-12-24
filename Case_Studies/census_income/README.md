# Census-Income (KDD): who earns above 50k, and who does the model fail?

About 300,000 people from the 1994 and 1995 US Current Population Surveys (UCI dataset 117, CC BY 4.0). The task is to tell from 40 survey answers whether a person's yearly income is above 50,000 dollars. About one person in sixteen is.

**What makes this study different.** Each row carries an instance weight (how many people in the US the row stands for). The study keeps asking whether an answer changes when each person counts as many people, and treats the fairness questions (sex, race, age) as part of the main story instead of an add-on at the end.

| Part | File | What it does |
|---|---|---|
| 0 | `notebooks/00_the_file_and_its_codes.py` | Reads real rows, separates the three kinds of "nothing" (`?`, `Not in universe`, zero), finds caps and pile-ups |
| 1 | `notebooks/01_weights_twins_and_who_is_counted.py` | Weights and who they favour, identical-answer twins, the `?` pattern, group gaps like for like, proxy map, leakage scan. Guesses written before the checks, each with a computed verdict |
| 2 | `notebooks/02_simplicity_ladder_encodings_and_proxies.py` | Ladder from "nobody" through one rule, logistic regression and small trees to boosted trees (with an explainable tree figure), five encodings for columns with many answers, experiments, tuning, dropping sex and race and testing whether they can be rebuilt |
| 3 | `notebooks/03_the_exam_who_it_fails_and_why.py` | The official test file opened once, bootstrap ranges, calibration, error rates by sex, race and age, the mistakes, permutation importance, SHAP, partial dependence and a flip-sex what-if |

## How it is validated
* The official training file is the development data, the official test file is the exam. Test labels are not read before part 3.
* People with identical answers (twins) stay in one cross-validation fold, so lookalikes never sit on both sides.
* Scores are reported one vote per person and weighted to the population, side by side.

## Results
TODO-after-run. The table is filled from `reports/results.json` after the Kaggle run, and each number is checked against its figure.

| Question | Answer |
|---|---|
| Exam AUC of the final model (95% range) | TODO-after-run |
| Best simple rule and its exam AUC | TODO-after-run |
| Gain of boosted trees over logistic regression | TODO-after-run |
| Best encoding for high-cardinality columns | TODO-after-run |
| Cost in AUC of dropping sex, race and Hispanic origin | TODO-after-run |
| Can sex and race be rebuilt from the other columns (AUC) | TODO-after-run |
| Man-woman gap in true-positive rate on the exam | TODO-after-run |
| Exam AUC on rows with no twin in training | TODO-after-run |

## Run it
```
python get_data.py            # full data (downloads about 10 MB from UCI), run on Kaggle
python get_data.py --sample   # 20,000 + 8,000 row real sample for quick code checks
CENSUS_SAMPLE=1 pytest -q tests
sh smoke.sh 00_the_file_and_its_codes     # one notebook on the sample, output in /tmp/census_smoke
python build_report.py        # reports/report.html and reports/report.pdf
```
Sizes (sample share for model comparison, tuning share, bootstrap redraws, SHAP rows, trees) are set in `src/nbutil.py` and can be changed with the environment variables `CV_FRAC`, `TUNE_FRAC`, `N_BOOT`, `SHAP_N`, `N_TREES`, `NJOBS`.

## Limits
Data from 1994 and 1995 describes those years. The label is total person income cut at 50k and says nothing about hours or household income. Flagging individuals from census answers is an exercise here; see the last section of part 3.
