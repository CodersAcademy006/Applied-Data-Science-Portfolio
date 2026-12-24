# Census-Income (KDD): who earns above 50k, and who does the model fail?

About 300,000 people from the 1994 and 1995 US Current Population Surveys (UCI dataset 117, CC BY 4.0). The task is to tell from 40 survey answers whether a person's yearly income is above 50,000 dollars. About one person in sixteen is.

**What makes this study different.** Each row carries an instance weight (how many people in the US the row stands for). The study keeps asking whether an answer changes when each person counts as many people, and treats the fairness questions (sex, race, age) as part of the main story, from the first notebook on.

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
All numbers come from `reports/results.json` (full data, Kaggle run) and each is checked against its figure. AUC is the chance that a randomly chosen high earner gets a higher score than a randomly chosen other person (0.5 is a coin flip, 1.0 is perfect).

| Question | Answer |
|---|---|
| Exam AUC of the final model (95% range) | 0.9530 (0.9509 to 0.9553) |
| Best simple rule and its exam AUC | "worked all 52 weeks", 0.7605. The hand-made points rule with five more questions scores lower (0.7340) |
| Gain of boosted trees over logistic regression | +0.0045 AUC on the exam (95% range +0.0035 to +0.0054). Small but real; logistic regression is already at 0.9485, so the champion wins by a thin margin |
| Best encoding for high-cardinality columns | One-hot scored highest (0.9498) but the whole spread between encodings is 0.0010, smaller than the fold-to-fold noise of about 0.0023. No encoding clearly wins, so the final model kept the native one |
| Cost in AUC of dropping sex, race and Hispanic origin | 0.0029 on the development folds, 0.0023 on the exam (0.9553 with, 0.9530 without) |
| Can sex and race be rebuilt from the other columns (AUC) | Sex 0.819, Black 0.787, Asian or Pacific Islander 0.957 |
| Man-woman gap in true-positive rate on the exam | 17.2 points for the final model (29.9 points when the model sees sex). Men are flagged 10.3% of the time and women 2.7% |
| Exam AUC on rows with no twin in training | 0.9377, against 0.9804 on rows that have a twin. 26.9% of exam rows have a twin |

Other numbers worth knowing: calibration is close (average gap 0.18 points, Brier score 0.0326), permutation importance and SHAP agree with a rank correlation of 0.80, and the top columns are age, tax filer status, weeks worked, occupation code and education rank. Flipping only the sex answer in the model that sees sex raises the average predicted chance by 3.4 points.

## Kaggle run time
Full run on a Kaggle CPU, seconds per notebook: 00 = 17, 01 = 78, 02 = 559, 03 = 120. Notebook 02 is far above the 60 second target (about 100 model fits, 91 seconds for the encodings alone); 01 and 03 are also above 60 seconds. Whole run including setup and report: about 17 minutes.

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
