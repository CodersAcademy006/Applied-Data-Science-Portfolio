# Loan and credit risk: who defaults, what cut-off makes money, and when should the model say "I do not know"?

**Data source:** Credit risk table and a Kaggle playground look-alike, both shipped in this repository (original download pages not recorded).

A lender has 32,581 past loan applications with the outcome attached (did the borrower default?). This study asks five things: which applicants default, how well a model ranks them, which cut-off makes money under **stated, assumed costs**, whether the scores are honest percentages, and which age and home-ownership groups the model treats differently. The last one is a **description** of how the model behaves and carries no legal meaning.

It rebuilds the earlier `Core_ML_Projects/Regression/Loan_Approval_System.ipynb` (a random forest scored on accuracy) from the raw rows up. Data: `finance_credit_risk_dataset.csv` (the original table, main data) and `loan_approval_train.csv` (a look-alike file made by a model; used in one experiment only). Neither file ships with a licence text in this repo; check the Kaggle dataset pages before reusing the data elsewhere.

**Read first:** `reports/report.html` (80 figures, each with a takeaway computed from the data, click to zoom) or `reports/report.pdf`. The story is in four notebooks under `notebooks/` (executed copies included).

## What is different here
Most notebooks on this table clean it, fit a few classifiers and report accuracy or AUC. This study builds around three things they skip:
1. **An "I do not know" option.** With conformal prediction every applicant gets approve, decline or **refer to a person**, with a coverage promise (about 18 in 100 real defaulters and repayers may fall outside their set at the alpha chosen here). I show whether the promise holds on the locked exam, what share is referred, what a referral costs under assumed fees, and whether referrals pile up in particular age or home-ownership groups.
2. **A data audit that changes the conclusion.** The file contains sharp rules: every renter with a loan above 30% of income defaulted, and applicants under 20,000 a year default 81% of the time. A model finds these easily, so a headline AUC of 0.95 overstates what a lender could expect. I report the score with and without the first rule's rows.
3. **Money and honest scores on top of ranking.** The cut-off comes from a stated cost model with a sensitivity grid, calibration is checked on the exam, and groups are compared on errors as well as averages.

The usual baselines (simple rules, logistic regression, scorecard, forest, boosted trees) are all here as the comparison.

## Results (all numbers come from `reports/results.json`)
- **Data.** 32,581 rows, 21.9% defaulted. Cleaning removed 172 rows (165 exact duplicates, 5 ages above 100, 2 job lengths above 60 years). 20% of the rows (6,482) were locked as an exam before any exploring.
- **Guesses.** 11 of 12 written-down guesses held. Wrong: H4 (age 20 to 24 defaults only 1.8 points more than 40 and over, I guessed 3).
- **Hard rules in the file.** 1,883 practice rows (7.3%) are renters or "OTHER" with loan percent income above 0.30; every one defaulted and they hold 33% of all defaults. Applicants under 20,000 a year (822 rows) default 81%. Grade explains 90% of the interest rate.
- **Ranking, exam (opened once).** AUC **0.952** (95% range 0.945 to 0.959), against 0.729 for the grade table, 0.868 for logistic regression and 0.851 for the grade table plus the renter rule. Without the renter-rule rows the model scores **0.929** (0.919 to 0.938) against 0.777 for the grade table. Taking the grade and interest rate away costs about 0.046 AUC.
- **Money (assumed costs: 3 years of interest on repaid loans, 60% of the amount lost on default).** Cut-off 0.40 chosen on practice rows. Exam profit per 1,000 applicants: **1,987,483** for the model, 876,956 for approving everyone, 1,180,903 for refusing grades D to G (model minus grade rule 806,580, range 734,220 to 867,291). The best cut-off moves between 0.13 and 0.66 when the two assumed costs change, so the cut-off is only as good as those guesses. Profit data only covers people the old lender approved.
- **Calibration.** Average gap between predicted and actual default rate (ECE) 0.0115 on the exam; a Platt recalibration brings it to 0.0029. Balanced class weights would have pushed it to 0.103 in the practice folds.
- **"I do not know".** At the chosen alpha of 0.18 (the best alpha with at most 10% referred and coverage of at least 80%), exam coverage is 81.7% of repayers and 83.9% of defaulters and 10.0% of applicants are referred (range 9.2 to 10.6). Auto-approved loans default 3.2%, referred 14.2%, declined 76.2%. With an assumed 80%-right reviewer and a fee of 150, the referral option **loses** 41,763 per 1,000 applicants on the exam (range -79,097 to -1,006). It only starts to pay when the review desk can take about 20% of applications.
- **Who is referred.** Renters 10.7%, mortgage holders 11.0%, owners 0.6%; by age band 6.7% to 10.7%. The coverage promise holds for all loans together; for defaulters with a mortgage it was 66.5% against the promised 82%.
- **Groups (a description).** Approval by the model: owners 92.7%, mortgage holders 92.9%, renters 73.2%; by age band 81.6% to 84.8%. Defaulters caught: renters 83.2%, owners 92.9%, mortgage holders 48%. Repayers refused: renters 1.0%, owners 0%. Without age and home ownership as inputs the largest home-group approval gap drops from 19.7 to 11.4 points and AUC to 0.929; the remaining columns can still rebuild "is a renter" with AUC 0.73 and "is under 25" with 0.92.
- **Inside the model.** Permutation importance and SHAP agree (rank correlation 0.97, all top 5 columns shared). Loan burden, grade and income lead; SHAP shows the renter cliff directly.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | rows, columns, impossible values, duplicates, the look-alike file, the old notebook |
| `notebooks/01_audit_and_eda` | cleaning log, locked exam, 12 guesses with computed verdicts, the two cliffs |
| `notebooks/02_baselines_and_experiments` | simple rules, validation noise, models, experiments, tuning, cut-off in money, dirty-rows test, conformal sets |
| `notebooks/03_final_exam_and_interpretation` | exam with bootstrap ranges, money, calibration, mistakes, groups, referral on the exam, SHAP |
| `src/lcr.py` | cleaning, features, models, money, conformal sets |
| `tests/test_smoke.py` | small-sample pipeline check and a conformal coverage check |
| `get_data.py` | copies the two csv files from the repo into `data/` and checks row counts |
| `NOTES.md` | findings in order, what went wrong |
| `reports/` | 80 figures, `captions.json`, `results.json`, `report.html`, `report.pdf`, `environment.json` |

## Run it
```
python get_data.py
jupytext --to ipynb notebooks/*.py && jupyter nbconvert --execute --inplace notebooks/0*.ipynb
python build_report.py
python -m pytest -q tests          # about 1 second
```
Notebook 02 takes about 70 seconds and notebook 03 about 35 seconds on a laptop, one thread.

## Limits
The costs are assumptions. The file has no dates, so there is a random split only and no test of drift. It holds only approved loans, so it cannot say what happens to people the old lender refused. The sharp rules in the data make the headline AUC friendlier than real lending would be. Group numbers describe this model on this file and say nothing about lawfulness.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
