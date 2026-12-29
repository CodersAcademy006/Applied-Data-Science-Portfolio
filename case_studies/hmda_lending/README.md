# Washington mortgages 2016: how much of the approval gap survives matching?

**Data source:** [Kaggle, miker400/washington-state-home-mortgage-hdma2016](https://www.kaggle.com/datasets/miker400/washington-state-home-mortgage-hdma2016) (HMDA 2016, Washington State, licence CC0)

Lenders report every mortgage application under the Home Mortgage Disclosure Act. In this file 339,676 applications ended in a lender decision, and 18.9% of them were denied. Black applicants were denied 8.9 points more often than White applicants, Hispanic applicants 7.4 points more. The study asks how much of each gap is left when people are compared only with White applicants whose file looks the same, and what something missing from the file (credit score first of all) would have to be like to account for the rest.

## What is different here
The usual notebook on this data plots approval rate by race, reads the gap as a hint, and fits an approve or deny classifier. This study builds a ladder of exact matching: loan kind, then income, loan size, county, neighbourhood and lender, and follows each gap up the ladder. It also tracks who falls out for lack of a match, checks how much the answer moves with the amount of data, splits the leftover gap by the lender's stated denial reason, and works out how strong an unrecorded trait would need to be. The baselines and models are here too, as support.

Nothing here shows that any lender treated anyone differently because of race. The file lacks credit score, debt-to-income, loan-to-value and savings, so a leftover gap has several possible causes that this data cannot separate.

## Results
All numbers come from `reports/results.json` and `reports/captions.json`. Gaps are percentage points of denial rate against White (not Hispanic) applicants.

| Group | Raw gap | Matched to county (share matched) | Matched with neighbourhood and lender (share matched) | 95% range of the last column, over lenders |
|---|---|---|---|---|
| Black | 8.9 | 8.7 (95%) | 7.5 (20%) | 4.2 to 10.1 |
| Hispanic | 7.4 | 6.5 (88%) | 4.7 (14%) | 2.2 to 6.7 |
| Asian | 0.7 | 3.0 (96%) | 3.2 (22%) | 2.0 to 4.6 |
| American Indian | 11.0 | 7.5 (87%) | 3.2 (14%) | -0.1 to 7.5 |
| Pacific Islander | 6.8 | 7.1 (94%) | 2.3 (17%) | -1.0 to 4.6 |

**Read the last rung with care.** It covers only about one in five Black applicants, and its value depends on how much data there is. On the sealed 20% of rows it gives 2.5 points for Black applicants with a range of -9.2 to 14.7, on the other 80% it gives 5.8, and on all rows 7.5. The county column covers almost everyone and hardly moves from the raw gap.

* **Model check.** Boosted trees that never see race score AUC 0.831 on the exam. Black applicants are denied 4.6 points more often than the model expects from their files, Hispanic applicants 2.4 more, White applicants 0.8 less.
* **Lender matters a lot.** AUC falls from 0.826 on random folds to 0.702 on lenders the model has not seen.
* **Stated reasons.** Of the 7.5 point Black gap, 4.4 points are denials with no reason recorded, 1.9 are credit history and 1.0 debt-to-income.
* **Missing column.** To explain 7.5 points, a yes or no trait that raises denial by 20 points would need to be 37 points more common among Black applicants. The E-value is 2.04 (1.72 for Hispanic). Recorded traits used as yardsticks reach only 1 to 2 points each, but credit record could easily be a much stronger thing than any of them, and this file cannot say.
* **Sex.** Female minus male is +2.4 points raw and -0.9 after the full match.

## The questions
### 1. Does matching on recorded things remove the Black gap?
* **Question:** how much of the 8.9 points survives?
* **What was thought:** more than half would go (H1).
* **What was done:** exact matching ladder, lender bootstrap, sealed rows, random slices.
* **What turned out true:** 8.7 at county level, 7.5 at the last rung on all rows, smaller and very uncertain on slices.
* **Consequence:** differences in the recorded mix of loans and incomes explain little of the gap.
* **Verdict:** CLOSED for H1 (failed on all rows), SPLIT on the exact size of the last rung.

### 2. Does the lender matter more than income?
* **Question:** which block moves the gap?
* **What was thought:** lender (H2).
* **What was done:** each block left out of the full match.
* **What turned out true:** on the 80% development rows, leaving out lender moves the Black gap by +3.6 points and income by +0.9. On all rows the same kind of test gives smaller changes (+1.3 for lender).
* **Consequence:** where people apply is part of the story.
* **Verdict:** CLOSED on direction, SPLIT on size.

### 3. Is credit history the main stated reason?
* **What was thought:** it carries the largest part (H3).
* **What turned out true:** it is the largest stated reason (1.9 points), but blank reasons carry more (4.4).
* **Consequence:** the reason column cannot settle what drives the leftover.
* **Verdict:** CLOSED, failed as written.

### 4. Purchase or refinancing?
* **What was thought:** a bigger Black gap for purchases (H4).
* **What turned out true:** 3.7 for purchase, 7.9 for refinancing, 22.0 for home improvement (a small group).
* **Consequence:** a single headline gap hides large differences between products.
* **Verdict:** CLOSED, failed.

### 5. How strong would a missing trait have to be?
* **What was thought:** a risk ratio of 2 or more (H5).
* **What turned out true:** E-value 2.04, and about 1.7 at the low end of the range (see the E-value figure).
* **Consequence:** a strong credit record difference could do it; a weak one could not.
* **Verdict:** SPLIT. The arithmetic is settled, whether such a trait exists is open.

### 6. Women and men
* **What was thought:** within 2 points after matching (H6).
* **What turned out true:** -0.9 points.
* **Verdict:** CLOSED.

## What this study cannot state
* That any applicant was denied because of race or sex.
* That the leftover gap is unexplained by credit: credit score is simply absent.
* Anything about people who never applied, were steered elsewhere or withdrew before a decision.
* Anything outside Washington State in 2016.
* Why 46% of denials carry no reason.

## Choices to keep in mind
* Withdrawn, incomplete and purchased loans are left out. Counting incomplete and withdrawn files as denials puts the Black last rung gap between 7.5 and 11.4.
* Neighbourhood includes the tract's minority share band, which itself travels with race.
* After matching, tract minority share still differs for Black applicants by 0.16 standard deviations, above the usual 0.1 mark.
* The last rung uses bands, so people in one cell are alike without being identical.

## Notebooks
`notebooks/00_what_we_have`, `01_audit_and_eda`, `02_experiments`, `03_exam_and_sensitivity` (jupytext `.py` sources with executed `.ipynb`). 80 figures with computed captions; `python build_report.py` writes the HTML and PDF reports.

## Run it
```
python get_data.py
# then run the four notebooks in order
python build_report.py
python -m pytest -q tests
```

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
