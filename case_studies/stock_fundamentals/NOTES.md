# Notes: company filings and the look-ahead ladder

## What went wrong along the way
- The first idea for the leak "random split" assumed it would inflate the score a lot. It does not: on the exam it adds 0.07 AUC points (range -0.01 to +0.18). The notebook guessed 0.01 or more, the guess was wrong, and the verdict says so. The real damage comes from a company-average column (+1.6 points) and from a lag built in file order (+4.0 points on the exam, +6.2 in validation).
- The file-order lag matches the true next sign in 97% to 99% of rows for most years but in only 85% of rows for 2019 filings, so its gain shrinks on the exam. I did not find the reason. A guess is that some companies appear twice in the file in different blocks (the second block of the first company, AA, repeats rows in another order).
- The file-order lag raises AUC on the exam but makes log loss worse (+0.046), because the column is wrong in 13% of exam rows and the trees trust it too much. Accuracy rises 3.2 points. The score that looks best depends on which one you read.
- Hypotheses H5 (stale share is noise) came out "right" by the written rule (AUC 0.480) although the chart shows a 10 point difference in profit share between the cleanest and the stalest filings. The rule was about single-column ranking, and the chart is about group averages. Both are true.
- The first version of the validation notebook took 96 seconds. Tuning, column-group and placebo fits now use half of each window's training rows, and the two cross-validation rungs use 4 folds. The notebook runs in about 50 seconds.
- The partial dependence plot first showed probabilities below zero, because scikit-learn's default for boosted trees returns the raw score. It now uses `method="brute", response_method="predict_proba"`.
- A caption said "11,252 to 11,252 rows" for windows of different sizes (it used the first window twice). It now uses the minimum and maximum.
- One edit to notebook 0 swallowed a following statement into a comment; the companies count was missing from `results.json` until the notebook was rerun. The final run started from an empty `reports/` folder.

## Findings
- 101,787 filings, 3,189 companies, 2005 to July 2020, 66% of cells empty. 89,010 filings get a label; 68.3% are followed by a profit.
- The file is newest first inside every company. About 32% of balance-sheet values repeat the previous filing's value exactly.
- Persistence: profit to profit 89.8%, loss to profit 22.2%. Persistence AUC 0.850 (validation mean) and 0.826 (exam).
- Boosted trees: 0.929 validation mean, 0.914 on the exam (0.905 to 0.924). Paired AUC gain over persistence +0.088 (+0.082 to +0.094).
- Base rate drift: 73.6% (2011-2012), 65.7% (2017-2018), 56.7% exam. The model's mean prediction follows it (57.6%).
- Ladder (exam, AUC points vs honest): no purge -0.05, random rows +0.07, random by company +0.06, company average +1.61, file-order lag +4.01.
- Sign changes are the hard part: 17.3% of profit-to-loss events and 28.4% of loss-to-profit events are called right at the 0.5 cut.
- Selective answers: 90.1% accuracy on the 80% most confident rows, 94.9% on the 50% most confident, against 84.0% on all rows.
- Large companies are the hardest group (AUC 0.855 against 0.907 for small ones).
- History columns carry most of the model: removing them costs 0.027 log loss; data-quality flags cost nothing once the other columns are present.
- Importance methods agree on the top column (`pos_last4`) but only weakly overall (rank correlation 0.42).

## Checks run
- 4 notebooks run on the Mac with no failed cell, each between 2 and 51 seconds; smoke runs of all four on 600 companies passed first.
- 6 tests pass; figure edge scan flags none; phrase scan clean; the placebo AUC is 0.505.
- Figures opened by me: see the PR text.

## Checks not run
- No second machine, no Kaggle run.
- No second random seed for the ladder or the boosted models (the ranges come from company resampling and leave out model randomness).
- Not every figure was opened.
- No check of the parsed values against the original SEC filings.
