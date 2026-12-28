# Notes: hospital charges

## What went wrong along the way
- OpenML needed the certificate path on the Mac (`SSL_CERT_FILE=/etc/ssl/cert.pem`); `get_data.py` says so.
- First marker for "very high markup" used a threshold of 25 and matched no rows (the 99.9th percentile is 13.5). It is now a percentile, so it adapts to the data.
- While plotting the markup I noticed a flat line near 1.06. It is Maryland (99.9% of its rows). A new audit figure and a "without Maryland" check were added; the state result holds without it (40% against 43%).
- The first version of the "random cuts flatter the score" demo showed a gap of 0.03 R squared, much smaller than a smoke run on 600 hospitals suggested (0.17). A second, more flexible model was added to show how the gap depends on how much room a model has to memorise (0.034 against 0.056). The honest message is that the flattery is real but modest here.
- One caption quoted skill at "k = 12" but read the k = 8 entry. Caught by reading the figure against `results.json`, fixed to read k = 12.
- Matplotlib's `boxplot` argument `labels` is gone in the installed version; the code uses `tick_labels`.
- The ladder method and the mixed model disagree on the hospital share (13% against 22% for billed price) because they credit overlap between state and hospital differently. The caption says so with both numbers.
- Stale keys: `results.json` keeps old keys when a notebook changes, so the final run started from an empty `reports/` folder.

## Honesty notes
- Hypothesis H1 (DRG explains more than half) was written after a first quick look at the headline variance had shown about 54%; this is stated in notebook 1. All other thresholds were written before any look.
- The best model at k = 0 on the exam is the boosted-tree model that also reads what Medicare pays, but the gain over the neighbour-habit model is within the ranges (57.1% against 50.1%, ranges overlap).
- The exam skill is higher than the development cross-check for most rungs (largest gap 7.5 points). Exam training uses all development hospitals (more than the 2 of 3 used in each cross-check fold), and 667 hospitals is a modest exam, so I read the two as consistent in order and different in size by up to 7.5 points.

## Findings
- Billed price variance: procedure about half, state about a fifth, hospital about a fifth (mixed model: 47%, 19%, 22%; exam: 46%, 21%, 20%). Paid price: the procedure alone gives 86%.
- Hospital habit is one stable number: split-half correlation 0.99; procedure habit against medical habit 0.93; 49% of habit spread sits between referral regions.
- A new hospital's habit is learned fast: with two of its prices shown, skill reaches 90% of the k = 30 level on the development folds.
- Billed prices at the top habit tenth are 5.3 times those at the bottom tenth, total paid 1.03 times, Medicare paid 1.00 times.
- Maryland bills at about 1.06 times paid on 99.9% of its rows.
- Two of my nine guesses failed: markup does not fall with DRG price (slope 0.00), and bigger hospitals bill higher (Spearman +0.29).

## Checks run
- 4 notebooks run on the Mac, 0 failed cells; figure edge scan flags none; phrase scan clean; 7 tests pass; smoke runs on 600 hospitals.
- Figures opened by me: see the PR text.

## Checks not run
- No second machine, no Kaggle run.
- No time-ordered test (one year only).
- The mixed model uses a Gaussian error on log prices; no robust version was fitted.
- Not every figure was opened.
