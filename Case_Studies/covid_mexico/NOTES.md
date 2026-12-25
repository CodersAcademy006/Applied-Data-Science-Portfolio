# Notes: Mexico COVID-19 risk study

## What went wrong along the way
- The first version of the clock-fix weights used one censoring curve per stay type. The development rows from the first big file dump (symptoms before 30 March) all have 14 or more days of follow-up, so that single curve counted them as if many similar people had dropped out of view. The weighted 14-day death share came out at 1.1% for the week of 23 March, then 4.6% the next week, a jump the data does not support. The curves are now fitted per stay type and per week of first symptoms; the weekly line is smooth (2.2%, 2.7%, 2.7%, 2.9%, 2.9%, 2.6%, 2.0% from the week of 23 March).
- Hypotheses H2 and H3 first compared the two earliest March weeks with early May. Those March weeks have a few hundred people each and the naive share there is tiny, so the comparison said the share "fell -188%". The windows were changed to the end of March (23 and 30 March) against early May after I had looked at the weekly curve, so this choice is not blind. The verdict for H3 depends on the window; the peak-to-last numbers are shown beside it.
- My first caption for the clock experiment claimed that "the clock mostly spoils the level of the risk". The experiment mixed in time drift. The experiment now uses a random split so that only the label differs.
- Exam weights from the development censoring curves would have been wrong: exam rows were written sooner after symptoms. They now use censoring curves fitted on the exam cohort itself.
- Age-60 rule: first version gave a flag (1.001 or 0.001) as a "risk" and a Brier skill of -8; it now uses the observed share in each group.
- State names came with single quotes from the source; they are stripped.

## Findings
- 263,007 people, 4,542 deaths (1.7%), 39.0% positive. All death dates fall on or before the day the row was written, so the label has a clock: 79% of rows were written within 14 days of first symptoms.
- Hospital patients: naive death share 3.0% (0-2 days of follow-up) to 16.4% (22+ days). Kaplan-Meier death by day 14: 10.5% (positive, kept in hospital), 6.1% (negative, kept in hospital).
- The door moves a lot: share positive 10.6% to 42.9%, hospital share 29.2% to 24.0%, sentinel clinics keep 39.9% of their people in hospital against 18.9% elsewhere.
- Naive death share peaks in the week of 23 March and falls 43% by 4 May; the weighted 14-day share peaks in the week of 13 April and falls 30%.
- Negative control: negatives 1.34% against positives 3.65% 14-day death share. Negatives-only model scores AUC 0.869 on positives, positives-only model 0.869. The test result adds 0.0000 AUC when dropped from the full model.
- Hypotheses: 8 of 10 right, 2 wrong (age alone lost to pneumonia by 0.006 AUC; the men to women ratio is above 1 from 40 to 79 and falls to 0.93 at 80 and over).
- Time folds (3): boosted trees Queue AUC 0.912, Door 0.896, People 0.790; logistic Door 0.887; points score 0.875; age-60 flag 0.666. Fold spread of AUC 0.032.
- Random split inflates AUC by only 0.009 here. A model trained on the naive label predicts 93% of the observed 14-day share; a model trained on the 14-day label predicts 102%. AUC gap 0.017.
- Frozen model (31 March) predicts 0.79 times the observed risk in the last test week; growing refit 1.03; 3-week refit 1.16.
- Exam (11-16 May cohort, 4,532 labelled, 532 deaths): boosted Queue AUC 0.932 (0.919 to 0.943), Brier skill 0.132 (0.105 to 0.156); logistic Door 0.910; points score 0.894; age-60 flag 0.703. Predicted over observed 1.13 (boosted Queue), 0.97 (logistic Door).
- On all exam rows against the naive label: AUC 0.921, predicted over observed 2.30. The clock changes the level of the risk by a factor of two and the ranking by 0.01 AUC.
- 7 of 20 subgroups have a level range that misses 1; weakest ranking inside age 80+ (0.765) and inside people kept in hospital.
- Importance: kept in hospital dominates both methods (permutation 0.134 AUC lost). Rank correlation of the two methods 0.89.

## Checks run
- 4 notebooks run on the Mac from an empty `reports/` folder, no failed cell; figure edge scan flags none; phrase scan clean; 6 tests pass; smoke runs of all four notebooks on a 30,000-row sample finished.
- Figures opened by me: see the PR text.

## Checks not run
- No second machine, no Kaggle run.
- No wave-to-wave test: the file holds one rise of one wave.
- The independence assumption behind the clock-fix weights cannot be tested with this file. No sensitivity run with different weight caps was made.
- No check against the official open data of later dates.
- Not every figure was opened.
