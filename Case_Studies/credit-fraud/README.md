# Credit card fraud: catching 74 frauds in a sealed two-day test

**Data source:** [Kaggle, mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Data: the ULB credit card file (284,807 transactions over two days, 492 frauds, 0.17%). The 28 `V` columns are scrambled by the bank for privacy, so I can see that a column matters but not what it means. Issue #16.

## What I found
- A model that says "never fraud" is right 99.83% of the time and catches nothing. Accuracy is useless here, so the main score is PR-AUC (how well the true frauds sit at the top of the ranked list).
- I cut the data by time, not at random. Frauds in the first part of the file train the models and the last part is a sealed test that I opened once. It holds 56,746 rows and only 74 frauds.
- On the sealed test, random forest scores PR-AUC 0.816 (95% range 0.73 to 0.90), boosting with random oversampling 0.812 (0.72 to 0.89), boosting with SMOTE 0.803, logistic regression 0.757 (0.64 to 0.85). These ranges overlap a lot, so with 74 frauds I cannot say which of the first three is best. Random forest ranks first in 65% of redrawn test sets and no model ranks first more often.
- The model that finds fraud without labels (isolation forest) scores 0.074, close to useless. Labels matter.
- The champion was picked on the training folds before the test was opened: boosting with random oversampling. It beats the SMOTE version by +0.010 PR-AUC on the test, and the range of that gap (-0.005 to +0.024) includes zero.
- Fixing the imbalance with oversampling lifted boosting from 0.557 (class weights) to 0.766 in cross-validation. For logistic regression the lift was small (+0.033).
- A shuffled split reads 0.098 PR-AUC higher than the time split (0.655 against 0.557), so a careless split flatters the model.

## Money view (example costs, not real ones)
I assumed a missed fraud costs its Amount and each alert costs 5 to review. Flagging nothing costs 7,728 on the test. A rule that raises an alert when probability times Amount is at least 5 costs 2,712 and raises 54 alerts, 24 of them real. A plain "probability at least 0.5" costs 3,945. The threshold picked on training data (0.285) costs 3,960, and the best threshold in hindsight would have cost 2,433. Raising the review cost to 100 per alert cuts the alerts to 11 and the cost stays below doing nothing.

## What I would not claim
- 74 test frauds is a small number. One fraud moves recall at 90% precision by 1.4 points.
- The costs are examples. Real review and loss numbers change the best threshold.
- The partial dependence plot only covers ordinary rows (most frauds sit far outside its range), so it shows direction only.
- The test period has a lower fraud rate than training (13.0 against 17.6 per 10,000), so a live system would need regular re-checking.

## How to run
- Notebooks in `notebooks/` run in order 00 to 03. `reports/report.html` and `reports/report.pdf` hold all 45 figures with their takeaways. `reports/results.json` holds every headline number.
- Full run takes about 20 minutes on a free CPU (notebooks 02 and 03 dominate). Tests: `pytest tests` (smoke mode on a sample).
- The raw file is not stored in the repo. `get_data.py` fetches it.

## Where this was last run
Last full run: Kaggle CPU. Library versions were not recorded for that run (Kaggle images carry an older scikit-learn than the Mac's 1.9.1). `reports/environment.json` says so.
