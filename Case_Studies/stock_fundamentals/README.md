# Company filings: does the next quarter show a profit, and how much does looking ahead inflate the score?

**Data source:** [OpenML, data id 43834](https://www.openml.org/d/43834)

This study uses 101,787 company filings from the US regulator (OpenML 43834, "Historical Financials Data for 3000 stocks", licence CC0, values parsed from SEC XBRL files). For each filing it asks one question: **does the same company's next filing show a profit?** The study spends most of its effort on one thing: measuring how much common shortcuts make such a model look better than it is.

**This is a data science exercise. It gives no investment advice.** Guessing the sign of next quarter's net income says nothing about whether a share price will rise or fall, and nothing here should be used to buy or sell anything.

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different here
The usual approach to a file like this is to compute ratios, split the rows at random, fit a boosted model and report one score. That approach lets the model see a company's later filings while it is tested on an earlier one, and it never says how large the damage is. This study does four things the usual notebook skips:
1. **A look-ahead ladder.** The same model is scored under six setups on the same test rows: an honest rolling time split, a split that skips the purge, a random row split, a random split by company, a company-average column built from all years, and a "previous filing" column built the careless way. Each rung has a measured size and a 95% range, on four validation years and again on the sealed exam.
2. **A trap in the file itself.** Inside each company the rows are stored newest first. A plain `shift(1)` to get "last quarter" returns the next quarter. The study measures what that one line is worth.
3. **A purged, time-ordered exam.** The exam is every filing dated 2019 or later. A training row only counts if its label (the next filing) was already known before the exam started.
4. **An "I do not know" option and a persistence baseline.** The simplest rule ("next quarter has the same sign as this one") is the bar to beat, and the model is also scored on how accuracy rises when it only answers the rows it is sure about.

I did not find a public write-up of this exact file through a short web search, so the claim about "the usual approach" describes common practice for fundamentals data in general.

## Data and splits
Each row is one filing (quarterly or yearly report) by one of 3,189 companies, filed between 2005 and July 2020 (most between 2011 and 2019). 42 columns are accounting values (total assets, net income, revenues and so on); 66% of the cells are empty, because the parser did not find the field. After cleaning (121 exact repeats and 114 conflicting same-day rows removed) there are 101,552 filings. A filing gets a label when the next filing of the same company came 20 to 200 days later: 89,010 filings. 68.3% of them are followed by a profit.

The sealed exam is the 6,188 labelled filings dated 2019-01-01 or later. The 80,374 development filings are those whose next filing is also before 2019; another 2,448 rows are purged because their label only became known after the exam began. Settings were chosen with four rolling yearly windows (validate 2015, 2016, 2017, 2018). Ranges everywhere come from resampling whole companies.

## Results
Numbers come from the latest full run on the Mac (`reports/results.json`).

- **The file.** The file is stored newest first inside every company (100% of companies). About 32% of the balance-sheet values equal the previous filing's value to the last digit (the parser seems to carry numbers forward), and 4,230 rows have zero or negative total assets, which makes their ratios meaningless.
- **Persistence is a strong rule.** A profit is followed by a profit 89.8% of the time, a loss by a profit 22.2%. Repeating the current sign gets AUC 0.850 on the validation windows and 0.826 on the exam.
- **Hypotheses.** Of 10 guesses written before testing in notebook 1, 7 held and 3 failed: a profit is followed by a profit at least 90% of the time (89.8%), many empty cells go with fewer profits (the opposite: AUC 0.576), high leverage goes with fewer profits (the opposite: AUC 0.558). Wrong in notebook 2: a random split inflates AUC by at least 0.01 (it adds 0.0036). All 5 exam guesses in notebook 3 held.
- **Drift.** The share followed by a profit falls from 73.6% (2011-2012) to 65.7% (2017-2018) to 56.7% in the exam. The boosted model predicts 57.6% on the exam, so it follows the drop.
- **Validation windows.** AUC (mean of four windows): constant 0.500, persistence 0.850, ROA only 0.875, logistic on all columns 0.920, boosted trees 0.929. History columns matter most: removing them costs 0.027 log loss, the next group (profit ratios) 0.005, the rest under 0.001.
- **The ladder, validation windows (AUC change against honest 0.930, in points).** No purge +0.02, random rows +0.36, random by company +0.30, company average over all years +1.39, file-order lag +6.17 (accuracy +11.2 points). Under random 4-fold splitting 75% of test rows have their own next filing in training.
- **The ladder, sealed exam (AUC change against honest 0.914, 95% range).** No purge -0.05 (-0.12 to +0.03), random rows +0.07 (-0.01 to +0.18), random by company +0.06 (-0.04 to +0.17), company average +1.61 (+1.28 to +1.99), file-order lag +4.01 (+3.33 to +4.71). On the exam the file-order lag matches the true next sign in 87% of rows, so its gain is smaller than in validation (97% to 99% in most years), and its log loss gets worse by 0.046 even though AUC rises. The surprise: on this file the common random split changes the score very little. The damage comes from features that carry the future (a company average, a mis-ordered lag).
- **Placebo.** Training on shuffled labels gives a mean AUC of 0.505 (highest 0.555) over 10 fits, so the honest pipeline has no hidden shortcut.
- **Exam (opened once, 6,188 filings, 6,138 from companies seen in development).** AUC: boosted trees 0.914 (0.905 to 0.924), logistic on all columns 0.904 (0.894 to 0.914), logistic on ROA only 0.855 (0.841 to 0.868), persistence 0.826 (0.814 to 0.837). Log loss: boosted 0.368, persistence 0.464. Paired gain of boosted trees over persistence: AUC +0.088 (+0.082 to +0.094), log loss -0.096 (-0.105 to -0.086).
- **Where the model is wrong.** AUC by size: small 0.907, middle 0.902, large 0.855. Sign changes are hard: of 556 profit-to-loss events the model calls 96 (17.3%) at the 0.5 cut, of 496 loss-to-profit events 141 (28.4%). Inside rows with a profit now the AUC is 0.793, inside rows with a loss now 0.811. Yearly-report months (February, March) are harder (0.889) than other months (0.928). Calibration is close: the biggest decile gap is 4.0 points.
- **Saying "I do not know".** Answering every row gives 84.0% accuracy; the 80% most confident rows 90.1%; the 50% most confident 94.9%. The persistence rule answers everything at 83.0%.
- **What the model uses.** Shuffling a column ranks `pos_last4` (share of profits in the last four filings) far ahead, then the current sign and EPS. The straight-line model agrees on the top column; rank correlation between the two methods over all 25 columns is only 0.42, so below the top the two methods disagree.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | rows, columns, gaps, cleaning counts, newest-first order, repeated numbers, how the label is built |
| `notebooks/01_audit_and_eda` | patterns column by column, drift, company identity, 10 hypotheses with computed verdicts |
| `notebooks/02_baselines_and_leak_ladder` | rolling windows, baselines, tuning, column groups, the look-ahead ladder, placebo |
| `notebooks/03_sealed_exam` | exam scores with company-level ranges, ladder on the exam, error groups, "I do not know" curve, two importance methods |
| `src/` | `data.py` (cleaning, ratios, label, purged split), `models.py` (models, scores, company bootstrap, rolling windows), `nbutil.py` |
| `tests/` | 6 tests: label and lag direction, purge, file-order trap, persistence rule, bootstrap, rolling windows |
| `reports/` | 73 figures, `captions.json`, `results.json`, `report.html`, `report.pdf`, `environment.json`, `EXAM_OPENED.txt` |

## Run it
```
python get_data.py            # downloads the file from OpenML once (on a Mac, set SSL_CERT_FILE=/etc/ssl/cert.pem if certificates fail)
# execute notebooks 00 to 03 in order, then
python build_report.py
```
A smoke run on 600 companies: `./smoke.sh 00_what_we_have` and so on (writes to `/tmp/sf_smoke`).

## Limits
- The file has no fiscal period and no statement type. A filing may carry quarterly or year-to-date income, so "profit" means "net income above zero in that filing".
- About a third of balance-sheet values look carried forward from earlier filings, so some ratios describe an older quarter than the filing date suggests.
- The exam labels need a next filing, and the file ends in July 2020, so the newest exam filings are missing. Only 50 exam rows come from companies absent from the development rows, so new-company performance is not measured.
- Tuning, column-group and placebo fits use a random half of each window's training rows to keep each notebook near a minute.
- The label is the sign of next net income. It says nothing about prices, returns or valuation.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
