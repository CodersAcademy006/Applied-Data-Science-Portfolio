# Online Retail II project: working notes

Plain notes in the order I found things. The notebooks hold the evidence; this is the short version. All numbers come from the full-data run on the Mac (`reports/results.json`).

## What the raw file looked like (notebook 00)
- 1,067,371 rows in two sheets. Both sheets contain 1 to 9 Dec 2010: 1,088 invoice numbers (45,046 rows) appear twice.
- **22.8% of rows (243,007) have no Customer ID.** They carry 13.1% of positive sales money. The study cannot follow them, so it covers registered customers only (5,852 customers after cleaning).
- 19,494 cancellation lines (invoice starts with C), 34,335 exact duplicate lines, many non-product codes (postage, fees, adjustments), price-zero rows, and a few giant lines (one of 80,995 items, one unit at 1,157 pounds).
- Some `Description` cells are numbers instead of text. This broke the parquet write on Kaggle (see failures below).

## Cleaning (notebook 01)
- Sales table after the logged rules: 776,577 rows. The biggest rule is "no Customer ID" (226,637 rows left after the earlier rules).
- Rule 1 (second copy of an invoice found in both sheets) and the decision to keep cancellations out of sales are judgement calls, written up in the notebook.

## What I guessed against what the data said
- Confirmed: busiest month is November in both years (H1); top 20% of customers bring 77% of revenue and the top 1% bring 32% (H2); 27.6% bought once (H3); overseas invoices are bigger, 419 against 299 pounds (H4); mean invoice 1.54 times the median (H6); basket size and bill move together, rank correlation 0.85 (H7); return count rises with spend but return rate stays flat, 1.6% to 2.5% (H8); recent buyers come back 4.9 times as often as long-quiet ones (H9); top 10% of products give 62% of revenue (H10); 83% of a typical month's customers are returning (H11).
- **Wrong: H5.** I expected no orders on Saturday. There are 30 Saturday orders (Sunday has 4,740, Thursday 7,693). Tiny, but not zero.

## Customer groups (notebook 01)
- Silhouette is highest at 2 groups (0.44). I chose 4 (silhouette 0.37) because 2 groups cannot drive different actions and 4 to 6 is what a marketing team can run. Restarts agree (adjusted Rand 0.96 mean, 0.93 worst).
- Groups: Champions (19% of customers, 72% of revenue, median 13 orders, last seen 15 days ago), At risk, Recent newcomers, Lapsed or one-off (35% of customers). Names and actions come from a rule on the group medians and are printed in the notebook.
- A silhouette of 0.37 means the borders blur. The groups exist to help a team decide what to do next, and the data does not split into them on its own.

## Cohorts (notebook 01)
- A typical cohort keeps 21% of its customers in month 1 and about 18% at month 6. Month-1 retention shows no clear trend across cohorts (+0.13 points per cohort).
- The December 2009 cohort contains long-standing customers, so it looks much better than the rest.

## Customer lifetime value (notebook 01)
- Formula: average order value x orders per year x chance still active. Checked at 2010-12-09 against the next 365 days.
- Rank correlation with actual spend 0.59 (formula) against 0.62 (naive "last 12 months"). The formula does **not** beat the naive rule, and it overshoots the total by 28% (8.67 million predicted, 6.76 million actual). Top 10% by formula captured 60% of next-year revenue.

## The repeat-purchase model (notebook 02)
- 16 monthly cutoffs (2010-03-09 to 2011-06-09), 90-day label, 11 time-ordered test cutoffs.
- Best simple rule: "most orders so far", mean AUC 0.755. "Bought recently" gets 0.713 (my expected baseline is not the strongest one).
- Logistic regression 0.776, wins at all 10 scored cutoffs, average gain +0.021. Random forest and gradient boosting land between 0.769 and 0.776. A 16-setting tuning grid on gradient boosting gains only +0.003. I use logistic regression as the final model, the simplest of the near-equal options.
- **My leakage guess was mostly wrong here.** Random 5-fold gave 0.779 against 0.772 time-ordered, a gap of only 0.007. The time-ordered number is still the one I report.
- Recency alone gives 0.712. The biggest step up is adding frequency, spend and tenure (+0.056).
- Learning curve is flat from 2,204 to 28,892 training rows. More history of this kind would not help much. Score on the training rows (0.739) is lower than on later cutoffs (0.799): the model is not memorising, the later test cutoffs are easier.

## Final exam, cutoff 2011-09-09 (notebook 03)
- AUC 0.794 (95% range 0.782 to 0.806) on 5,253 customers, against 0.747 for the best simple rule. Gain +0.047 (95% range +0.037 to +0.056), bigger than luck.
- The gain is small in practice: contacting the 20% least likely to return reaches 30% of real lapsers with the model and 28% with the "most orders" rule.
- Calibration: the raw percentages are off by 0.080 on average (model is too pessimistic; exam base rate 43.4%, development 37.8%). **My recalibration made it worse** (0.162), because it learned the development base rate. I kept the raw probabilities and show both.
- Inside the model: total spend dominates (shuffling it costs 0.359 AUC), then product lines and average order value. SHAP and partial dependence agree on spend (predicted chance rises from 4% to 92% across the spend range).
- Watch out: the partial dependence curves for 'number of orders' and 'average order value' slope DOWN, which contradicts the plain bins in notebook 01 (more orders, more return). Cause: logistic regression splits credit between spend, orders and order value, which move together (spend = orders x order value). Read those two curves as 'given the same total spend', never alone. Spend itself rises steeply, as expected.
- Hardest group to rank: middle spenders (AUC 0.637). Easiest: overseas customers (0.822). The 12 worst misses are all customers given a low chance who then returned.

## Kaggle failures and guards
1. **Batch session limit.** `kaggle kernels push` on the main account failed with "Maximum batch CPU session count of 5 reached" (other projects were running). Guard: push to the second account (`srijanup`) and check slots before pushing.
2. **Parquet write failed** ("Expected bytes, got a 'int' object", column Description). Guard: `get_data.py` casts Invoice, StockCode, Description and Country to string before writing.
3. **nbconvert printed its help text and the notebook did not run.** The runner changed into `notebooks/` and then passed `notebooks/X.ipynb`. Guard: pass the bare file name when the working directory is notebooks/.
4. Mac only: python urllib SSL fails, so `get_data.py` downloads with curl. The xlsx-to-parquet conversion takes about 100 seconds on Kaggle.

## Limits to say out loud
- One exam window (Sep to Dec 2011, includes the Christmas run-up). It says nothing about January or July.
- Guest checkouts (22.8% of rows) are excluded. Nothing here applies to them.
- The 2010-12 sheet overlap was resolved by keeping the earlier sheet's copy.
- Smoke runs on the Mac use a 131-customer sample, so their numbers are noise; only the full run is reported.

## Things to say in an interview
- I wrote guesses before looking, and two of them were wrong (Saturday orders, the size of the leakage gap).
- The CLV formula lost to the naive rule, and my recalibration made calibration worse. I kept both results and the simpler choices.
- The headline gain over a "most orders" rule is statistically real and small in business terms.

## Run times (full data, Mac)
Seconds per notebook, read from the write times of the executed notebooks: 00 not separable (it includes the one-off data load), 01 = 23, 02 = 225, 03 = 15. Notebook 02 is the speed-up candidate against the 60 second target (16 monthly cutoffs, several model families, a 16-setting tuning grid and the learning curve).

## Figure problems
- The six figures that had layout problems (17, 32, 33, 40, 51, 52) now read cleanly. Figure 17 keeps its long tail on purpose (it shows why part 1 takes logs).
- Figure 37 (`training_window`): the saved caption says "More history helps" although the three choices differ by only 0.002 AUC, far below the fold-to-fold spread. The notebook now says there is no clear difference when the gap is under 0.005. Code fixed, awaiting rerun; until then the saved caption for figure 37 still carries the old sentence.
