# Why the same hospital procedure is billed so differently: procedure, state, or the hospital's own habit?

Two hospitals treat the same kind of patient for the same procedure group (a DRG) and one bills far more than the other. This study uses the US Medicare inpatient file for fiscal year 2011 (OpenML 42130, `medical_charges`, public domain CC0): 163,065 rows, one per hospital and DRG, 3,337 hospitals, 100 DRGs, three money columns (what the hospital billed, what was paid in total, what Medicare paid). It asks where the gap in billed price comes from and how quickly a new hospital's pricing habit can be learned.

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different here
The usual public work on this file draws bar charts of the priciest DRGs and states, maps the average charge by state, or fits one regression of charge on DRG and state. This study is built around one idea instead: **a hospital has a billing habit, and the habit can be measured, tested on hospitals the model has never seen, and learned from a handful of prices.**
1. **A four-way split of the price gap** into procedure, state, region inside the state and hospital, done with two methods (a ladder of fixed-effect fits and a mixed model) for the billed price, the paid price and the markup.
2. **A hospital-held-out exam.** 20% of hospitals (667) were sealed before any plot was drawn. Every score uses whole hospitals that were never part of training, because random row cuts let a model recognise a hospital it has already seen (measured in notebook 2).
3. **A learning curve for a new hospital.** The model is shown k of a hospital's DRG prices (k = 0 means it only knows where the hospital is) and has to guess its hidden DRG prices. The curve of error against k says how many prices must be seen before a hospital's habit is known.
4. **What the habit means in money.** The billed price gap between the lowest and highest habit tenth is a factor of 5.3, while total paid differs by a factor of 1.03 and Medicare paid by 1.00. List prices vary a lot and payments hardly move with them.

## Data and splits
Columns used: DRG, hospital id, name, address, state, zip, referral region, discharges, average billed, average total paid, average Medicare paid. CMS hides a hospital-DRG pair with 10 or fewer discharges, so small hospitals report fewer DRGs (median 48 of 100). The split is by hospital: 2,670 development hospitals, 667 exam hospitals (32,178 exam rows). All DRG averages, model settings and plots come from development hospitals only. The exam was opened once, in notebook 3 (`reports/EXAM_OPENED.txt`).

The score for a model is how well it guesses a hidden cell. For each hospital a fixed 30% of its DRG cells are hidden (9,652 cells on the exam). Skill is the gain of the model over the rule "guess the average bill of that DRG", measured on the same cells. Ranges come from resampling whole hospitals.

## Results
Numbers come from the latest full run on the Mac (`reports/results.json`).

- **Who explains the price gap.** For the billed price, the mixed model gives procedure 47%, state 19%, region inside the state 6%, hospital 22% and row noise 6% of the variance. The ladder method gives 54%, 20%, 7%, 13% and 6%. For what is paid, the procedure alone explains 86%. For the markup (billed over paid) the procedure explains 3% and the state and hospital explain most of the rest. On the sealed exam hospitals the mixed model gives the same picture: procedure 46%, state 21%, region 6%, hospital 20%, noise 6%.
- **Hospitals bill with one habit.** Splitting a hospital's DRGs into two random halves, the habit measured on one half correlates 0.99 with the other half. The habit on procedures correlates 0.93 with the habit on medical stays. Neighbours resemble each other: 49% of the spread in hospital habit sits between referral regions (range 41% to 54%). A hospital at the 90th percentile bills 3.4 times what one at the 10th percentile bills for the same DRG mix.
- **Hypotheses.** Of 9 written before testing, 7 held and 2 failed. Wrong: expensive DRGs do not carry smaller markups (slope 0.00, correlation 0.01), and bigger hospitals do not bill lower (correlation +0.29, so if anything higher).
- **Careless splitting flatters the score.** The same boosted-tree model scores R squared 0.82 with random row cuts against 0.78 with whole hospitals held out (small model), and 0.83 against 0.77 for a more flexible model. The flexible model is flattered more.
- **Simple rules first (exam, no price of the new hospital shown).** Skill over the DRG average rule: DRG + state 43.4%, DRG + region 49.9%, neighbour habit 50.1% (range 43.9% to 55.9%), neighbour habit plus what Medicare pays and hospital size 56.2%, boosted trees on rows with what is paid 57.1% (range 51.5% to 62.3%). The typical miss on a hidden bill drops from a factor of 1.66 (DRG average) to 1.43 (neighbour habit) with no price shown. The order of the rungs on the development folds and on the exam agrees (rank correlation 1.00); the biggest gap between the two is 7.5 skill points.
- **How many prices must be seen (exam).** Skill over the DRG average rule: 50% at k = 0, 82% at k = 3, 85% at k = 12, 86% at k = 30 (range at k = 12: 83% to 86%). Two prices get a new hospital to 90% of what 30 prices give on the development folds. The typical miss goes from a factor of 1.43 at k = 0 to 1.22 at k = 12. With the payment-aware start the curve begins at 56%.
- **Finding the high billers.** With no price shown, 69% of the true top fifth of billers land in the model's predicted top fifth (guessing gives 20%); with 5 prices shown, 92%.
- **Calibration.** The slope of true on predicted is 1.03 with no price shown and 1.01 with five shown (1.00 is perfect).
- **Where it fails.** Error is largest for hospitals whose habit is extreme and in a few states: on the exam the miss with no price shown runs from 0.24 in Iowa to 0.63 in Alabama (states with 8 or more exam hospitals), and in Alabama the model is worse than the DRG average rule.
- **Maryland.** 99.9% of Maryland rows are billed within 12% of what is paid (markup about 1.06). Maryland sets hospital rates by law (an outside fact I did not test with this file). Dropping Maryland, the state still adds 40% of what the DRG leaves unexplained (43% with it).
- **Money meaning.** Billed amounts are list prices. On the exam hospitals 29% of all billed dollars sit above what a median-habit hospital would bill for the same DRGs and patients (net change if everyone billed at the median habit: -22%). From the lowest to the highest habit tenth, billed prices rise by a factor of 5.3 while total paid rises by 1.03 and Medicare paid by 1.00.
- **Two ways to look inside the boosted trees.** Shuffling columns and SHAP agree on the ranking (rank agreement 0.93): state, what is paid and the DRG come first.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | rows, money columns, hospital by DRG table shape, DRG families, source and limits |
| `notebooks/01_audit_and_eda` | audit (impossible rows, outliers, the Maryland line, noise by volume), 9 guesses with computed verdicts |
| `notebooks/02_baselines_and_experiments` | the random-cut mistake, ladder of rules, tuning, learning curve in k, family transfer, two variance methods |
| `notebooks/03_exam_and_interpretation` | sealed exam, calibration, errors by group, two importance methods, money meaning, scorecard |
| `src/` | `data.py` (load, DRG tags, hospital-level split), `models.py` (habit model, shrinking, scoring, bootstrap, mixed model), `pipeline.py`, `nbutil.py` |
| `tests/` | 7 tests of the habit model and scoring code |
| `reports/` | 69 figures, `captions.json`, `results.json`, `report.html`, `report.pdf`, `environment.json`, `EXAM_OPENED.txt` |

## Run it
```
python get_data.py            # downloads the file from OpenML once (on a Mac, set SSL_CERT_FILE=/etc/ssl/cert.pem if certificates fail)
# execute notebooks 00 to 03 in order, then
python build_report.py
```
A smoke run on 600 sampled hospitals: `./smoke.sh 00_what_we_have` and so on.

## Limits
- One year (fiscal 2011), Medicare fee-for-service patients only, and only the 100 most common DRGs. Nothing here speaks for private insurance prices.
- No hospital facts such as teaching status, ownership or bed count, so the study measures who bills high and cannot fully explain why.
- Billed amounts are list prices. The money numbers in notebook 3 compare list prices and do not say who lost or earned money.
- DRG families (heart, lungs and so on) are my own rough tagging from the words in the DRG name.
- Notebook 2 runs about a minute because of the mixed models and the tuning grids; the others run in under 20 seconds.
