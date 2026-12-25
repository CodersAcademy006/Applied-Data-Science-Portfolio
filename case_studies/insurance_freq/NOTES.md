# Notes: insurance claim frequency

## What went wrong along the way
- OpenML download failed on the Mac with a certificate error (the python.org build has no certificate bundle). Pointing `SSL_CERT_FILE` at `/etc/ssl/cert.pem` fixed it. `get_data.py` says so.
- First version of the Gini function put policies with identical predicted rates in file order. The file is not random in order, so a flat prediction scored a Gini of -0.3 on the exam. Rates that are exactly equal now form one block (`lorenz` in `src/models.py`), a flat prediction scores exactly 0, and a test covers it.
- Two captions in notebook 2 had claims written by hand ("the correct model follows the black line"). The exposure result turned out the other way round, so both are now computed from the numbers.
- Hypothesis H1 first used a loose test (old drivers above 90% of the middle group) and read "right". The verdict now needs old drivers above the middle group, and it reads "wrong".
- Stale keys: `results.json` keeps old keys when a notebook is renamed or changed. The final run started from an empty `reports/` folder.

## Findings
- 678,013 policies, 0.100 claims per insured year, 94.9% with no claim. 38% of rows repeat another row's feature values.
- Short policies claim far more per year: 1.06 under 0.05 years against 0.10 overall (15.5 times between exposure bands). New cars (age 0) claim at 0.315 per year against about 0.09 for ages 1 to 4, and 56% of new-car rows are short policies (against 28% to 35% for other ages). Inside full-year policies new cars still run at 0.19 against 0.083 for older cars; inside short policies 0.89 against 0.21. So both effects are there on their own and they stack. The file gives no reason. One guess: a claim often ends the policy, and a new car is more likely to be bought mid-term. I did not test it.
- Exposure shortcuts (15% sample, 3 folds, same boosted model): S5 (exposure as a column) 9.26% skill, S3 6.12%, S1 6.07%, S0 textbook 5.10%, S2 -4.83%, S4 -86.9%. S1, S3 and S5 beat the textbook because the textbook assumes claims in proportion to insured time, which the data contradicts. S5 cannot be used for a price (exposure is unknown at quote time), and S1 and S3 give a count per policy without a rate per year, which is what a price needs. So the price war uses S0.
- Twin rows: splitting them across train and test lifts the skill of a flexible boosted model from 2.37% to 6.81%.
- Exam (135,403 policies, 7,329 claims): boosted 7.72% (7.17 to 8.23), Poisson with two terms 5.24% (4.73 to 5.61), bonus-malus tiers 1.95%. Gini 0.325, 0.286, 0.154. Both models predict 97.7% of the actual claim total, a 2.3% shortfall (consistent with the textbook assumption under-predicting short policies).
- Tuning grid span 6.0 points on the sample against a fold spread of 0.47, so the settings mattered (16 leaves and 50 rounds won; the corner of the grid with small leaves and many rounds overfits badly, 2.4% against 6.8%).
- Price war (assumed): flat insurer -1.69 million, Poisson insurer -53 thousand, boosted insurer +330 thousand. Boosted beats Poisson at all six price sensitivities. At a 20% load the Poisson insurer breaks even; at 0% the boosted insurer already does. The flat insurer never breaks even in the load grid.
- Importance: shuffling ranks bonus-malus, car age, brand; partial dependence range ranks bonus-malus, car age, driver age. Brand is high on shuffling but low on range, so it may mostly separate models through interactions.
- In the 15% sample the column ablation of the Poisson model puts car age first (2.77 points), then bonus-malus (1.56). One-column Gini puts bonus-malus first. Both are right: car age adds a lot once short and new-car policies are in play.

## Checks run
- 4 notebooks run on the Mac, no failed cell; figure edge scan flags none; phrase scan clean; 5 tests pass; smoke runs on 40,000 rows.
- Figures opened by me: see the PR text.

## Checks not run
- No second machine, no Kaggle run.
- No time-ordered split (the file has no dates).
- The price war uses one price-sensitivity rule; no loyalty or switching cost.
- Not every figure was opened.

## Run time
Mac, one thread: notebook 0 3 s, notebook 1 7 s, notebook 2 30 s, notebook 3 18 s. All four are under the 60 s target.
