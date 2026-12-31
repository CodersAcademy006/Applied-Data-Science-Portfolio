# Notes: Penn World Table 11.0

## What went wrong along the way
- The first download link I tried (datafile 554022) was the national accounts file, which has 21 columns and no capital, human capital or productivity. The main file is datafile 554105 (51 columns). `get_data.py` asserts the shape (13,690 rows, 51 columns, 185 countries) so the wrong file fails at once.
- `certifi` is not installed in the venv, so `get_data.py` points at the Mac certificate file `/etc/ssl/cert.pem`.
- The first ridge model blew up on one fold (skill of -35 to -190) because one odd feature value (price levels, capital per output) dominated a straight line. A step that squeezes each feature into its 1st to 99th percentile range (learned on training rows) fixed it.
- The nearest-twin check crashed for a country with a single development row; such rows now count as "no training neighbour".
- `matplotlib` here no longer accepts `labels=` in `boxplot`; the code uses `tick_labels=`.
- Beta-era figure titles overlapped and the split diagram label ran off the page; edge.py did not flag them, I found them by opening the figures.
- A helper script in the shared /tmp folder was overwritten by another job during the run; the run scripts for this study live in the job folder.

## Findings
- 13,690 country-years, 185 countries; 10,276 forecasting rows (origin 1955 to 2018 with a 5-year target).
- Convergence: no unconditional convergence 1960 to 1990 (slope +0.0017, range -0.0026 to +0.0052), clear convergence 1990 to 2019 (-0.0065) and 2000 to 2023 (-0.0077). With controls (investment, human capital, population growth) the slope is -0.54 against +0.13 without in 1960 to 1989 and -1.55 against -0.32 in 1990 to 2008.
- Clubs 1990 to 2019: 113 of 182 converging, 44 stuck, 25 diverging.
- The 1960 to 1990 column of the group table is partly built in because groups are cut by 1990 income.
- Target links: 5-year growth of neighbouring origins correlates 0.80, at 5 years apart 0.19, at 10 years 0.02. Past growth and next growth correlate 0.19.
- Audit: boosted skill +19.4% (random rows), +4.7% (4-year buffer), +8.6% (held-out countries), -1.7% (forward). The buffer dial shows +19.4, +13.7 (1 year), +4.7 (4 years), -7.4 (8 years).
- Tuning: random rows pick the deepest, smallest-leaf trees (depth 8, leaf 10, 40.1% skill under random rows); held-out countries pick depth 5, leaf 150 (9.8%). The deep pick falls to -10.3% forward in time.
- Final model rule (fixed before the exam): higher mean of held-out-country and forward-in-time skill; ridge won (6.6 against 3.4).
- Exam: all models lose to or tie with the plain mean. Beta line +0.4%, ridge -6.5%, boosted -12.8%. The cause is a level shift (exam growth 1.3% a year against 2.2% in development) plus a few collapses.
- Of the six exam guesses, 4 held. Wrong: E4 (hidden countries did better than seen ones, because the worst miss, Venezuela, is a seen country) and E5 (intervals covered more than 80%, not less).
- Venezuela exam years checked against `data/pwt.parquet`. Exam origins are 2014 to 2018 (windows end 2019 to 2023), as intended. Average yearly log growth per person on `rgdpo` for origins 2014 to 2018: -0.64, -0.66, -0.53, -0.21, -0.35. On `rgdpna`: -0.18, -0.24, -0.20, -0.15, -0.10. PWT flags 2015 to 2023 as `i_outlier = Outlier` and the exchange rate as estimated from 2014, so the output-side size of the collapse is shaky.
- Of the six validation guesses, 4 held. Wrong: G2 (the buffer got within 0.03 of the held-out-country score; it ended 3.9 points below) and G5 (predicting growth relative to the year average gave lower skill, not higher; the two skills have different baselines, so I read this as inconclusive).
- Two importance methods agree only moderately (rank correlation +0.55 ridge, +0.40 boosted).

## Checks run
- 4 notebooks run on the Mac (one thread), no failed cell; figure edge scan flags none; phrase scan clean; 6 tests pass.
- I opened 19 figures myself, found overlapping titles and labels in three, and fixed them.

## Checks not run
- No second machine, no Kaggle run.
- No longer-horizon (10-year) or monthly variant.
- Not every figure was opened.
