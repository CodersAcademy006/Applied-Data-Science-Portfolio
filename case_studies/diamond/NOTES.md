# Diamond project: working notes

Plain notes in the order I found things. The notebooks have the evidence; this file is the short version.

## Before touching any model (notebook 00)
- The old notebook had 25 code cells and only 5 kept a result, so nothing was visible on GitHub.
- It used `LabelEncoder`, which numbers grades alphabetically (Fair 0, Good 1, Ideal 2, Premium 3, Very Good 4). Ideal is the best cut and got the middle number.
- Re-running the old recipe gave Random Forest R2 0.981 with error $547 and XGBoost 0.980 with $555. The README's numbers for those two are right. Linear, decision tree and KNN rows in the README were off by up to about $200.
- Reading raw rows showed: stones priced at $326 to $18,823 only (a price cap), y = 58.9 and 31.8 mm (typos), 20 rows with a size of 0 (missing data written as zero), 146 exact copies, and weights piled on round values (0.30, 0.31, 1.00, 1.01).

## Audit and exploring (notebook 01)
- Cleaning removes 168 rows (20 zero size, 3 impossible size, 145 duplicates).
- The plain average price says Ideal is the cheapest cut. Weight is the reason: Fair stones average 1.04 carat and Ideal stones 0.70. With weight, colour and clarity held fixed, Ideal costs about 18% more than Fair.
- The cut premium is not the same at every size: clear for 1 to 3 carat, flat below 1 carat, reversed over 3 carat (few stones there).
- Round weights carry a price premium (about 24% at 0.5 ct, 12% at 1.0 ct, 8% at 2.0 ct). My first guess, a clean jump from 0.99 to 1.00, was wrong. The visible jump sits between 0.98 and 0.99, based on only 31 and 23 stones.
- Price works in percent steps: one weight column explains 93% of the variation in log price, and the spread of price grows about 21 times from light to heavy stones while the spread of log price stays flat.
- Weight and volume (x * y * z) have correlation 0.999, so x, y, z add almost nothing once weight is in.

## Models (notebook 02)
- Training uses 80% of the clean rows with 5-fold cross-validation. The other 20% is the final exam, opened once in notebook 03.
- Baselines first (median guess, line on weight), then Random Forest, HistGradBoost and LightGBM on log price.
- Side experiments: one change at a time from the old recipe to the new one, how much the duplicates leak, log price against dollars, which feature groups matter, a small tuning grid, and a learning curve.

## Evaluation (notebook 03)
- Final exam, comparison with the old recipe on the same rows, mistakes by price, weight and grade, worst 12 misses, an 80% price range check, and three views of what the model learned (shuffle test, SHAP, partial dependence).

## Things to say in an interview
- I read the old project and checked its claims before building anything. The headline numbers held up, and a few other rows did not.
- The "Ideal is cheapest" result is a hidden third factor (weight). I checked it three ways.
- One of my own guesses (the jump at 1.00) was wrong. The chart showed it and I changed the text.
