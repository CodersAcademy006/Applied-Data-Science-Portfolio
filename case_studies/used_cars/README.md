# Used cars: what is a fair asking price, and how sure can we be?

**Data source:** [Kaggle, austinreese/craigslist-carstrucks-data](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)

295,451 Craigslist car and truck listings posted in the US between 2026-09-30 and 2026-11-03 (the copy of the Kaggle dataset `austinreese/craigslist-carstrucks-data` attached to the run, CC0). The study predicts the asking price of a listing, gives a price range with a checked coverage, and looks at which states and regions list cheaper or dearer than the model expects.

**Status: the full Kaggle run passed every stage (1,004 seconds in total) on the corrected dates (cars aged from the posting year 2026, model years up to 2027). Every number below comes from `reports/results.json`. A few small plot fixes in the notebook source wait for one more run; see NOTES.md.**

## How this study is different from the others
* **Junk hunt.** Fake prices ($0, $1, $123456789), impossible mileages and years are found by named rules, counted, and their effect is measured (notebook 01).
* **Depreciation story.** Value lost per year and per 10,000 miles, by brand and body type, before any model (notebook 02).
* **Plain loss against robust loss**, with and without the junk rows in training (notebook 02).
* **Price ranges.** Quantile models and split-conformal ranges, with coverage checked by price band and car age (notebook 03).
* **Maps.** Error and over- or under-pricing by state and region, with a shuffle test for luck (notebook 03).

## Results in plain words
- Raw listings: 295,451. After removing junk and reposts: 190,376 (29.15% of raw rows repeat another row; reposts are the biggest single cut at 79,907 rows).
- Share of raw listings with a junk price: 4.52%. With a junk mileage: 0.44%. The raw average price is a meaningless 3.4e18 dollars; the clean median is $11,999.
- A car loses about 11.33% of its price per year (steady-percent fit, ages 1 to 15). The model's own curve, with brand and mileage held fixed, gives 6.82%.
- Final exam (newest 15% of listings, cars unseen, opened once): typical miss 16.9% (95% range 16.6% to 17.1%) against 32.3% for the best simple rule (brand + model + age band). The average miss is $3,648 against $6,417. The exam holds 28,557 listings. 56.6% of exam listings land within 20% of the ask, against 33.5% for the rule. The paired gain over the rule is 14.9 to 16.0 points of typical miss.
- Splitting at random gives a typical miss of 17.5% and keeping each car on one side gives 17.7%, so reposts flatter the model by only a small amount here.
- 90% price range: quantile models cover 82.7%, split-conformal covers 88.5% (both promised 90%).
- Do regions differ by more than luck? p-value 0.002 (shuffle test), so yes.
- What the model leans on: permutation importance ranks age, then mileage, then brand; SHAP ranks age, then mileage, then body type. The two rankings agree at 0.98.

## Files
| Path | What |
|---|---|
| `notebooks/00_listing_autopsy` | read raw listings: blanks, placeholder prices, heaping, reposts, messy model names |
| `notebooks/01_junk_hunt` | named junk rules, guesses written first with computed verdicts, cleaning log, clean-data EDA |
| `notebooks/02_depreciation_and_models` | depreciation curves, dumb rules, car-grouped CV, plain vs robust loss, model families, experiments, ablation, tuning, learning curve |
| `notebooks/03_exam_ranges_and_maps` | exam, bootstrap, bias, ranges and coverage, subgroup errors, state maps, region luck test, mistakes, permutation + SHAP, partial dependence |
| `src/` | data rules, features, models, notebook helpers, made-up table generator |
| `tests/test_smoke.py` | junk rules, date parser, pipeline on the sample |
| `get_data.py` | reads the Kaggle csv, caches parquet and a 15,000-row real sample |
| `kaggle/` | runner for the full run (private Kaggle kernel) |
| `reports/` | figures, `captions.json`, `results.json`, `report.html`, `report.pdf` (after the run) |

## How the test is set up
The newest 15% of cleaned listings by posting time are the exam. Any car that also appears in the exam (same VIN, or same make, model, year and mileage group) is removed from the development listings. Inside development, cross-validation keeps every car on one side of each split, because the same car is often posted several times.

## Limits
* Asking prices are what sellers typed. No sale price is in the file.
* All listings fall in about five weeks (2026-09-30 to 2026-11-03), so the file says nothing about price changes over time. The exam is the last few days of that window.
* Region and state gaps describe listings. They do not prove a bargain.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
