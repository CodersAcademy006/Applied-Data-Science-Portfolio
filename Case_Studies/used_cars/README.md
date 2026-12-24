# Used cars: what is a fair asking price, and how sure can we be?

About 427,000 Craigslist car and truck listings posted in the US in spring 2021 (Kaggle dataset `austinreese/craigslist-carstrucks-data`, CC0). The study predicts the asking price of a listing, gives a price range with a checked coverage, and looks at which states and regions list cheaper or dearer than the model expects.

**Status: code written and tested on a small made-up table. The full run on Kaggle has not happened yet, so every result below is a placeholder.** Numbers get filled in from `reports/results.json` after the run.

## How this study is different from the others
* **Junk hunt.** Fake prices ($0, $1, $123456789), impossible mileages and years are found by named rules, counted, and their effect is measured (notebook 01).
* **Depreciation story.** Value lost per year and per 10,000 miles, by brand and body type, before any model (notebook 02).
* **Plain loss against robust loss**, with and without the junk rows in training (notebook 02).
* **Price ranges.** Quantile models and split-conformal ranges, with coverage checked by price band and car age (notebook 03).
* **Maps.** Error and over- or under-pricing by state and region, with a shuffle test for luck (notebook 03).

## Results in plain words
- Raw listings: TODO-after-run. After removing junk and reposts: TODO-after-run.
- Share of raw listings with a junk price: TODO-after-run. With a junk mileage: TODO-after-run.
- A car loses about TODO-after-run % of its price per year (steady-percent fit).
- Final exam (newest 15% of listings, cars unseen, opened once): typical miss TODO-after-run (95% range TODO-after-run) against TODO-after-run for the best simple rule.
- 90% price range: quantile models cover TODO-after-run, split-conformal covers TODO-after-run.
- Do regions differ by more than luck? p-value TODO-after-run.
- What the model leans on (permutation importance and SHAP): TODO-after-run.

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
* All listings fall in about one month, so the file says nothing about price changes over time.
* Region and state gaps describe listings. They do not prove a bargain.
