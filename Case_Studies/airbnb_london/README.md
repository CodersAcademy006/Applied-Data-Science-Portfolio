# Inside Airbnb London: price, busy nights and fairness across areas

**Data source:** [Inside Airbnb, London](https://insideairbnb.com/get-the-data/)

Issue #20. One scrape of London listings, calendar and reviews from [insideairbnb.com](https://insideairbnb.com/get-the-data/). Licence CC BY 4.0, credit Inside Airbnb. Scrape date in the file urls: 2026-09-17 (`data/meta.json` records it).

## What is different here
Most public Inside Airbnb notebooks cut the listings at random, fit a forest and quote one R-squared. A random cut lets the model see the same host and the same borough on both sides, so the score hides how it prices a home in an area it has not met. Here the whole study is built around a different question: **how does the model do in a borough it has never seen, and is it equally fair to every borough?** The same model is scored under four cuts (random, whole hosts, map tiles, whole boroughs), the sealed exam is seven whole boroughs with a host-disjoint rule, and every borough gets its own bias and typical miss, with a test of whether pricey areas are treated differently.

## The questions
1. What sets the nightly price of a London listing, and how well can a model price a listing in a part of London it has never seen?
2. How busy are the homes? The calendar shows unavailable nights (booked or blocked by the host), so "busy" is a proxy.
3. Do the words in guest reviews say something the columns do not?
4. Is the price model fair to every area? Does it over-price some boroughs and under-price others?

## How the study is set up (and why)
* **Whole boroughs are held out.** A price helper meets new areas and new hosts, so every honest score here cuts the data by borough. Notebook 2 shows how much random folds flatter the model (about 0.04 of R-squared here, see Results).
* **Sealed exam.** About 15% of listings, in whole boroughs chosen by a seeded shuffle before any chart, are never touched until notebook 3. Exam rows whose host also has a dev listing are removed so no host sits on both sides.
* **Leakage checks.** Host twins, a borough average computed over all rows, and the revenue column that equals price times nights (checked in notebook 0, tried in notebook 2).
* **Price exists only for bookable homes.** Listings with no bookable night in the next 365 days show no price. The price model describes bookable homes.
* **Fairness.** Per borough typical miss and bias, a tilt test against borough price level, a Kruskal-Wallis test, and a simple recalibration tested on the exam.

## Files
| path | what |
|---|---|
| `get_data.py` | curl download, streams calendar and reviews into small tables (`--sample` takes only the first MB of each file) |
| `src/data.py` `features.py` `models.py` `geo.py` `text.py` | cleaning with logged rules, features and splits, models and bootstrap, plain matplotlib maps, review word lists |
| `notebooks/00_what_we_have.py` | raw rows, empty columns, why price is empty, the revenue leak, calendar and review peek |
| `notebooks/01_audit_and_eda.py` | cleaning log, maps, price and occupancy economics, review text signals, 12 written hypotheses with computed verdicts |
| `notebooks/02_models_on_training_data.py` | baselines, four fold schemes, leakage checks, feature ladder, tuning, ablation, text experiment, occupancy model |
| `notebooks/03_sealed_exam_fairness_interpretation.py` | exam once, bootstrap over hosts, error analysis, fairness, permutation + SHAP, partial dependence, occupancy exam |
| `build_report.py` | `reports/report.html` and `report.pdf` from the saved figures |
| `smoke.py` | smoke every notebook on the real sample, one at a time, collecting all failures |
| `kaggle/` | private CPU kernel runner (smokes everything first, then the full run) |

Raw data is never committed (`data/` is ignored).

## Results
Numbers come from `reports/results.json` (81 figures, every caption computed from the numbers). Run locally on a Mac, one thread, on the full 2026-09-17 London files (91,954 listings, 33.6 million calendar rows, 2.3 million reviews).
- **Final exam:** 6,836 priced listings in 7 whole boroughs the model never saw (Barking and Dagenham, Camden, Enfield, Greenwich, Hammersmith and Fulham, Hillingdon, Redbridge). R-squared 0.72 (95% range 0.70 to 0.74, redrawing whole hosts), typical miss 20.2%, average miss 56 pounds. Best simple rule on the exam: median by room type, R-squared 0.41 and typical miss 35%.
- **How much random folds flatter the score:** R-squared 0.77 with random rows, 0.75 with whole hosts, 0.71 with map tiles, 0.73 with whole boroughs. The inflation from random rows is 0.04, smaller than many people expect.
- **Leaks:** the revenue column is price times estimated nights (99.9% of listings), and letting it in lifts R-squared from 0.72 to 0.98. A borough average computed over all rows adds 0.01. Prices inside one host vary much less (0.29) than across all listings (0.76).
- **Fairness by area:** average bias runs from -11% (City of London) to +18% (Ealing), a spread of 29 points; 19 boroughs are over-priced and 6 under-priced. Pricier boroughs are under-priced more (rank correlation -0.47). A straight-line recalibration shrinks the exam bias gap only from 13% to 12%.
- **Review text:** adding review words to the price model moves R-squared from 0.780 to 0.784, which is inside the noise.
- **Busy nights (proxy):** on exam boroughs the occupancy model scores R-squared 0.15 against -0.21 for the "same as the next 90 days" rule. Listing facts alone give 0.05; the near-term calendar adds most of the rest.
- **Hypotheses:** 10 of 12 supported; H6 (no review in the last year means dormant) and H10 (borough explains more than room type) were rejected.
- **Two importance methods agree:** permutation and SHAP rank correlation 0.84, with the same top 5 columns.

## Limits (written before the run)
* One calendar snapshot: no validation over time, only over places.
* Unavailable nights mix bookings and host blocks. The estimated occupancy column is built from review counts, so it cannot check an occupancy model.
* Review word lists match English words only; the English share varies by borough.
* Calendar prices are absent in this scrape, so no price seasonality.
* Fairness is measured by area only; there is no income or demographic data in the files.
* Review text barely helps the price model, and the occupancy model explains little without the calendar's own near-term nights.
* Notebook 02 experiments use 30% of the development listings (15% for tuning) and 200 bootstrap redraws so each notebook stays under a minute on the Mac. The exam uses all exam listings.
* The final model could be a little better with more tuning; the grid has only 8 settings.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
