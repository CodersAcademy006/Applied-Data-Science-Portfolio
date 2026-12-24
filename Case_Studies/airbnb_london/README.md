# Inside Airbnb London: price, busy nights and fairness across areas

Issue #20. One scrape of London listings, calendar and reviews from [insideairbnb.com](https://insideairbnb.com/get-the-data/). Licence CC BY 4.0, credit Inside Airbnb. Scrape date in the file urls: 2026-09-17 (`data/meta.json` records it).

## The questions
1. What sets the nightly price of a London listing, and how well can a model price a listing in a part of London it has never seen?
2. How busy are the homes? The calendar shows unavailable nights (booked or blocked by the host), so "busy" is a proxy.
3. Do the words in guest reviews say something the columns do not?
4. Is the price model fair to every area? Does it over-price some boroughs and under-price others?

## How the study is set up (and why)
* **Whole boroughs are held out.** A price helper meets new areas and new hosts, so every honest score here cuts the data by borough. Notebook 2 shows how much random folds flatter the model (TODO-after-run: number).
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
TODO-after-run: copy the headline table from `reports/results.json` (exam R-squared with range, typical miss, best simple rule, borough bias spread, occupancy R-squared against persistence, hypotheses supported).

## Limits (written before the run)
* One calendar snapshot: no validation over time, only over places.
* Unavailable nights mix bookings and host blocks. The estimated occupancy column is built from review counts, so it cannot check an occupancy model.
* Review word lists match English words only; the English share varies by borough.
* Calendar prices are absent in this scrape, so no price seasonality.
* Fairness is measured by area only; there is no income or demographic data in the files.
* TODO-after-run: add what did not work.
