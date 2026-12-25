# Notes: Used Cars

Plain notes from the second full Kaggle run, made after the date fix (every stage passed, 1,004 seconds in total). Numbers come from `reports/results.json` and the figure captions.

## Findings
* The file has 295,451 listings posted between 2026-09-30 and 2026-11-03. After the junk rules and repost removal 190,376 stay. 29.15% of raw rows repeat another row, and reposts are the biggest single cleaning cut (79,907 rows).
* Junk prices hit 4.52% of raw listings (the biggest group is a price of $0, 10,288 listings) and junk mileages 0.44%. One huge fake price makes the raw average 3.4e18 dollars, while the median only moves from $12,500 to $11,999 after cleaning.
* A car loses about 11.33% of its price per year in the steady-percent fit (ages 1 to 15). The model's own partial dependence curve gives 6.82%. The two differ by more than 3 points; the likely reason is that raw medians mix brand and mileage into age while the model holds those fixed.
* Dumb rules first: the best rule (brand + model + age band) misses by a typical 30.1% in cross-validation and 32.3% on the exam.
* A random split gives a typical miss of 17.4% and a car-grouped split 17.6%. The gap is 0.2 points, so reposts flatter the model only a little here.
* The final model is gradient boosting with absolute-error loss. Typical miss: 16.3% in cross-validation (fold spread 0.12 points), 16.9% on the exam (95% range 16.6% to 17.1%), 56.3% of listings within 20%. The rule gets 33.6% within 20%. The paired gain over the rule is 14.9 to 16.0 points, with the model ahead in every redraw. Tuned settings beat the defaults.
* Price ranges: asked for 90%, the quantile models cover 82.9% and split-conformal 88.1%. Conformal is closer to its promise. Asked for 50%, the quantile models cover 43.9%. Coverage drops to about 70% in the cheapest price band for both methods.
* Regions differ by more than luck (shuffle test p-value 0.002). Importance: age first by both permutation and SHAP; the third column differs (brand by permutation, body type by SHAP); agreement 0.975.

## Decisions
* Exam = newest 15% of cleaned listings by posting time (starts 2026-10-30), with any car that also appears in the exam removed from development. Folds keep each car on one side.
* Junk rules: price outside 500 to 150,000, repeated or ladder digits, odometer above 500,000 or 0 miles on a car older than 3 years, year before 1990 or after the posting year plus one. Collector cars and anything above $150,000 are dropped on purpose.
* Robust (absolute-error) loss won in the junk experiment, so it is the final loss.
* Car age is the posting year (read from the file) minus the model year, never below 0.

## Review of the rerun
* Dates and age bands look right now: posting dates run 2026-09-30 to 2026-11-03 (figure 4), model years reach 2027 and are kept, age bands start at 0 (figures 23, 24, 50), no listing counts as age below 0 except in two spots listed below.
* Fixed and confirmed in the new figures: 2 (labels and left panel), 10 (labels), 17 (no giant swing, log axis), 22 (no "+nan%"), 33 (caption now explains why robust loss recovers more than the damage), 45 (labels).
* Caption bug check: figures 17, 22, 33 and 45 captions now read correctly against the numbers.

## Plot fixes checked in the local rerun
* Figures 47 and 65 (age bands from 0, no age of -1, legend clear), 48 (y label inside the image) and 53 (Alaska and Hawaii left off, no dots on top of Oregon and Arizona) were opened and read against their captions. Figures 4, 54 and 64 were fixed in the same change; 4 and 54 were not opened again.
* Figure 25: the legend title sits close to the lines. Cosmetic, left as is.
* Fix found in this round: the model had crashed on the empty `size` column under scikit-learn 1.9.1 (see failures below). The local run on the Mac (scikit-learn 1.9.1, see reports/environment.json) is the source of every number in the README; a few moved slightly against the Kaggle run (for example 56.6% within 20%, up from 56.3%).

## Failures and guards
* The attached file stores price, year and odometer partly as text, so `load_raw` turns them into plain float64 with `errors="coerce"` (bad text becomes missing). Without that, medians and plots met pandas missing values. Strings columns are cast to the string dtype in `get_data.py`.
* An earlier Kaggle run stopped at the data stage: the row guard expected 400,000 rows but the attached copy has 295,451. The guard is now 250,000 and the notebooks print the real row count.
* Row guards stay loose (at least half the expected size) and groups with one class or no rows are skipped with a printed note.
* The first run assumed spring 2021 for the posting date. `POST_YEAR` is now read from the median posting year in the file, so the age, the year limit and every label follow the data.

## Notebook run times (full data, Kaggle CPU)
| Notebook | Seconds | Target 60 s |
|---|---|---|
| 00_listing_autopsy | 19.1 | met |
| 01_junk_hunt | 29.8 | met |
| 02_depreciation_and_models | 417.0 | speed-up candidate |
| 03_exam_ranges_and_maps | 252.7 | speed-up candidate |

Setup stages (clone, install, data, tests) took 68 seconds and the report build 7.6 seconds. Speed-up candidates: notebook 02 fits many boosting models on 3 folds (model families, experiments, ablation, tuning, learning curve), so cutting the development sample or the grid sizes would help; notebook 03 runs bootstrap redraws, quantile and conformal fits and SHAP on top of the final fit.
* The `size` column is empty in the 2026 scrape. scikit-learn 1.9.1 boosted trees crash on a column that is all missing (error: window shape cannot be larger than input array shape). `FillEmpty` in `src/models.py` fills such columns with 0, and `tests/test_smoke.py` covers it. Found when experiment E2 read categories as numbers.
