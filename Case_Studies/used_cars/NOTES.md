# Notes: Used Cars

Plain notes from the full Kaggle run (every stage passed, 975 seconds in total). Numbers come from `reports/results.json` and the figure captions.

## Findings
* The file has 295,451 listings posted between 2026-09-30 and 2026-11-03. After the junk rules and repost removal 170,690 stay. 29.15% of raw rows repeat another row, so reposting is the biggest single cleaning cut.
* Junk prices hit 4.52% of raw listings (the biggest group is a price of $0, 10,288 listings) and junk mileages 0.44%. One huge fake price makes the raw average 3.4e18 dollars, while the median only moves from $12,500 to $10,900 after cleaning.
* A car loses about 8.79% of its price per year in the steady-percent fit (ages 1 to 15). The model's own partial dependence curve gives 6.34%. Both used a flawed age, see Defects.
* Dumb rules first: the best rule (brand + model + age band) misses by a typical 30.6% in cross-validation and 32.0% on the exam.
* A random split gives a typical miss of 17.7% and a car-grouped split 17.9%. The gap is 0.3 points, so reposts flatter the model only a little here.
* The final model is gradient boosting with absolute-error loss. Typical miss: 16.7% in cross-validation (fold spread 0.04 points), 17.1% on the exam (95% range 16.8% to 17.4%), 55.8% of listings within 20%. The rule gets 33.4% within 20%. The paired gain over the rule is 14.5 to 15.4 points, with the model ahead in every redraw.
* Price ranges: asked for 90%, the quantile models cover 82.5% and split-conformal 88.8%. Conformal is closer to its promise. Asked for 50%, the quantile models cover 44.3%.
* Regions differ by more than luck (shuffle test p-value 0.002). Importance: age first by both permutation and SHAP, agreement 0.986.

## Decisions
* Exam = newest 15% of cleaned listings by posting time (starts 2026-10-30), with any car that also appears in the exam removed from development. Folds keep each car on one side.
* Junk rules: price outside 500 to 150,000, repeated or ladder digits, odometer above 500,000 or 0 miles on a car older than 3 years, year before 1990. Collector cars and anything above $150,000 are dropped on purpose.
* Robust (absolute-error) loss won in the junk experiment, so it is the final loss.

## Defects found in review
* The code assumed spring 2021 (`POST_YEAR = 2021`, last model year 2022). The real dates are autumn 2026 and model years run to 2027. Effects: age was 2021 minus model year, so every car from 2021 on got age 0 (clipped); model years 2023 and later were dropped as junk, which removes the newest cars; the axis label and the text said 2021 and "spring 2021"; the README said about 427,000 listings.
* Fixed in code (see below). The reported numbers are from the flawed setup, so the depreciation percentages, age bands and the exam scores will move after the rerun.
* Caption bugs: figure 22 printed "+nan%" (a column with too few filled rows), figure 17 printed a swing of 238485991782977.3x, figure 33 said robust loss "recovers 12.5 points" of an 11.5 point loss without saying why, figure 45 called a signed median a typical miss.
* Plot bugs: figure 2 axis labels lost text between dollar signs and the left panel ran out to 25 on the x axis, figure 4 date labels overlapped, figure 10 labels overlapped the left panel, figure 45 mileage labels overlapped, figure 48 left panel was stretched to 7,000% by a few outliers.

## Failures and guards
* The attached file stores price, year and odometer partly as text, so `load_raw` turns them into plain float64 with `errors="coerce"` (bad text becomes missing). Without that, medians and plots met pandas missing values. Strings columns are cast to the string dtype in `get_data.py`.
* First Kaggle run stopped at the data stage: the row guard expected 400,000 rows but the attached copy has 295,451. The guard is now 250,000 and the notebooks print the real row count.
* Row guards stay loose (at least half the expected size) and groups with one class or no rows are skipped with a printed note.
* Notebook 02 took 418 s and notebook 03 took 243 s on the full data, above the 60 second target.

* Code fixed, awaiting Kaggle rerun. `POST_YEAR` is now read from the median posting year in the file, the year limit is `POST_YEAR + 1`, notebooks 02 and 03 use `POST_YEAR` in labels and in the age used for the model-versus-raw comparison, and the text no longer says spring 2021. Figures 2, 4, 10, 45 and 48 are tidied, the blank-field figure drops empty columns, and captions for figures 17, 33 and 45 are corrected. The tests use the same year limit.
