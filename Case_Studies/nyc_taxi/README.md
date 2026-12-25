# NYC yellow taxis: impossible trips, zone maps, trip time, tips and fares

**Data source:** [NYC Taxi and Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

Issue #14. Data: NYC Taxi and Limousine Commission (TLC) yellow-cab trip records, public files on the TLC trip record page (no licence stated, disclaimer only). The study uses two monthly parquet files (2024-01 and 2024-02, about 50 MB and 3 million rows each) and a random 12% of their rows.

## What this study does
1. **Validity rules.** 16 named rules (dates like 2002, ten-hour trips, zero distance, negative fares, unknown zone ids, speeds above 80 mph and more), each counted alone, in overlap and in a waterfall.
2. **Zone maps.** Real zone shapes from the TLC zone file drawn as maps: pickups, speed, tip share, errors. Pickup-by-hour heat maps and a borough-to-borough flow matrix.
3. **Two targets.** Trip duration (log minutes, with a 10th to 90th percentile range) and tip share for card payers. Cash tips are never recorded, so cash rows are shown as a trap and left out.
4. **Rhythms and regimes.** Weekday by hour, and airport flat fares as a separate regime.
5. **Baselines first.** Median by pickup zone, dropoff zone, hour and zone pair; distance-only lines; then boosted trees with an ablation ladder.
6. **Time split.** Train on the early weeks, tune on one week, exam on the last week (opened once). Errors by zone on a map and on a grid, and over and under prediction by borough.
7. **Fare check.** The published meter formula against models, to show what a model adds.
8. **Interpretation.** Permutation importance, SHAP and partial dependence (computed by hand).

## Results
Numbers come from the full Kaggle run (`reports/results.json`). Sample: 716,658 of 5,972,150 rows (12%); 637,918 remain after cleaning (11.0% removed). Exam week 2024-02-23 to 2024-02-29, 79,016 trips, opened once.

- **Validity rules.** 78,740 rows removed by the dropping rules. The biggest step is missing passenger count and rate code (31,452 in the ordered waterfall; 39,046 on its own). 26.1% of rows have a total that does not match the sum of its parts; these are flagged and kept, and `total_amount` is never a model input.
- **Trip duration at booking time.** Trees miss by 3.40 minutes on the exam (range 3.37 to 3.43) against 4.11 for the best simple rule, median by zone pair (range 4.07 to 4.14); the gain of 0.71 minutes beats the rule in all 200 bootstrap redraws. A same-guess rule misses by 7.87. With meter miles (known only after the ride) the miss falls to 2.76. The tune week scored 3.32, so the exam week is 2.5% worse.
- **Duration range (10th to 90th percentile).** It covers 77.0% of exam trips (range 76.7 to 77.3) against a target of 80%, so the ranges are a little too narrow. Coverage is 59% to 61% for the shortest and longest tenth of trips by actual length.
- **Where the duration model misses.** It under-predicts long trips (the longest tenth by -15%) and over-predicts the shortest tenth (+57%). 60 of 63 mapped zones are under-predicted. The worst zone is Sunnyside (6.5 minutes over only 43 trips).
- **Tip share (card payers).** The cash trap is real: averaging over all payers gives 15.05% and card payers alone give 17.97%. The trees miss by 4.03 points against 4.04 for the same guess for everyone, a gain of 0.4% that is statistically clear and negligible in practice. Predictions pile up near the 20% button.
- **Fare.** The published meter formula misses by $1.55. A plain refit line (base, mile, minute) misses by $0.56. Formula plus trees on the leftover misses by $0.44 (paired gap to the formula -$1.11). The refit line therefore gets about 89% of the gain a tree model gives, so the trees add a modest amount on top of a simple rival. Flat-fare JFK trips are best predicted as $70.
- **Interpretation.** Permutation importance and SHAP both rank zone-to-zone geometry first and agree on the order of the six feature groups (rank correlation 1.00).
- **Kaggle time.** Data 4 s, notebook 0 17 s, notebook 1 37 s, notebook 2 108 s, notebook 3 99 s, report 8 s, whole run 433 s. Notebooks 2 and 3 are above the 60 s target (speed-up candidates are listed in NOTES.md).
- **Still open for looks only.** Figure 14 (long text in two table rows runs past the edge) and the figure 71 caption ("-0.00") are fixed in the notebook code and wait for the next run.

## Run it
- `python get_data.py --sample` (20,000 rows read over HTTP range requests, for a smoke test), then `python -m pytest tests`.
- Notebooks (jupytext percent files) in `notebooks/`, run in order 00 to 03. `python build_report.py` builds `reports/report.html` and `report.pdf`.
- Full run: `kaggle/runner.py` (private kernel `srijan1upadhyay/nyc-taxi-case-study`), smoke first, then full.
- Environment variables: `NYC_MONTHS`, `NYC_FRAC`, `NYC_NFIT`, `NYC_NCV`, `NYC_JOBS`, `NYC_SAMPLE=1`.

## Limits
No weather data, no street coordinates (zones only), a random 12% sample of the rows, and two months of one year.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
