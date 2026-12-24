# NYC yellow taxis: impossible trips, zone maps, trip time, tips and fares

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
TODO-after-run. All numbers come from `reports/results.json` after the Kaggle run; none are written here before they are computed.

## Run it
- `python get_data.py --sample` (20,000 rows read over HTTP range requests, for a smoke test), then `python -m pytest tests`.
- Notebooks (jupytext percent files) in `notebooks/`, run in order 00 to 03. `python build_report.py` builds `reports/report.html` and `report.pdf`.
- Full run: `kaggle/runner.py` (private kernel `srijan1upadhyay/nyc-taxi-case-study`), smoke first, then full.
- Environment variables: `NYC_MONTHS`, `NYC_FRAC`, `NYC_NFIT`, `NYC_NCV`, `NYC_JOBS`, `NYC_SAMPLE=1`.

## Limits
No weather data, no street coordinates (zones only), a random 12% sample of the rows, and two months of one year.
