HEAVY mode. Branch case/airbnb_london, issue #20. Code only: nothing run on full data, nothing pushed to Kaggle.

# Handoff: Inside Airbnb London (issue #20)

## Why HEAVY
Real file sizes (scrape 2026-09-17): listings.csv.gz 48 MB, calendar.csv.gz 82 MB (about 35M rows), reviews.csv.gz 287 MB. 417 MB compressed, several GB as text, and the Mac has under 2 GB free. `get_data.py` streams everything into small parquet tables, so the notebooks themselves are light.

## What exists
get_data.py, src/ (data, features, models, geo, text), tests/test_smoke.py (5 pass), notebooks 00-03 as jupytext .py, build_report.py, smoke.py, kaggle/runner.py + kernel-metadata.json (id srijan1upadhyay/airbnb-london-case-study, private, CPU, internet on), README, NOTES.
81 figures in smoke mode, every caption computed from numbers.

## Smoke results (Mac, one process at a time, 1 thread, first 10,000 listings of a real sample)
Notebook 00 about 5 s, 01 about 10 s, 02 about 20 s, 03 about 10 s. Metrics on the sample are noise; the code paths are what was checked.

## Next steps for the lead
1. `cd Case_Studies/airbnb_london`; copy `kaggle/runner.py` and `kernel-metadata.json` to a temp folder, set the owner id to the account in use, `kaggle kernels push -p .`, poll, `kaggle kernels output` into a scratch folder.
2. The runner smokes all four notebooks on a real sample first and writes every failure to `status.json` (`smoke_failures`) before the full run starts. Read the whole `run_log.txt` before re-pushing.
3. Copy `out/notebooks` and `out/reports` into the project, then fill every TODO-after-run in README.md and NOTES.md from `reports/results.json`, and check each caption against its PNG.
4. Full-run risks: `get_data.py` full takes about 10-20 min (reviews regex over every row; stage timeout 3600 s); notebook 2 uses 30% of dev rows (`AIRBNB_FRAC`) and 15% for tuning (`AIRBNB_TUNE_FRAC`); bootstrap is 200 (`AIRBNB_BOOT`).

## Known deviations and risks
* The calendar smoke prefix is 5 MB compressed (about 2M rows) aggregated into per-listing rows; it is streamed, not held in memory. Raw rows kept stay at 10,000 listings and 20,000 reviews.
* In the smoke sample only about 140 listings have review text (reviews are ordered by listing), so the text experiment runs on about 65 listings. The full run has text for most listings.
* Smoke never checked: full-size timings, memory of the full calendar stream (chunks of 2M rows, last listing carried over), the reviews regex speed, SHAP on full data, and the exam on real boroughs (smoke exam is 7 boroughs of the prefix).
* Exam boroughs are chosen by seed 2026 from the real borough counts, so the full-run exam boroughs differ from the smoke ones.
* Occupancy is a proxy (unavailable nights). Estimated occupancy is a review formula and is not used as a target.
