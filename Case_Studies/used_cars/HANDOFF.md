# Handoff: Used Cars case study (issue #8, branch case/used_cars)

## State
Code complete and pushed. Tests pass (4) in sample mode. All four notebooks run in smoke mode and `build_report.py` works on the smoke output (65 figures, each with a takeaway built from computed values).
The Mac only had a MADE-UP table with the real column names and the same kinds of junk (`python get_data.py --synthetic`), because the real file is 1.2 GB. So the real-data path was tested only through code reading and the date-parser unit test. The kernel runs a smoke on a 15,000-row REAL sample first, so a real-data bug costs minutes.

Smoke timings on the Mac (made-up table, 12,960 rows, 1 thread): notebook 00 about 5 s, 01 about 9 s, 02 about 36 s, 03 about 51 s. Full-data timings are unknown. Notebooks 02 and 03 are the heavy ones (roughly 40 model fits in 02, 4 quantile fits plus SHAP in 03). My estimate for full data on a Kaggle CPU is 2 to 5 minutes each for 02 and 03, above the 60 s target. Sample sizes are env-controlled in `src/nbutil.py` (`N`).

## Next steps for the lead
1. Copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a temp dir; `kaggle kernels push -p <tmp>` (id `srijan1upadhyay/used-cars-case-study`, dataset `austinreese/craigslist-carstrucks-data` attached).
2. Poll `kaggle kernels status srijan1upadhyay/used-cars-case-study`. When done: `kaggle kernels output srijan1upadhyay/used-cars-case-study -p <scratch>`.
3. Read `status.json` and `run_log.txt` first. `smoke_reports/` is the real-sample smoke output.
4. Copy `out/notebooks/*.ipynb` into `notebooks/` and `out/reports/*` into `reports/`.
5. Check PNGs against captions: open at least 12 figures from `reports/figures/` and compare each caption sentence with the picture. Conditional wording lives in notebooks 01 and 03. Fix wording in the `.py` notebooks and rerun if wrong.
6. Fill the TODO-after-run lines in `README.md` from `reports/results.json`. Add NOTES.md with findings and failures if wanted.
7. Commit and push to case/used_cars, comment on issue #8. No PR was opened.

## Known risks
* Real-data bugs: the first real run is the kernel's own smoke. Likely spots: string dtype columns (pandas StringDtype) in `features.add_features`, `clean()` on the real `VIN` column, memory in `get_data.py` (about 6 GB; fine on Kaggle).
* `dataset_sources` mounts the csv at `/kaggle/input/craigslist-carstrucks-data/vehicles.csv`. If the path differs, `get_data.py` falls back to `kaggle datasets download` (needs credentials in the kernel).
* Boosting with 2 threads may differ in the last decimals between runs.
* The robust-loss decision in notebook 02 is a pick by lowest typical miss; a gap inside the fold spread is a tie and the text says so.
* Junk rules assume spring 2021 (`POST_YEAR`, price bounds 500 to 150,000, years 1990 to 2022). Collector cars and anything above $150,000 are dropped on purpose.

## Mac gotchas
* With more than one OpenMP thread, scikit-learn boosting hangs on this Mac. Tests and smoke set `OMP_NUM_THREADS=1`.
* No `timeout` command. Smoke outputs go to `/tmp/usedcars_smoke`, never into the repo.
* Smoke one notebook: `USEDCARS_SAMPLE=1 OMP_NUM_THREADS=1`, jupytext to a temp ipynb in `notebooks/`, `jupyter nbconvert --execute`, delete the temp file.

## After the first full run (review)
The run passed. The review found a wrong date assumption (spring 2021 against real autumn 2026); the fix is in code and the next step is one rerun on Kaggle, then refill the numbers in README.md and NOTES.md from the new `reports/results.json`. Details in NOTES.md under Defects found in review.
