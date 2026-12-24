# Handoff: NYC yellow taxi case study (issue #14, branch case/nyc_taxi)

## Status: code complete, smoke passed, NOT run on Kaggle
- get_data.py, src/{data,zones,features,models}.py, tests/test_smoke.py (5 pass), notebooks/00-03 (jupytext percent), build_report.py, kaggle/runner.py and kernel-metadata.json (id srijan1upadhyay/nyc-taxi-case-study).
- Smoke (NYC_SAMPLE=1, 20,000 real rows of 2024-01 read by range requests): 00 about 2 s, 01 5 s, 02 8 s, 03 9 s, 80 figures, report.html and report.pdf build. Smoke metrics are noise; only code paths are checked.

## Next steps
1. Push the kernel: copy kaggle/runner.py and kernel-metadata.json to a temp dir, `kaggle kernels push -p .`, poll status. The runner clones the branch, smokes all four notebooks on a fresh 20,000-row sample, then downloads 2024-01 and 2024-02 (about 100 MB), keeps 12%, runs everything and writes out/ (notebooks, reports, run_log.txt, status.json).
2. Expect a full runtime of roughly 10 to 25 minutes (notebooks 02 and 03 refit LightGBM several times on up to 120,000 rows, NYC_JOBS = CPU count).
3. Pull the output, copy out/notebooks and out/reports into the project, check 10+ PNGs against their captions, fill README Results (TODO-after-run) and NOTES from reports/results.json.

## Watch in the full run
- Zone cells in 03 need 30+ exam trips; thin zones are grey by design.
- Exam = last 7 days, tune = the 7 days before, train = earlier weeks. Smoke falls back to time fractions.
- The tip model may beat a flat guess by very little; the notebook reports what the paired bootstrap says.
- pyshp must install (the runner does it). Never use the `timeout` command on the Mac. Smoke outputs go to /tmp/nyc_smoke.
