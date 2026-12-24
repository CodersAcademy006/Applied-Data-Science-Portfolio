# Handoff: PaySim case study (issue #22, branch case/paysim)

## Status: full Kaggle run reviewed, reports and notebooks committed; see NOTES.md for figures that need a rerun
- Smoke (synthetic frame, PAYSIM_SAMPLE=1): all four notebooks run top to bottom, 61 figures, report.html and report.pdf build, pytest passes. Smoke metrics are noise.
- Real data was not touched on the Mac (470 MB csv). First real run happens on Kaggle.

## Next steps for the lead
1. Push the kernel: copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a scratch dir, `kaggle kernels push -p <dir>`. The kernel attaches dataset `ealaxi/paysim1`, smokes all four notebooks first (aborts before the real run if a smoke fails), then runs for real. Output: `/kaggle/working/out` (notebooks, reports, status.json, run_log.txt).
2. Pull the output into a scratch dir, copy `out/notebooks` and `out/reports` into this folder.
3. Open real PNGs and check each takeaway against its picture. Captions are computed, but verify at least: `flag_catch`, `scope_proof`, `leak_ablation`, `rule_list_exam`, `calibration`.
4. Fill README "Results in plain words" and NOTES.md from `reports/results.json` (done). Do not write a number that is not in results.json.
5. Comment results on issue #22 and commit with "(refs #22)".

## Things to watch in the real run
- Memory: `get_data.py` reads the full csv (about 6.36M rows) and builds past-only features with groupbys; expect a few GB and a minute or two. Stage limit 2400 s.
- `dest_fraud_past` loops over receivers that ever got a fraud (a few thousand); if slow, that is where.
- Notebook 02 runs about 90 model fits on about 100k rows each; limit 3600 s. If it is near the limit, set `N_JOBS=4` in runner ENV.
- SHAP: TreeExplainer may not support HistGradientBoosting in the installed shap. The notebook falls back to the permutation explainer and prints which one it used.
- Real fraud has far fewer rows in the exam than development; if the exam holds under about 1,000 sample frauds, ranges will be wide (the ranges are reported as they come).
- Weighted bootstrap resamples sample rows; ranges cover the sample draw and leave out a different normal subsample.

## Smoke on the Mac
`cd Case_Studies/paysim; PAYSIM_SAMPLE=1 OMP_NUM_THREADS=2 .venv/bin/python notebooks/00_what_we_have.py` and so on in order (files go to /tmp/paysim_smoke), then `python build_report.py /tmp/paysim_smoke`. Run notebooks one at a time; 02 must run before 03.
