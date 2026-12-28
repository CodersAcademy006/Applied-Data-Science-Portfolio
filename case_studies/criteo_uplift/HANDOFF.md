# Handoff: Criteo uplift case study (issue #13, branch case/criteo_uplift)

## State
Code complete and smoke-tested on the Mac. NOT run on real data. Nothing was pushed to Kaggle (the lead does that). No PR, nothing merged.
- Files: `get_data.py`, `src/{data,uplift,viz}.py`, `tests/test_smoke.py`, `notebooks/00..03_*.py` (jupytext percent), `build_report.py`, `kaggle/runner.py`, `kaggle/kernel-metadata.json`, README, NOTES.
- Smoke (synthetic 30,000 rows with a planted effect, `CRITEO_SAMPLE=1`, outputs in /tmp/criteo_smoke): 64 figures, report.html and report.pdf build, 5 tests pass. Smoke metrics are noise and only the code path is checked.
- The real `get_data.py` streaming and sampling code was tested on a 60,000-row fake csv.gz with the same columns (counts and dtypes check out). The real download was not attempted on the Mac.

## Next steps for the lead
1. Copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a temp dir and run `kaggle kernels push -p .` (private CPU kernel `srijan1upadhyay/criteo-uplift-case-study`, internet on). The runner clones the branch, smokes all four notebooks first, downloads the 297 MB csv.gz from Hugging Face with curl, builds a fixed ~1.5M-row sample, runs the four notebooks (stage timeouts, 4 hour deadline) and writes executed notebooks, reports/, run_log.txt and status.json to /kaggle/working/out.
2. Copy `out/notebooks` and `out/reports` into this folder, read every PNG against its takeaway, fill README "Results" and NOTES "Findings" from `reports/results.json`, commit, push.
3. If Hugging Face blocks the download from Kaggle, upload the csv.gz as a private Kaggle dataset, add it to `dataset_sources`, and point `get_data.GZ` at it.

## Things to look at in the first real run
- Real feature columns may have few distinct values or heavy tails (notebook 0 prints distinct counts). Quantile bins use rank(method="first"), so ties are safe.
- Timing is unmeasured at full size. Knobs: `CRITEO_TUNE_N` (default 300,000), `CRITEO_FINAL_N` (default all development rows), `CRITEO_BOOT` (200), `CRITEO_PERM_N` (300,000). Notebook 3 caches fitted models in `cache/` (gitignored).
- Money numbers (value 10, cost 0.008) are assumptions. If they make treat-all hugely profitable or hopeless on the real effect, adjust `CRITEO_VALUE` and `CRITEO_COST`. The cost sweep figure covers 0.25x to 2x of the break-even cost anyway.
- Conversion rankings will be noisy by nature, and the captions say so when ranges cross zero.
- SHAP needs `shap` and `lightgbm` (the runner installs them). The cell is wrapped so a version clash skips only the SHAP figures.
- The exam is opened once per run. A re-run in the same folder prints a warning from `data.open_exam()`.

## Gotchas
- No `timeout` command on macOS. Use the venv `/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv`, kernel `adsp`.
- Do not run notebooks 00 to 03 in parallel, since they share `reports/captions.json`.
