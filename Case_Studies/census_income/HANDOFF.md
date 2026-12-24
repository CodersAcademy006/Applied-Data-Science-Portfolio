# Handoff: Census-Income (KDD) case study (issue #23, branch case/census_income)

## State
Code complete and smoke-tested. NOT run on Kaggle yet, so no full-data number exists. README and NOTES have `TODO-after-run` placeholders.
* Data: UCI dataset 117 (zip with census.tar.gz, about 10 MB). `get_data.py` downloads with curl, names the 42 columns, checks row counts (199,523 train, 99,762 test) and writes parquet. On the Mac only the sample (`--sample`: 20,000 train + 8,000 test random rows) was made, in the gitignored `data/`.
* Code: `src/data.py`, `src/models.py`, `src/nbutil.py`, `tests/test_smoke.py` (4 tests pass in sample mode), four jupytext percent notebooks, `build_report.py`, `kaggle/runner.py`, `kaggle/kernel-metadata.json`, `smoke.sh`.
* Smoke (20k-row real sample, 1 thread, Mac): notebook 00 about 15 s, 01 about 45 s, 02 about 2 to 4 min cold (about 110 s of timed stages), 03 about 25 s. About 80 figures came out of the smoke runs. `build_report.py /tmp/census_smoke` builds html and pdf.
* The full run is heavier than the 60 s target. Notebook 02 does about 100 model fits. If the Kaggle run is too slow, lower `CV_FRAC` (default 0.3), `N_TREES` (default 300) or `TUNE_FRAC` (0.15) in the kernel environment.

## Next steps for the lead
1. Kernel: copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a temp dir, then `kaggle kernels push -p <dir>`. Id: `srijan1upadhyay/census-income-case-study`, private, CPU, internet on. The runner clones the branch from GitHub, downloads the data itself (no dataset to attach), runs the tests, smokes every notebook, then runs all four in full.
2. Poll status, then `kaggle kernels output srijan1upadhyay/census-income-case-study -p <scratch>`. Output holds `out/notebooks/*.ipynb`, `out/reports/` (figures, captions.json, results.json, report.html, report.pdf), `out/run_log.txt`, `out/status.json`.
3. Copy `out/notebooks` and `out/reports` into `Case_Studies/census_income/`.
4. Open the PNGs and check every takeaway in `reports/captions.json` against its picture. Guesses G1 and G5 in notebook 01 were WRONG on the sample (verdicts are computed from the numbers), so re-read the text around them after the full run.
5. Fill the README table and NOTES findings from `reports/results.json`, commit, push. No PR was opened.

## Risks
* Part 2 picks the encoding and the sensitive-column rule by computed thresholds; check `final settings` in results.json and that the exam section matches (the notebook prints which variant was used).
* The SHAP beeswarm colours category columns by code order; only their spread is readable (said in the caption).
* If the chosen encoding is one-hot, SHAP is per one-hot column; the code handles this.
* Smoke metrics come from 20,000 rows and are noise; only the code path is checked.
* Other agents write logs to /tmp with generic names (nb03.log); use unique log names.

## Gotchas
* macOS has no `timeout` command. Use the stage timeouts inside the notebooks.
* Do not edit `src/models.py` between notebook 02 and 03 in one run; 03 loads the fitted models that 02 saved in `data/cache`.
