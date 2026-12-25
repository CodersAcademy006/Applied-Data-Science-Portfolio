# Handoff: Covertype case study (issue #7, branch case/covertype)

## State
Code complete and smoke-tested on a 20,000-row real sample. Not run on the full data. No PR, nothing merged. README and NOTES carry TODO-after-run placeholders.

## Smoke results (Mac, single thread, 20,000 rows, COVER_SAMPLE=1)
Four notebooks pass, 60 figures, report.html and report.pdf build from the smoke output. Smoke metrics are noise from a tiny sample, only the code path is checked. `COVER_SAMPLE=1 pytest -q tests` passes. Timings: 00 about 24 s, 01 about 50 s, 02 about 200 s, 03 about 70 s (each includes about 20 s of startup and block building).

## Next steps for the lead
1. Copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a temp dir and run `kaggle kernels push -p <dir>` (id srijan1upadhyay/covertype-case-study, private, CPU, internet on). The runner clones case/covertype from GitHub, so this branch must stay pushed.
2. The runner downloads the UCI zip, smokes all four notebooks first (output in /tmp), then runs them in full (per-stage timeouts, 4 hour deadline), builds the report and writes executed notebooks, `reports/`, `run_log.txt`, `status.json` to /kaggle/working/out.
3. `kaggle kernels output srijan1upadhyay/covertype-case-study -p <scratch>`. Copy `out/notebooks/*.ipynb` into `notebooks/` and `out/reports/` into `reports/` in the project.
4. Open real PNGs from `reports/figures/` and compare each against its caption in `reports/captions.json`. Captions are built from computed values, but check wording such as "highest" or "overconfident" against the real numbers.
5. Fill the README results table and NOTES findings from `reports/results.json`, comment results on issue #7, commit and push.

## Risks
* Notebook 02 does many fits (model zoo, ablations, 8 tuning settings, merge ladder with refits, learning curve). On Kaggle CPU with 50,000 tuning cells it may run well past the 60 second target. Lower `COVER_TUNE_ROWS` (for example 25000) if it runs long.
* Notebook 03 trains LightGBM on 200,000 cells with the tuned settings (up to 255 leaves, 350 trees). Fitted models are cached in `data/cache/final_models.joblib` inside the run and are left out of the saved output.
* kNN and random forest on 200,000 cells in notebook 03 take memory and time. `COVER_FIT_ROWS` lowers both.
* The exam split uses blocks made from features, so it is optimistic about other forests (stated in notebook 03).
* The only real-data check on the Mac was a 20,000-row random sample of the full file (all seven classes present). The full file was not loaded on the Mac.
