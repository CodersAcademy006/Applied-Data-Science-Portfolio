# Handoff: phishing case study (issue #25)

Branch: `case/phishing`. Folder: `case_studies/phishing`. Kaggle kernel: `srijan1upadhyay/phishing-case-study` (private, CPU, dataset `shashwatwork/web-page-phishing-detection-dataset` attached).

## State
* Code complete: `src/` (data, models, nbutil), `get_data.py`, four jupytext notebooks, `build_report.py`, `tests/` (5 pass in sample mode), `kaggle/runner.py` and `kernel-metadata.json`, `smoke.sh`.
* All four notebooks ran clean in smoke mode on a 3,000-row real sample (whole domains kept), producing 79 figures; `build_report.py` works on that output.
* Not done: the full run on real data. Nothing was run at full size on the Mac. The data (3.7 MB) is small, so a full run on the Mac is possible, but the machine was heavily loaded and it was skipped.
* No PR opened, nothing merged.

## Next steps for the lead
1. Push is done for the branch. Then `cd case_studies/phishing/kaggle && kaggle kernels push -p .` (the runner clones branch `case/phishing`).
2. Wait for the kernel, then `kaggle kernels output srijan1upadhyay/phishing-case-study -p /tmp/phish_out`.
3. Check `/tmp/phish_out/status.json` (every stage ok), `run_log.txt` (the smoke stages come first; a smoke failure stops the run before the full stages) and `smoke_results.json`.
4. Copy `reports/` and `notebooks/*.ipynb` into `case_studies/phishing/` in the worktree.
5. Open every PNG and compare it with its caption (captions are in `reports/captions.json`). Likely places to check: the mixed-domain figure, the three subgroup figures, the attack curves, the SHAP beeswarm.
6. Fill every `TODO-after-run` in README.md and NOTES.md using `reports/results.json` only. Commit with "(refs #25)" and push.

## Known risks
* Full-size timing is unmeasured. Smoke timings on a loaded Mac: 00 about 5 s, 01 about 14 s, 02 about 41 s, 03 about 22 s on 3,000 rows. Notebook 02 does about 100 model fits and may take two to three minutes at 11,430 rows; each notebook has a 25-minute timeout.
* On Kaggle the pandas and scikit-learn versions differ from the Mac (pandas 3.x here). The smoke stages run first for this reason.
* Smoke-mode captions are computed on 3,000 rows. Full-run captions carry different numbers, and wording such as "the weakest group" is computed each time.
* The hardening step trains on attacked copies of practice phishing rows. If attacked recall comes out at 100%, check whether that comes from the overwrite itself (the attack changes only the listed columns).
* `google_index` equal to 1 means "not indexed" in this file; the notebooks use it only as a number.
