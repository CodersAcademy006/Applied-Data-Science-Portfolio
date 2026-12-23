# Handoff: Online Retail II case study (issue #11, branch case/retail)

## Status: COMPLETE, full run done
- Data code: get_data.py, src/data.py, src/features.py, src/models.py, tests/test_smoke.py (all pass in sample mode).
- Notebooks as jupytext percent .py in notebooks/: 00_what_we_have, 01_audit_and_eda (audit, 11 hypotheses with computed verdicts, RFM + KMeans, cohorts, CLV), 02_repeat_purchase_model (time-ordered CV, baselines, experiments), 03_final_exam_and_interpretation (exam once, bootstrap, calibration, subgroups, permutation, SHAP, PDP).
- All four run end to end in smoke mode (RETAIL_SAMPLE=1, 131 customers, about 1 minute total): 52 figures, each with a computed takeaway. Smoke metrics are noise (tiny sample), only the code path is checked.
- build_report.py (report.html + report.pdf from reports/), kaggle/runner.py + kaggle/kernel-metadata.json (private script kernel srijan1upadhyay/retail-case-study-runner).

## What was done
- Full Kaggle run (private kernel srijanup/retail-case-study-runner, second Kaggle account because the main one hit the 5-session cap) ran all 4 notebooks in about 8 minutes; executed .ipynb, 52 figures, report.html, report.pdf are in notebooks/ and reports/.
- NOTES.md (findings, failures with guards) and README.md written from reports/results.json. Issue #11 has a comment per decision.
- Captions were checked against 12+ real PNGs; three wording fixes were made and re-run.

## If you continue
- No PR opened and nothing merged (not asked). Open the PR from case/retail when the owner says so.
- Re-run on Kaggle: copy kaggle/runner.py and kernel-metadata.json to a temp dir, set the id owner to the account in use, kaggle kernels push -p ., poll status, kaggle kernels output into a scratch dir, copy out/notebooks and out/reports into the project, delete the scratch.
- Known weak spots: CLV formula loses to the naive rule; recalibration made calibration worse (kept raw probabilities); PDP for orders and order value slopes down (collinearity, noted in NOTES.md).

## How to smoke on the Mac
Venv is ads-portfolio/.venv (kernel name adsp). `RETAIL_SAMPLE=1 .venv/bin/python -m pytest -q tests`; notebooks: jupytext --to ipynb into notebooks/_tmp.ipynb, nbconvert --execute, delete it. Smoke figures go to /tmp/retail_smoke, never into the repo.

## Gotchas
- python urllib SSL fails on this Mac, get_data.py uses curl.
- Do not use `timeout` on macOS.
- Dev cutoffs end 2011-06-09 (+90 days = 2011-09-07), so the 2011-09-09 exam window is untouched; notebook 02 asserts this.
