# Handoff: Online Retail II case study (issue #11, branch case/retail)

## Done (pushed)
- Data code: get_data.py, src/data.py, src/features.py, src/models.py, tests/test_smoke.py (all pass in sample mode).
- Notebooks as jupytext percent .py in notebooks/: 00_what_we_have, 01_audit_and_eda (audit, 11 hypotheses with computed verdicts, RFM + KMeans, cohorts, CLV), 02_repeat_purchase_model (time-ordered CV, baselines, experiments), 03_final_exam_and_interpretation (exam once, bootstrap, calibration, subgroups, permutation, SHAP, PDP).
- All four run end to end in smoke mode (RETAIL_SAMPLE=1, 131 customers, about 1 minute total): 52 figures, each with a computed takeaway. Smoke metrics are noise (tiny sample), only the code path is checked.
- build_report.py (report.html + report.pdf from reports/), kaggle/runner.py + kaggle/kernel-metadata.json (private script kernel srijan1upadhyay/retail-case-study-runner).

## Not done
- Full run on Kaggle (executed .ipynb, real figures, report.html, report.pdf). If the kernel is not pushed yet: `cd Case_Studies/retail/kaggle && kaggle kernels push -p .` (needs a free batch slot; the account had 5 busy sessions).
- After the run: `kaggle kernels status srijan1upadhyay/retail-case-study-runner`, then `kaggle kernels output srijan1upadhyay/retail-case-study-runner -p /tmp/retail_out`; copy out/notebooks/*.ipynb to notebooks/, out/reports/{figures,captions.json,results.json,report.html,report.pdf} to reports/; delete /tmp/retail_out. Read 6+ PNGs against their captions, fix wrong captions in the .py, re-run.
- Fill NOTES.md numbers from reports/results.json and write README.md with the real numbers. Log every Kaggle failure in NOTES.md with its guard.

## How to smoke on the Mac
Venv is ads-portfolio/.venv (kernel name adsp). `RETAIL_SAMPLE=1 .venv/bin/python -m pytest -q tests`; notebooks: jupytext --to ipynb into notebooks/_tmp.ipynb, nbconvert --execute, delete it. Smoke figures go to /tmp/retail_smoke, never into the repo.

## Gotchas
- python urllib SSL fails on this Mac, get_data.py uses curl.
- Do not use `timeout` on macOS.
- Dev cutoffs end 2011-06-09 (+90 days = 2011-09-07), so the 2011-09-09 exam window is untouched; notebook 02 asserts this.
