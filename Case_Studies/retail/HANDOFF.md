# Handoff: Online Retail II case study (issue #11, branch case/retail)

## Done
- get_data.py: downloads zip with curl, caches parquet. Full mode (`python get_data.py`, about 3 GB RAM, run on Kaggle) writes data/online_retail_II.parquet and checks 1,067,371 rows. `--sample` streams the xlsx and keeps about 1 in 50 customers (17,623 rows) in data/sample.parquet for smoke runs.
- src/data.py (load_raw, audit, clean with logged rules: sheet overlap by invoice, in-sheet duplicates, non-product codes, cancellations, price <= 0, negative qty, no Customer ID), src/features.py (rfm, build features at a cutoff plus 90-day label, cohorts, DEV_CUTOFFS monthly on the 9th from 2010-03 to 2011-06, EXAM_CUTOFF 2011-09-09), src/models.py (zoo, baselines, time_folds, cv_table).
- tests/test_smoke.py passes on the sample: `RETAIL_SAMPLE=1 .venv/bin/python -m pytest -q tests`.
- Sample facts seen: sheets are named "Year 2009-2010" and "Year 2010-2011", both hold rows for 2010-12-01..09 (overlap is real); about 28% of rows have no Customer ID in the sample.

## Not done (nothing below exists yet)
- Notebooks 00 (look at raw rows), 01 (audit, cleaning log, EDA with hypotheses), 02 (RFM, KMeans with silhouette, segment names and actions, cohorts, simple CLV checked on 2010-12-09 -> 2011-12-09), 03 (repeat model: baselines, time-ordered CV, experiments, tuning, learning curve), 04 (exam at 2011-09-09, subgroup errors, calibration, permutation importance plus SHAP/PDP). Author as jupytext percent .py in notebooks/, header pattern as in the Diamond project; use Report("/tmp/retail_smoke") when RETAIL_SAMPLE=1.
- 40 figures, report.html, report.pdf, README.md, NOTES.md, Kaggle runner kernel (private), .ipynb execution.
- Plan for Kaggle: one script kernel that clones branch case/retail, runs get_data.py, jupytext + nbconvert each notebook (kernel python3), copies reports/ and executed ipynb to /kaggle/working. Note findings and any Kaggle failures in NOTES.md.

## Next commands
cd worktrees/retail/Case_Studies/retail; write notebooks; smoke: RETAIL_SAMPLE=1 .venv/bin/jupytext --to ipynb X.py -o /tmp/X.ipynb then nbconvert --execute (output to /tmp).

## Kaggle kernels: none pushed yet. Known problems: python urllib fails SSL on this Mac (curl is used instead); smoke sample has only 131 customers so model metrics there are noisy.
