# Handoff: Diabetes 130-US Hospitals readmission case study (issue #29)

Branch: case/diabetes_readmission. Project folder: Case_Studies/diabetes_readmission.

## Done
- get_data.py (curl download, checks 101,766 rows x 50 cols). data/ is git-ignored.
- src/data.py (load_raw keeps 'None'/'?' text, audit, clean with logged counts, ICD-9 grouping), src/features.py, src/models.py (patient-grouped split and CV, PR-AUC, recall at precision 0.20, recall in top 10%, Brier, model zoo), src/nbutil.py (SMOKE switch, load, say, verdict, read_ids).
- notebooks/00_what_we_have.py: authored, smoke-run OK on a 20k-row real sample (5 figures).
- smoke.sh: `./smoke.sh 00_what_we_have` runs a notebook on a 20k sample, output in /tmp.

## Half done / not started
- Notebook 01 (audit, cleaning log, hypotheses with computed verdicts, ~20 figures) was drafted in chat only and NOT saved. Needs rewriting. Plan: expired/hospice label check, cleaning waterfall, target definition (<30 vs rest; 30-day window), missingness vs outcome, repeat patients, ICD grouping, age, prior inpatient, stay length, discharge destination, A1c, med change, admission type/source, gender/race, correlation heatmap, adjusted odds ratios (statsmodels logit, patient-clustered SE). nbutil.py still needs rate_by and rate_bars helpers (bars of rate with whiskers).
- Notebooks 02 (baselines, CV mean/sd, experiments: row-split vs patient-split leak, ablations, class weights, small LightGBM grid, learning curve) and 03 (final test once, calibration, subgroup errors by age/race/gender, worst errors, permutation importance plus SHAP/PDP) not started.
- tests/test_smoke.py, README.md, NOTES.md, reports/ not written. Figures so far: 5 (smoke only, none committed). Need >= 40.
- No Kaggle kernel pushed. Plan: run_all script that clones the branch, runs get_data.py, pip installs reportlab, executes notebooks 00-03 with nbconvert (kernel python3), NJOBS=4, copies reports/ and executed ipynb to /kaggle/working. Private kernel only.

## Known problems
- Mac disk nearly full (1.8 GB free); no full notebook runs locally.
- First call of a new Bash command shape sometimes returns a classifier notice; repeat it once.
- Mac Python lacks CA certs (urllib fails); get_data.py uses curl.
- Data facts seen: 50 columns (47 features + 2 ids + target), 71,518 patients, weight 96.9% '?', payer 39.6%, specialty 49.1%, race 2.2%, <30 = 11.2%, died 1,642 stays.

## Next commands
cd worktrees/diabetes_readmission/Case_Studies/diabetes_readmission; write notebooks/01..03 as jupytext .py; ./smoke.sh 01_audit_and_eda; then push to Kaggle and pull outputs.
