# Handoff: Diabetes 130-US Hospitals readmission case study (issue #29)

Branch: case/diabetes_readmission. Project folder: Case_Studies/diabetes_readmission.

## Done and pushed
- src/ (data, features, models, nbutil), get_data.py, smoke.sh, tests/test_smoke.py (3 pass on Mac).
- notebooks/00..03 as jupytext .py. All four smoke-run clean on a 20k-row real sample (about 60 figures in total: 5 + 21 + 15 + 19).
- kaggle/run_all.py: private CPU kernel runner (clones the branch, runs get_data.py, executes notebooks 00-03, writes /kaggle/working/out, deletes the data). kernel-metadata.json is kept OUT of the repo (holds the account name); copy lives in /tmp/kpush on the Mac.

## Running now
- Kaggle kernel srijan1upadhyay/diabetes-readmission-casestudy (private, CPU), pushed 00:24 on 12-24, RUNNING at 00:40. Check: `kaggle kernels status srijan1upadhyay/diabetes-readmission-casestudy`. Expect 30 to 90 min; runner deadline 3 h.

## Exact next steps
1. When COMPLETE: `kaggle kernels output srijan1upadhyay/diabetes-readmission-casestudy -p /tmp/diab_out`. Read run_log.txt and status.json there. On FAILED: fix cause, log it in NOTES.md with a guard, push branch, re-push kernel (`kaggle kernels push -p /tmp/kpush`; if /tmp/kpush is gone, copy kaggle/run_all.py and recreate kernel-metadata.json: id above, is_private true, enable_internet true, kernel_type script, code_file run_all.py). Push can fail with "Maximum batch CPU session count of 5" while formula-ocr runs fill the quota; retry every 2 min.
2. Copy only out/notebooks/*.ipynb to notebooks/ and out/reports/* (figures, captions.json, results.json, report.html, report.pdf) to reports/. Delete /tmp/diab_out. Need >= 40 figures (expect about 60).
3. Read 4 to 6 PNGs (exam_scores, calibration, subgroup_age, perm_importance, shap_beeswarm, partial_dependence) and check captions against pictures; fix wrong ones.
4. Write README.md and NOTES.md from reports/results.json (real numbers only; plain words, no contrast phrasing, no em dashes). Note data oddities (died stays all labelled NO, weight 97% missing, repeat patients).
5. Commit and push each step (refs #29), comment results on issue 29, delete data/ from the Mac. No PR, no merge.

## Known problems
- Mac disk is nearly full; only SMOKE runs locally (`./smoke.sh 01_audit_and_eda`; run 00, 01, 02, 03 in this order because later notebooks read results.json from earlier ones in /tmp/diab_smoke).
- First call of a new Bash command shape can return a classifier notice; repeat it once.
- Mac Python lacks CA certs; get_data.py uses curl.
- Raw data currently sits in data/ (git-ignored) for smoke runs; delete when finished.
