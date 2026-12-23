# Handoff: Diabetes 130-US Hospitals readmission case study (issue #29)

Branch: case/diabetes_readmission. Project folder: Case_Studies/diabetes_readmission.

## Done and pushed
- src/ (data, features, models, nbutil), get_data.py, smoke.sh, tests/test_smoke.py (3 pass on Mac).
- notebooks/00..03 as jupytext .py. All four smoke-run clean on a 20k-row real sample (about 60 figures in total: 5 + 21 + 15 + 19).
- kaggle/run_all.py: private CPU kernel runner (clones the branch, runs get_data.py, executes notebooks 00-03, writes /kaggle/working/out, deletes the data). kernel-metadata.json is kept OUT of the repo (holds the account name); copy lives in /tmp/kpush on the Mac.

## Not done yet
- Full Kaggle run. `kaggle kernels push -p /tmp/kpush` failed with "Maximum batch CPU session count of 5 reached" (formula-ocr runs fill the quota). Retry later; id srijan1upadhyay/diabetes-readmission-casestudy, is_private true.
- After the run: `kaggle kernels status <id>`, `kaggle kernels output <id> -p /tmp/diab_out`, copy only out/notebooks/*.ipynb, out/reports/figures, captions.json, results.json, report.html, report.pdf into this folder, delete /tmp/diab_out, open several PNGs and check captions against the picture.
- README.md and NOTES.md with the real numbers (do not write numbers from smoke runs), delete data/ from the Mac at the end.

## Known problems
- Mac disk is nearly full; only SMOKE runs locally (`./smoke.sh 01_audit_and_eda`; run 00, 01, 02, 03 in this order because later notebooks read results.json from earlier ones in /tmp/diab_smoke).
- First call of a new Bash command shape can return a classifier notice; repeat it once.
- Mac Python lacks CA certs; get_data.py uses curl.
- Raw data currently sits in data/ (git-ignored) for smoke runs; delete when finished.
