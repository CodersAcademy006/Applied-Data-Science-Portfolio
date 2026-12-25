# Handoff: Diabetes 130-US Hospitals readmission case study (issue #29)

Branch: case/diabetes_readmission. Project folder: Case_Studies/diabetes_readmission.

## Done and pushed
- src/ (data, features, models, nbutil), get_data.py, smoke.sh, tests/test_smoke.py (3 pass on Mac).
- notebooks/00..03 as jupytext .py. All four smoke-run clean on a 20k-row real sample (about 60 figures in total: 5 + 21 + 15 + 19).
- kaggle/run_all.py: private CPU kernel runner (clones the branch, runs get_data.py, executes notebooks 00-03, writes /kaggle/working/out, deletes the data). kernel-metadata.json is kept OUT of the repo (holds the account name); copy lives in /tmp/kpush on the Mac.

## Status: finished
- Kaggle run 1 completed clean (12 of 12 steps, 1,660 s). Executed notebooks, 60 figures, captions.json, results.json, report.html and report.pdf are in this folder. README.md and NOTES.md are written from results.json.
- Captions of figures 20 and 25 were patched after the run (see NOTES.md open items); a rerun would make the notebooks match.
- No PR opened, nothing merged. Raw data moved to Trash from data/.

## Known problems
- Mac disk is nearly full; only SMOKE runs locally (`./smoke.sh 01_audit_and_eda`; run 00, 01, 02, 03 in this order because later notebooks read results.json from earlier ones in /tmp/diab_smoke).
- First call of a new Bash command shape can return a classifier notice; repeat it once.
- Mac Python lacks CA certs; get_data.py uses curl.
- data/ is empty now; run `python get_data.py` before any smoke run.
