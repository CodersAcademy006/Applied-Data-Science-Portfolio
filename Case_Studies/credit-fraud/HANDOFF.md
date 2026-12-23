# Handoff: credit card fraud case study (issue #16)

Branch: case/credit-fraud. Folder: Case_Studies/credit-fraud. No Kaggle kernel has been pushed yet.

## Done
- get_data.py, .gitignore (data/ ignored), src/data.py (SMOKE=1 gives a 20,000-row sample; reads /kaggle/input/creditcardfraud/creditcard.csv on Kaggle), src/features.py, src/models.py (zoo, isolation forest, PR-AUC, recall at precision, cost, best_threshold, bootstrap, forward-chaining cv), tests/test_smoke.py (passes).
- notebooks/00_what_we_have.py: written, ran once on full data (5 figures looked right), source committed.
- NOTES.md: notebook 00 section.

## Half done
- notebooks/01_audit_and_eda.py: written, source committed. Its SMOKE=1 run finished with exit 0 (no error), but figures were not opened and checked. Markdown verdicts use full-data numbers computed earlier (train 226,980 rows / 399 frauds, test 56,746 / 74; Amount 0 and 1.00 fraud rates); re-check them against the Kaggle output.

## Not started
- notebooks 02 (baselines, CV, class weight vs SMOTE via imblearn Pipeline inside folds, tuning grid, learning curve, isolation forest), 03 (sealed test once, bootstrap CIs via models.bootstrap, calibration, cost threshold p*Amount>5, errors, permutation importance + SHAP), README.md, report.html/pdf (rep.html, rep.pdf), at least 40 figures (nb00 has 5, nb01 about 14).
- Kaggle driver: private kernel, dataset_sources mlg-ulb/creditcardfraud, clone branch, run notebooks 00-03 in order with nbconvert, copy notebooks and reports to /kaggle/working.

## Next commands
- Smoke: cd notebooks; jupytext --to ipynb X.py -o X.ipynb; SMOKE=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=adsp X.ipynb (tools in /Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin).
- Then author 02 and 03, smoke each, push, run on Kaggle, pull output, commit.

## Known problems
- Local ipynb files from smoke runs are not committed. Old full nb00 outputs are in /tmp/ccf_old.
- Wildcard rm is blocked by a safety check; use mv.
