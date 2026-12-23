# Handoff: hotel cancellations case study (issue #12)

Branch: case/hotel-cancel. Folder: Case_Studies/hotel_cancel. Venv: /Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv

## Done
- get_data.py (downloads with Kaggle CLI, checks 119,390 x 32), .gitignore (data/ ignored), src/data.py, src/features.py, src/models.py, tests/test_smoke.py (passes).
- Notebook 00 (.py and an executed .ipynb from a full run, 6 figures). It is light, fine to re-run in full.
- Notebook 01 authored as notebooks/01_audit_and_eda.py (16 figures). Smoke-run OK on 20,000 real rows. Not run in full, no .ipynb committed.
- smoke.sh runs one notebook on 20,000 rows, output to /tmp/hotel_smoke.
- Design decisions: time split (practice = arrivals up to 2016-12-31, exam = 2017), main model uses booking-time columns only, leaks excluded (reservation_status, status date, parking, room change, booking changes, special requests), duplicates kept.

## Not done
- Notebook 02 (baselines, time-ordered CV via models.month_folds, one-change experiments, tuning grid, learning curve, late-info variant, duplicates-dropped variant).
- Notebook 03 (exam opened once, subgroup errors, worst errors, calibration, permutation importance plus SHAP, cost threshold with assumed costs, overbooking and deposit advice).
- Figures: 22 so far in total, need 40 or more (plan about 12 in nb02, 12 in nb03, plus a few extra EDA figures).
- README.md, report.html, report.pdf (rep.html and rep.pdf), the kaggle/ runner and kernel (no Kaggle kernel was created, no slugs).

## Next commands
1. ./smoke.sh 01_audit_and_eda; look at PNGs in /tmp/hotel_smoke/reports/figures (not yet eyeballed against takeaways).
2. Write notebooks 02 and 03 in the same style, smoke each.
3. Kaggle: private kernel script that clones the branch, copies data from the attached dataset jessemostipak/hotel-booking-demand, converts and executes the notebooks with jupytext and nbconvert, writes to /kaggle/working. Pull with `kaggle kernels output`, commit ipynb, figures, reports.

## Known problems
- No figure has been opened and checked against its takeaway for notebook 01 yet.
- Data traps seen: Non Refund cancels about 99% (likely a recording quirk, do not claim deposits cause it); 31,994 exact duplicate rows.
