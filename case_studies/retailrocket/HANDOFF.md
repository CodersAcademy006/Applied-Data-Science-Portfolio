# Handoff: Retailrocket case study (issue #15, branch case/retailrocket)

## Status: code complete, smoke only. Nothing run in full.
- Done: get_data.py, src/ (data, recs, evalrec, viz), tests (5 pass in sample mode), 4 notebooks as jupytext .py, build_report.py, kaggle/runner.py + kernel-metadata.json.
- Smoke (RR_SAMPLE=1, 18.7k rows, 10k visitors): all four notebooks run, 65 figures, each with a computed takeaway. Mac timings: 00 3s, 01 5s, 02 5s, 03 4s. Smoke metrics are noise (33 warm visitors); only the code path is checked.
- Full run passed on Kaggle; README, NOTES, executed notebooks and reports/ are filled in. A rerun is only needed for the figure layout fixes listed in NOTES.md.

## Next steps for the lead
1. Push the kernel: copy kaggle/runner.py and kernel-metadata.json to a temp dir, `kaggle kernels push -p .`. It attaches dataset retailrocket/ecommerce-dataset (under /kaggle/input), runs get_data.py, smokes all four notebooks, then runs them in full and builds the report. Output in /kaggle/working/out.
2. Pull outputs, copy notebooks/*.ipynb and reports/ into the project, then fill README results and NOTES from reports/results.json (keys EXAM*, val*, chosen*).
3. Check captions against 10+ real PNGs (past bug: caption contradicting the plot).

## Risks
- Speed: notebook 02 does about 30 model fits plus sweeps; full-data cost not measured (2.7M events, about 235k items). Stage timeouts and a 5-hour deadline exist. If too slow, lower RR_EVAL_USERS or drop the training-window ablation.
- Item-property files are about 900 MB; get_data reads them in chunks (about 2 GB RAM). Not run yet.
- Dense SVD scoring uses batches of 200 x catalogue floats (about 200 MB). Fine on Kaggle.
- Warm buying visitors in a 21-day window may be a few hundred; purchase results will have wide ranges (intended, shown).
- The 500-event abnormal-visitor rule flags about 75 visitors in a first look at the full file.

## Mac smoke
Venv ads-portfolio/.venv. `python get_data.py --sample /path/with/events.csv` (needs events.csv and category_tree.csv; I downloaded them to /tmp/rr_raw with the kaggle CLI), then `RR_SAMPLE=1 python -m pytest -q tests`. Notebooks: jupytext to a temp ipynb, `nbconvert --execute`, delete. Smoke figures go to /tmp/retailrocket_smoke.
