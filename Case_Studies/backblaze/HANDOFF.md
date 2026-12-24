# Handoff: Backblaze Drive Stats (issue #17, branch case/backblaze)

## State
Full Kaggle run finished (2026-12-24): every stage ok, 3,698 s in total (data stage 2,601 s, notebooks 00 to 03 took 34, 70, 84 and 54 s, report 8 s), 57 figures. Real counts: 327,906 drives, 2,128 failures, 1,555,741 kept rows, 302 failing exam drives. Reports and executed notebooks are committed in `reports/` and `notebooks/*.ipynb`. README results are filled from `reports/results.json`.

The committed figures and captions come from the run BEFORE the code fixes listed in NOTES.md ("Code fixed, awaiting rerun"). Seven tests pass in sample mode; the notebooks were not rerun after the fixes.

## Next steps for the lead
1. Rerun on Kaggle with the current branch head (the data stage is 2,601 s again; set a stage timeout of at least 3,600 s for it). Watch for: weekly alert chart (figure 45) now ends at the last date with healthy rows; development dollar figures (figure 40) roughly 6.7 times lower than the old $149,595 per 1,000 drive-years; exam average precision for the any-of-five rule the same in figures 41 and 42.
2. After the rerun the exam numbers, the chosen alert budget and the frozen threshold can all move. Refresh README Results and the NOTES numbers from the new `results.json`, then re-open at least 12 figures against `captions.json`.
3. Read the Cox cross-check printout in notebook 01. If lifelines is the one that diverges, the hand fit stands; if the hand fit diverges, fix `cox_fit` before quoting hazard ratios.
4. Optional: more quarters give more exam failures and narrower ranges (`BB_QUARTERS`), at about 1 GB download and 20 minutes of data stage per quarter.

## Assumptions to keep in mind
- `MIN_DRIVES` (500) and `SMALL_DAYS` (20,000) are my choices. The SMART 9 age clock held (the figure shows about 24 hours added per day for 99% of drives).
- Cost prices ($1,500 surprise, $150 early swap) are my assumptions, labelled in notebooks 02 and 03.
- The raw download (about 2 GB) lives on Kaggle only. Nothing from `data/` is committed.

## Smoke on the Mac
`python get_data.py --synthetic` writes to /tmp/backblaze_smoke/data. Run notebooks with `BACKBLAZE_SAMPLE=1` (jupytext to a temp ipynb inside notebooks/, nbconvert --execute, delete it). Figures go to /tmp/backblaze_smoke/reports, never the repo.
