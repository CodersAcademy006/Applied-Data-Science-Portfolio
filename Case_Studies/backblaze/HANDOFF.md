# Handoff: Backblaze Drive Stats (issue #17, branch case/backblaze)

## State
Full Kaggle rerun finished (2026-12-24): every stage ok, 3,827 s in total (data stage 2,857 s, notebooks 00 to 03 took 32, 67, 64 and 42 s, report 6 s), 57 figures. Real counts: 327,906 drives, 2,128 failures, 1,555,741 kept rows, 381 failing exam drives, 179,555 exam rows. Reports and executed notebooks are committed in `reports/` and `notebooks/*.ipynb`. README results are filled from `reports/results.json`.

The committed figures and captions come from the Kaggle rerun that included the first round of fixes. A second round of small plotting fixes (NOTES.md, "Plotting fixes made after reading the new figures") is in the notebook `.py` files only. Seven tests pass in sample mode; the notebooks were not rerun after the second round.

## Next steps for the lead
1. Rerun once more on Kaggle to refresh figures 35, 41, 43, 45, 56 and the notebook 01 Cox printout (plotting fixes listed in NOTES.md). The data stage is 2,857 s; keep a stage timeout of at least 3,600 s for it. Check: figure 41 dot colours match line colours; figure 45 right axis label is complete; the lifelines retry prints a converged fit.
2. If the lifelines fit still diverges on the subset, the hand fit stands (it matches lifelines on made-up data to three decimals and matches the full-data hazard ratios); otherwise compare both log-likelihoods.
3. Optional: log-scale the counters before the logistic regression so SHAP pushes stay in a readable range.
4. Optional: more quarters give more exam failures and narrower ranges (`BB_QUARTERS`), at about 1 GB download and 20 minutes of data stage per quarter.

## Assumptions to keep in mind
- `MIN_DRIVES` (500) and `SMALL_DAYS` (20,000) are my choices. The SMART 9 age clock held (the figure shows about 24 hours added per day for 99% of drives).
- Cost prices ($1,500 surprise, $150 early swap) are my assumptions, labelled in notebooks 02 and 03.
- The raw download (about 2 GB) lives on Kaggle only. Nothing from `data/` is committed.

## Smoke on the Mac
`python get_data.py --synthetic` writes to /tmp/backblaze_smoke/data. Run notebooks with `BACKBLAZE_SAMPLE=1` (jupytext to a temp ipynb inside notebooks/, nbconvert --execute, delete it). Figures go to /tmp/backblaze_smoke/reports, never the repo.
