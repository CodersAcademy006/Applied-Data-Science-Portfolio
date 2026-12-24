# Handoff: Backblaze Drive Stats (issue #17, branch case/backblaze)

## State
Code complete and smoke-tested on a made-up frame (Mac): 7 tests pass, all four notebooks run (smoke seconds: 00 about 2, 01 about 4, 02 about 8, 03 about 4), 57 figures, build_report.py works on the smoke output. NOT run on real data and NOT run on Kaggle. README results are TODO-after-run.

## Next steps for the lead
1. Data stage time. Default quarters `Q1_2025,Q2_2025` (about 2 GB, two passes over about 181 csv files). Expect 15 to 30 minutes in `get_data.py` (stage timeout 6000 s). Env `BB_QUARTERS=Q1_2025` gives one quarter, but then the time split is short. More quarters give more failures in the exam.
2. Push the kernel: copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a temp dir, set the id owner to the account in use, `kaggle kernels push -p .`. The runner clones `case/backblaze`, smokes every notebook on the synthetic frame, then runs everything on real data (internet on). It pip-installs jupytext, reportlab, shap, lightgbm, lifelines.
3. After the run: pull `out/`, copy `reports/` and executed notebooks into the project, open real PNGs and check every takeaway against its figure, fill README results and NOTES findings from `reports/results.json`.

## Verify on real data (smoke cannot show these)
- Memory in notebook 01: it loads the kept day table (about 1.4M rows, 60 to 80 columns) and builds a few float64 frames. Fine on Kaggle, heavy on a Mac.
- The Cox fit in 01 builds an n x p^2 matrix for about 300k drives; stage timeout 600 s. If slow, subsample healthy drives.
- `MIN_DRIVES` (500) and `SMALL_DAYS` (20,000) are assumptions. The exam may hold only a few hundred failures, so ranges can be wide.
- The SMART 9 age check assumes about 24 hours per calendar day; the figure reports the share that does.
- Column names assumed: `smart_N_raw` and `smart_N_normalized` as in the 2025 files.
- Cost prices ($1,500 surprise, $150 early swap) are my assumptions, labelled in notebooks 02 and 03.
- The chosen model family is whichever wins on development folds (may be logistic regression); notebook 03 interprets the boosted trees either way.

## Smoke on the Mac
`python get_data.py --synthetic` writes to /tmp/backblaze_smoke/data. Run notebooks with `BACKBLAZE_SAMPLE=1` (jupytext to a temp ipynb inside notebooks/, nbconvert --execute, delete it). Figures go to /tmp/backblaze_smoke/reports, never the repo.
