# HANDOFF: acs_pums (issue #24, branch case/acs_pums)

**Mode: LIGHT.** The full Pennsylvania 2024 file is 134,347 rows x 120 kept columns (about 43 MB in memory with 80 float32 replicate weights), so every notebook can run on a laptop with one thread. Kaggle files are also written.

## Status
Code complete. Tests and all four notebooks pass in smoke mode on a 10,000-row real sample. No full-data run done, nothing pushed to Kaggle, no PR opened.

## Next steps for the lead
1. Optional local full run: `python get_data.py` (downloads 23 MB), then notebooks 00 to 03 in order (jupytext + nbconvert, see README), then `python build_report.py`.
2. Or Kaggle: copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a temp folder, `kaggle kernels push -p .`. The runner clones the branch, smokes every notebook on the sample and lists all failures in `status.json` (`smoke_failures`) before the full run.
3. Read `reports/results.json`, check captions against a few PNGs, fill the TODO-after-run markers in README.md and NOTES.md, add failures to NOTES.md.
4. Open the PR when ready.

## Smoke
`ACS_SAMPLE=1 .venv/bin/python -m pytest -q tests` and notebooks via jupytext + nbconvert (kernel adsp). Smoke figures go to `/tmp/acs_smoke`. The smoke sample is whole households (1 in 7 hash bucket), at most 10,000 rows; its results are noise, only the code path counts.

## Known risks
* `JWAP` (arrival time) is read as 5-minute slots from midnight; notebook 1 prints a computed check of the peak time.
* Occupation and industry group boundaries come from the Census code ranges written from memory in `src/features.py` (OCC_EDGES, IND_EDGES); check them against the 2024 data dictionary if a group looks odd.
* Smoke exam has too few rows for race slices (only White passes the 40-row rule); the full file has more groups.
* The $4 to $400 hourly rule and the worker definition are choices; counts are printed in notebook 1.
* Notebook 1 reads only the 80% development households, so its ranges are a little wider than a full-file number.
