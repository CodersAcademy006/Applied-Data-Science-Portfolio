MODE: LIGHT (the full file, about 120 MB, fits the Mac with one thread; kaggle/ files are written anyway). Branch case/stackoverflow_survey, issue #21. No PR opened.

# Handoff: Stack Overflow Developer Survey case study

## What exists
- get_data.py (curl; `--sample` makes a 10,000-row real-data smoke file; no raw data is committed), src/data.py, features.py, models.py, survey.py, tests/test_smoke.py (8 tests).
- notebooks/00..03 as jupytext percent .py: 75 figures in smoke mode, every takeaway an f-string over computed values.
- build_report.py (report.html + report.pdf), kaggle/runner.py + kaggle/kernel-metadata.json (id srijan1upadhyay/stackoverflow-survey-case-study, private, CPU, internet on).
- README with TODO-after-run markers only for result numbers, NOTES.md for the failure log.

## Smoke results (Mac, 9,638-row real sample from the first 45 MB of the real file, one thread)
- 00 about 50 s (includes the one-off option-column build, cached afterwards), 01 about 10 s, 02 about 20-30 s, 03 about 20 s. 75 figures, no error cells, build_report.py works on the smoke output. pytest: 8 passed.
- Smoke metrics come from a 10k sample and mean nothing; only the code paths were checked.

## Next steps for the lead
1. Copy kaggle/runner.py and kernel-metadata.json to a temp dir, set the owner id to the account in use, `kaggle kernels push`. The runner smokes ALL four notebooks on a real sample first and collects every failure, then runs the full file.
2. Pull out/notebooks and out/reports into the study folder. Open real PNGs and check each takeaway against its picture.
3. Fill the README results table from reports/results.json and write findings and failures into NOTES.md.
4. Open the PR from case/stackoverflow_survey when ready.

## Risks to check on the full file
- Full data triggers cases the sample does not show: single-respondent countries, rare categories, empty groups. Plots skip groups under 15 to 30 people on purpose.
- Notebook 03 reads decisions from reports/results.json written by 02, so run the notebooks one at a time in order.
- The policy choices in 02 depend on computed spreads; read those captions after the run.
- The data URL (a 2026 folder in the StackExchange/Survey repo) may move; get_data.py asserts only loose size and row counts.

## Gotchas
- Python urllib SSL fails on this Mac, get_data.py uses curl. Do not use `timeout` on macOS.
- The raw file starts with a byte-order mark: read it with `encoding="utf-8-sig"`.
