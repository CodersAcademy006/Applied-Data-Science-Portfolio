HEAVY mode: audio decoding of 2,000 clips, augmentation copies and a CNN. Run on the Kaggle CPU runner; the Mac only smokes.

# Handoff: ESC-50 case study (issue #18, branch case/esc50)

## Status
Code complete and smoked on a real 100-clip sample (10 classes x 10 clips, 2 per fold) on the Mac. Not run on the full data. No Kaggle command was run. No PR opened.

## Files
- get_data.py (full zip or `--sample`), src/ (audio, data, models, cnn, plots), tests/test_smoke.py (5 tests, real-sample test inside), notebooks/00-03 as jupytext .py, run_notebooks.py, build_report.py, kaggle/runner.py, kaggle/kernel-metadata.json (id srijan1upadhyay/esc50-case-study, private, CPU, internet on).

## How the runner works
1. Clone branch case/esc50. pip install jupytext reportlab shap (torch is preinstalled on Kaggle).
2. `get_data.py --sample` (100 real clips by curl from raw.githubusercontent.com), pytest, then `run_notebooks.py --smoke` runs ALL four notebooks (CNN for 2 epochs) and lists every failure. If anything failed the full run is not started; read smoke_status.json and run_log.txt in out/.
3. `get_data.py` full (about 600 MB zip from GitHub), `run_notebooks.py --full`, `build_report.py`. Outputs in /kaggle/working/out: executed notebooks, reports/, smoke_reports/, run_log.txt, status.json.
4. Deadline 6 h, notebook limit 90 min each, per-stage timeouts. Env: ESC_JOBS and CNN_THREADS = CPU count, CNN_EPOCHS (default 25), CNN_SECONDS (default 900 per CNN training).

## Next steps for the lead
1. Copy kaggle/runner.py and kernel-metadata.json to a temp dir, push, wait, download output.
2. Copy out/notebooks and out/reports into Case_Studies/esc50, fill README and NOTES TODO-after-run markers from reports/results.json.
3. Read every caption against its figure (about 70 figures). Open the PR.

## Smoke results (Mac, sample, one thread)
Real 100-clip sample, one thread: 00 8 s, 01 9 s, 02 13 s, 03 7 s (about 40 s total), 5 of 5 tests pass, build_report.py builds html and pdf from the smoke output (64 figures; metrics on 100 clips are noise, only the code path is checked). CNN branch skipped on the Mac (no torch in the venv).

## Checks not run
- Full-data run, full figure set (second waveform and spectrogram galleries only appear with more than 25 classes), CNN training (torch is not in the project venv and the Mac was told not to train networks; the net was only shape-checked with a 2-clip forward pass; Kaggle smoke trains it for 2 epochs first).
- The published human accuracy figure is not quoted anywhere; add it from the dataset page if wanted.

## Known risks
- Feature decoding is about 0.1 s per clip single thread: about 3.5 min for 2,000 clips with one job, under 1 min with 4.
- Notebook 02 builds augmentation copies (3 x 1,600 clips) plus noisy fold-4 copies; notebook 03 builds noisy exam copies. All cached under data/cache.
- `shap.LinearExplainer` output shape differs between shap versions; the code handles list and array forms, but check notebook 03 first if it fails.
- If the best development model is a forest, the SVM/LR tuned values are still stored in chosen.json and used for the comparison rows.

## Gotchas
- Never use `timeout` on macOS. python urllib SSL fails on some Macs: get_data.py uses curl.
- Smoke output goes to /tmp/esc50_smoke; `run_notebooks.py --smoke` wipes that folder at start.
