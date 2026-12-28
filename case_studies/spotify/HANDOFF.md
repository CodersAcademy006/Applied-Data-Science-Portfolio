# Handoff: Spotify Tracks case study (issue #26, branch case/spotify)

## Status
Code complete, nothing run on the full data yet. Smoke (SPOTIFY_SAMPLE=1, 13,708 rows from 1 in 8 artists, n_jobs=1) passes: 5 tests, all four notebooks execute, 81 figures, build_report.py makes report.html and report.pdf.

## Next steps for the lead
1. Copy `kaggle/runner.py` and `kaggle/kernel-metadata.json` to a temp dir, push as private kernel `srijan1upadhyay/spotify-case-study` (CPU, internet on, dataset source `maharshipandya/-spotify-tracks-dataset`; if that slug is rejected, remove it, the runner then fetches the Hugging Face parquet through curl). The runner smokes every notebook first, then runs in full with a 5 hour deadline.
2. Pull `out/` back: `notebooks/*.ipynb` and `reports/` into `case_studies/spotify/`.
3. Open real PNGs and check each takeaway against its figure (captions are computed, but eyeball at least the exam figures).
4. Fill the README "Results in plain words" from `reports/results.json` (keys beginning EXAM), update NOTES.md with any new failure.
5. Do not open a PR unless asked.

## Time and size expectations (not measured on full data)
- Smoke on the Mac: 00 about 5 s, 01 about 19 s, 02 about 133 s, 03 about 74 s (about 4 minutes in total).
- Full run will be slower: notebook 02 uses 25% of artists for popularity experiments and 15% for genre (`FR`, `FRG` at the top of the notebook); notebook 03 fits the 114-class models on all dev rows (about 90,000). If 02 or 03 exceeds an hour on Kaggle, lower `FRG` or the tuning grids; per-stage timeouts will end the run and keep outputs.
- Bootstrap draws: `SPOTIFY_BOOT` (default 200 full, 20 smoke).

## Known risks
- Full-data behaviour of the 114-class boosted models is untested (smoke showed the learning-rate collapse at 0.12, fixed at 0.1). Check that "boosted trees, flat" beats "nearest average sound" in the 02 genre table; if not, something diverged.
- The t-SNE stage has a 400 s limit; it runs on a 6,000 row sample.
- Sample-mode numbers are noise; only the code path is checked.

## Gotchas
- macOS has no `timeout`; python urllib SSL fails on some Macs, get_data.py uses curl.
- Notebooks 02 and 03 share `data/chosen.json` (written by 02, read by 03), so run them in order.
- Notebooks write captions/results into `reports/` (or /tmp/spotify_smoke in sample mode); run one at a time because they share `captions.json`.
