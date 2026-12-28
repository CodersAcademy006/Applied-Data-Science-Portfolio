# Handoff: 2015 flights case study (issue #19, branch case/flights)

## Status: code complete, smoke-tested, NOT run on real data
- Data code: `get_data.py`, `src/data.py` (code repair, clocks, aircraft chain, airport state, weighted sample), `src/features.py` (feature groups, leak table, rule tables), `src/models.py`, `src/synth.py` (made-up frame, smoke only), `tests/test_smoke.py` (7 tests pass).
- Notebooks (jupytext percent .py in `notebooks/`): 00 what exists when, 01 audit and 12 hypotheses, 02 baselines and models, 03 exam and interpretation. 73 figures in smoke mode, each with a takeaway built from computed values.
- `build_report.py` works on smoke output (`python build_report.py /tmp/flights_smoke`). `kaggle/runner.py` + `kaggle/kernel-metadata.json` (id srijan1upadhyay/flights-case-study, private, CPU, internet on, dataset_sources usdot/flight-delays).
- README and NOTES.md carry TODO-after-run markers. No result number is written anywhere yet.

## Smoke was done on a MADE-UP frame
The real file is 560 MB and was never downloaded to the Mac. `python get_data.py --synthetic` (with `FLIGHTS_SAMPLE=1`) builds a 54k-row frame with the real columns and quirks (HHMM clocks, empty cells for cancelled flights, delay causes only when 15+ late, numeric airport codes from October on, storm days). Every code path ran on it, including the code repair, chain, airport state, all models, SHAP. Metrics from it are noise. Brute-force tests check that chain and airport features only use events that finished before T-2h.

## Next steps for the lead
1. Push the kernel: copy `kaggle/runner.py` and `kernel-metadata.json` to a temp dir, set the id owner to the account in use, `kaggle kernels push -p .`. The dataset `usdot/flight-delays` must be attachable by that account (the runner finds `/kaggle/input/*/flights.csv`).
2. The runner clones the branch, runs smoke on made-up data (get_data --synthetic, pytest, all four notebooks as scripts), stops if smoke fails, then runs `get_data.py` on the real file and the four notebooks with jupytext + nbconvert, then `build_report.py`. Outputs: `/kaggle/working/out/{reports,notebooks,run_log.txt,status.json,population.json,junk_codes.parquet,model_config.json}`.
3. Copy `out/notebooks` and `out/reports` into `case_studies/flights/`. Open the real PNGs and check each takeaway against its picture (past bug: a caption claiming a trend the numbers contradict). Captions are computed, but a few comparisons use fixed thresholds.
4. Fill README "Results" and "Limits" and NOTES.md from `reports/results.json` (keys `EXAM ...`) and the H1 to H12 verdict lines. Add any failure with its guard to NOTES.md.
5. Check `reports/airport_error_table.csv` and `rule_table_airline_hour.csv` exist.

## Things to watch on the first real run (my guesses, unverified)
- **Runtime.** Notebooks were written for about a minute each in smoke mode (2 to 4 s as scripts, 5 to 7 s through nbconvert). On 1.1M real rows expect minutes: get_data several minutes (5.8M-row groupbys), notebook 02 the longest (about 40 LightGBM fits on up to 60,000 rows, plus 3 quantile models and the cancellation folds), notebook 03 includes 3 day-bootstraps of 200 draws. Caps: `FLIGHTS_CV_CAP` (default 60,000 rows per experiment fit), `FLIGHTS_FINAL_CAP` (400,000), `FLIGHTS_RATE` (0.05), `FLIGHTS_JOBS`.
- **Numeric airport codes.** The repair assumes the same scheduled flight (airline, flight number, scheduled minute, distance) appears with letters earlier in the year. Notebook 00 reports how many numbers were repaired and how many rows stay numeric. If many stay numeric, the hub filter misses hub rows in the exam months and the weights check in notebook 00 will show it.
- **Sample size.** Expect about 0.87M hub rows plus about 0.25M other rows. If notebook memory is a problem lower `FLIGHTS_RATE`.
- **Cancellations on the exam.** November and December have few storms, so few cancellations; the bootstrap range on "caught in the riskiest 1%" may be wide. That is a finding, not a bug.
- **Quantile models** are fitted on January to September (notebook 02) and reloaded in 03 from `data/models/quantile_models.joblib`. Run notebooks in order in one working copy; they share `data/models/` and `reports/captions.json`.
- **Exam marker.** Notebook 03 writes `data/models/exam_opened.txt`; a second run only prints a note (nothing is tuned on the exam).

## Decisions (also commented on issue #19)
- Prediction moment 2 hours before scheduled departure. Time zone gap per flight is read from the file itself (scheduled clock difference minus scheduled block time), so no outside time-zone table is needed.
- Weighted sample (hubs weight 1, rest weight 20). Chain and airport features built on all rows before sampling.
- Splits by month blocks; experiments use three forward folds; cancellations use month-blocked folds (Feb, Jul, Sep held out) because forward folds never see a winter storm; the exam stays forward.
- Quantile range calibrated by a conformal offset from 16-31 October, judged on 1-15 October.
- Baseline to beat: simple rule tables, best one chosen on October.

## Mac gotchas
Venv `ads-portfolio/.venv`. Smoke: `FLIGHTS_SAMPLE=1 python get_data.py --synthetic`, then `cd notebooks && FLIGHTS_SAMPLE=1 MPLBACKEND=Agg python 00_what_we_have.py` (and 01, 02, 03 in order). Figures go to `/tmp/flights_smoke`. No `timeout` command on macOS.
