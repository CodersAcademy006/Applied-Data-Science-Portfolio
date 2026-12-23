# Handoff: hotel cancellations case study (issue #12)

Branch: case/hotel-cancel. Folder: Case_Studies/hotel_cancel. Venv: /Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv

## Done (all pushed)
- get_data.py, src/data.py, src/features.py, src/models.py, tests/test_smoke.py, smoke.sh (one notebook on 20,000 rows, outputs in /tmp/hotel_smoke).
- Notebooks as .py (jupytext percent format): 00 (6 figures), 01 (16), 02 (12), 03 (20). All four smoke-run OK on 20,000 real rows (48 figures in the smoke folder for 01-03, 54 with 00). Figures from 01 were opened and two captions fixed.
- build_report.py (writes reports/report.html and report.pdf), kaggle/run_all.py and kaggle/kernel-metadata.json (private kernel srijan1upadhyay/hotel-cancel-full, dataset jessemostipak/hotel-booking-demand attached).
- Design decisions: time split (practice = arrivals to 2016-12-31, exam = 2017), booking-time columns only, leaks excluded (reservation_status, status date), late info excluded (assigned room, booking changes, parking, special requests), duplicates kept and checked on the exam, example costs G=80 and C=150 labelled as assumptions, no causal claim about deposits.

## Not done
- The Kaggle kernel could not start: "Maximum batch CPU session count of 5 reached" (sibling agents hold the five slots). A background loop retried the push every 150 s.
- No full run yet, so no executed .ipynb for 01-03 in the repo, and report.html / report.pdf / README.md are not final.

## Next commands
1. `cd Case_Studies/hotel_cancel/kaggle && kaggle kernels push -p .` (retry until a slot frees up). Then `kaggle kernels status srijan1upadhyay/hotel-cancel-full`.
2. `mkdir /tmp/hotel_out && kaggle kernels output srijan1upadhyay/hotel-cancel-full -p /tmp/hotel_out`; read out/runlog.txt first.
3. Copy out/*.ipynb into notebooks/, out/reports/* into reports/ (figures, captions.json, results.json, report.html, report.pdf). Delete /tmp/hotel_out.
4. Open several PNGs in reports/figures and check each against its caption in captions.json; fix wrong captions in the .py notebooks and rerun on Kaggle if needed.
5. Write README.md from results.json, update NOTES.md with the real numbers and any Kaggle failure plus its guard, commit, push, comment on #12.

## Known problems
- Non Refund bookings cancel about 99 to 100 percent and dominate the top-scored bookings, so headline numbers are also reported without them (EXAM AUC without Non Refund bookings).
- 31,994 exact duplicate rows are kept; exam duplicate views are in notebook 03.
- data/hotel_bookings.csv is still on the Mac (gitignored, 16 MB). Trash it when done.
