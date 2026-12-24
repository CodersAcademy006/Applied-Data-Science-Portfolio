# Hotel cancellations: working notes

Plain notes in the order I found things. The notebooks have the evidence; this is the short version.

## Notebook 00: reading the raw file
- 119,390 bookings, 32 columns, two hotels (City and Resort), arrivals July 2015 to August 2017. 37.0% were cancelled.
- reservation_status is the target spelled differently (Canceled 43,017 + No-Show 1,207 = all the 1s, Check-Out 75,166 = all the 0s). Pure leak, excluded.
- reservation_status_date is the cancel date for cancelled bookings: 95% of them have it before arrival, 0% of kept ones do. Leak, excluded.
- adr: 1,959 zeros (92% of the Complementary segment, so free stays, kept with a flag), 1 negative (-6.38, dropped), 1 value of 5,400 (next highest 510, dropped).
- Text NULL hides 94% of company, 14% of agent, 488 country cells; children has 4 NA. Agent and company become yes/no flags.
- 403 rows have 0 adults, 180 have no guests at all (dropped).
- Portugal is 41% of bookings, top 5 countries 73%. Lead time 0 to 737 days, 3,148 bookings (2.6%) over a year; kept.
- 2015 has only July to December. Split by time.
- Quick looks before writing notebook 01 (to be tested properly there): car parking spaces are 0 for every cancelled booking, and the assigned room differs from the reserved room for 18.8% of kept bookings against 1.8% of cancelled ones. Both look like information that only exists after the outcome. Non-refundable deposits cancel 99.4% of the time, almost all of them Portuguese group and offline-agent bookings, which smells like a data quirk.

## Run setup
- Mac is short on memory and disk, so only smoke runs (20,000 real rows, one thread, outputs to /tmp/hotel_smoke) happen locally via smoke.sh. Full runs happen on a private Kaggle kernel (kaggle/ folder).

## Notebook 01 (authored, smoke-run on 20,000 rows only, not yet run in full)
- Written: cleaning log, duplicates (31,994 exact twins on the full file, kept, 69% of Groups rows in the smoke sample), single-column AUC leak check, late-info columns (parking, room change, booking changes, special requests) excluded from the main model, ten guesses with computed verdicts, drift by hotel and month on practice data only (2015-2016), mutual information ranking.
- Smoke-run numbers (sample, to be replaced by the full run): Non Refund cancels 99%, which contradicted my guess that deposits cut cancelling.

## Notebooks 02 and 03 (authored, smoke-run on 20,000 rows only)
- 02: baselines, logistic / forest / LightGBM on time-ordered CV (mean and sd), eight one-change experiments, group ablation, 3x3 tuning grid, learning curve, training window, out-of-fold slices. Fold labels had a month-arithmetic bug (December shown as next year), fixed.
- 03: exam opened once; exam also scored without twin rows and without any copy in practice; drift by month and column; subgroup AUC and gap; worst mistakes; calibration with isotonic fix learned on practice; cost view with assumed G=80 and C=150 (threshold chosen on practice only, 16-cell sensitivity); permutation importance, SHAP, dependence; deposit by year.
- Smoke finding: Non Refund bookings cancel about 100% and fill the top-scored decile, so headline numbers are also given without them. No causal claim about deposits.

## Kaggle failures and guards
- Push of the private kernel failed with "Maximum batch CPU session count of 5 reached" (five sibling kernels running on the same account). Guard: retry the push later; the runner is self-contained (smoke of all four notebooks first, 3 hour deadline, per-step timeouts, outputs copied in a finally block). Not yet run, so no full numbers exist.

## Full run (Kaggle, about 10 minutes, all four notebooks ok)
- 54 figures. Exam AUC 0.837, practice CV 0.840, PR-AUC 0.787. Without Non Refund bookings exam AUC is 0.779 and the example money view drops from 8,563 to 515 per 1,000 bookings.
- Caption fixes after the run: the training-window caption said older bookings help while the 3-month window scored higher (0.859 against 0.840), so it now reports the gap against the fold spread. The score-decile caption quoted a "369 times" ratio that came from a 0% bin; it now points at the Non Refund effect. The group label "lb" became "lead time" in the subgroup-gap caption (artifacts only, the .py still prints the short label).
- Logistic regression has better Brier and log loss than LightGBM at about the same AUC.
- I opened 5 of the 54 PNGs against captions (24, 33, 45, 47, 54). They matched.
- Speed: notebook 02 took about 520 s. Planned cut: smaller grids, tune on a sample.

## Known cosmetic defects (found by an edge-clipping scan of every figure)
Axis labels run past the picture edge in: Figure 47 (the net-value y label is cut at the top). The numbers and captions are fine; the labels need shortening in the plotting code and a rerun. Not fixed yet.
