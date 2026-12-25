# Diabetes readmission: working notes

Short version of what I found, in the order I found it. The notebooks hold the evidence.

## Data oddities (notebooks 00 and 01)
- The usual empty-cell check finds nothing, because missing values are written as `?`. Weight is `?` in 96.9% of rows, medical specialty 49.1%, payer 39.6%, race 2.2%.
- `A1Cresult` and `max_glu_serum` contain the text `None` (test not done). Reading the CSV with pandas defaults turns that into a missing value, so I read every cell as text.
- All 1,652 stays that ended in death are labelled `NO` (never returned). Hospice stays return 5.6% of the time against 11.4% for everyone else. Both groups were removed (2,423 stays, plus 3 with invalid gender), leaving 99,340 stays.
- 71,518 patients own the 101,766 stays. 23% of patients appear more than once and they make up 46% of the rows (busiest patient: 40 stays).
- Only 11.4% of clean stays are a 30-day return. Always answering "no return" would be right 88.6% of the time, which is why accuracy is not used.

## What goes with a return (notebook 01)
- Earlier inpatient stays are the clearest clue: 8.6% return with none, 13.3% with one, 37.1% with five or more. After adjusting for everything else the odds ratio is 1.40 per one standard step (range 1.38 to 1.42).
- Discharge to another institution (18.1%) or a nursing/rehab facility goes with more returns than home (9.3%).
- Medication change shows 12.0% against 11.6% for unchanged. That is a sign of who is sick, since doctors change drugs for sicker patients.
- Two of my guesses were wrong. Diabetes as the main diagnosis ranks 2nd, behind the supplementary V/E codes. Age is a weak clue (11.9% for 60 and over against 10.3% below).
- The 5-or-more-drugs bar (3.2%) is a tiny group with a very wide range.

## Models (notebook 02)
- Practice PR-AUC (5-fold, by patient): LightGBM 0.221, logistic regression 0.208, one-line rule 0.141, base rate 0.113. LightGBM won all five folds against logistic regression, by 0.014 on average (fold sd 0.012).
- Splitting by row (so one patient can sit on both sides) changed PR-AUC by only +0.002. I expected a bigger leak. Possible reason: with weak clues the model has little to memorise. The patient split stays, since it is the safe choice.
- Keeping died and hospice stays moved ROC-AUC by -0.002 (my guess of an increase was wrong).
- Class weights did not help (PR-AUC -0.003 with full balancing) and wrecked the Brier score (0.096 to 0.223). Final weight is 1.
- Tuning grid (leaves by trees) spans 0.013, about one fold sd. Chosen: 31 leaves, 300 trees, CV PR-AUC 0.224. More data would add about 0.003, so the limit is the clues.
- Strongest single group of columns: prior hospital use (dropping it costs 0.045 PR-AUC).
- Flag threshold 0.135 chosen on practice predictions (precision 0.20, recall 0.495, 28.2% flagged).

## Exam and interpretation (notebook 03)
- Exam PR-AUC 0.224 (0.206 to 0.243), practice estimate 0.225. Recall at the fixed threshold 0.493 with precision 0.201. Calibration is already good (ECE 0.006), so Platt scaling changes nothing.
- Who gets missed: with no inpatient stay last year the model catches 22.4% of returners, with 3 or more it catches 98.3%.
- Groups: gender recall 0.50 and 0.48. Age 0.45 (50-59) to 0.53 (70-79). Race 0.35 to 0.53 (Unknown is lowest); the small groups have wide ranges.
- Permutation importance and SHAP agree on the order (rank correlation 0.75): number_inpatient, then discharge destination, then main diagnosis. SHAP values add up to the model output (error 1e-14). Partial dependence for number_inpatient climbs from 0.094 to 0.255.

## Kaggle log
- Run 1 (private CPU kernel, 1,660 s, all 12 steps ok): notebook 00 13 s, 01 29 s, 02 1,364 s, 03 189 s.
- Run 2 (after the figure layout fixes, 1,885 s with the smoke pass of all four notebooks first): notebook 00 12 s, 01 26 s, 02 1,324 s, 03 186 s; every stage ok, zero error cells, results identical to run 1.
- Failure: the first `kaggle kernels push` said "Maximum batch CPU session count of 5 reached" because other kernels filled the quota. Guard: retry every 2 minutes until it is accepted (`/tmp/kpush_retry.sh` style loop), never stop other kernels.
- Failures on the Mac before the run, all caught by smoke runs: read-only array in a correlation heatmap, nested quotes inside an f-string (Python 3.11), an uneven array in a plotting caption. Guard: run `./smoke.sh` for each notebook before pushing.

## Speed: notebook 02 took 22 minutes
Most of the time is cross-validation of many LightGBM and random-forest fits. Where to cut it if it has to run again:
- Tuning grid (12 cells by 5 folds) and ablation (16 fits by 5 folds): run them on 3 folds, or on a 30% sample of practice patients. The grid spans only 0.013, so a smaller sample gives the same answer.
- Model zoo: drop the random forest (150 trees, slowest of the six) from the repeated experiments.
- Learning curve and seed stability repeat many fits; 2 seeds and 4 fractions would be enough.
- Give the Kaggle kernel `NJOBS=4` (already set); a GPU does not help these small trees.

## Open items
- Checked after the second Kaggle run (zero error cells, 1,885 s whole run, report.html and report.pdf present): the captions of figures 20 and 25 now carry the new wording in the executed notebooks too. Figures 4, 6, 14, 25, 26, 33, 48, 49, 50, 54 and 58 read cleanly. Every number in `results.json` is identical to the first run, so no verdict changed.
- Checked in the local rerun on the Mac: figure 29 labels now sit above the whiskers, and the dashed-line labels in figures 9 to 22 are readable. Figure 51 names now sit in the top-left corner, but their connecting lines still cross a little and the bubbles bunch near the middle because both axes run to 100 (cosmetic, left as is).
- The local rerun uses scikit-learn 1.9.1 (see reports/environment.json), so some numbers differ slightly from the earlier Kaggle run (for example exam ROC-AUC 0.671 against 0.666 before). README numbers now come from the local run.
- Run times (Kaggle CPU, second run): notebook 00 12 s, 01 26 s, 02 1,324 s, 03 186 s. The goal is about 60 s each, so 02 (22 minutes) and 03 (3 minutes) are speed-up candidates; the cuts are listed in the Speed section above.

## Speed experiment that was dropped (24 Dec)
I tried running the tuning grid on a quarter of the training patients with 3 folds. Notebook 02 dropped from 451 s to 292 s on the Mac, still far above the 60 s target, and the search picked a different setting (8 leaves, 150 trees instead of 31 and 300) because the grid spans only 0.017 PR-AUC against a fold sd of 0.014. The exam PR-AUC fell from 0.224 to 0.219. A cheaper search that scores lower is not worth it here, so the full grid stays. This notebook is heavy by design (about 100 model fits on 70,000 stays), so it is above the 60 s target on purpose.
