# Criteo uplift: working notes

Decisions and pitfalls, in the order they came up. Findings (numbers) are taken from `reports/results.json` of the latest full Kaggle run.

## Design decisions
- **Outcome for modelling:** visit is the main outcome (about 4.7% rate on the dataset card, enough events). Conversion (about 0.3%) gets three learners and the money story, reported with wide ranges.
- **Exposure is excluded from the features.** It is decided after the random assignment, so using it would leak treatment. Claims use the assigned-group (intention-to-treat) effect. The per-exposed-user number in notebook 1 needs an extra assumption and is labelled.
- **Split:** fixed random half for development, fixed random half sealed as the exam. `data.dev()` is the only loader notebooks 0 to 2 use. `data.open_exam()` appears only in notebook 3 (a test scans the notebook sources) and writes `exam_opened.txt`.
- **Random split, since the file has no timestamp.** Notebook 0 checks file order for trends.
- **Metric:** AUUC = area between the Qini curve and the random line, shown as extra outcomes per 1,000 users averaged over every possible budget. Ties in scores are broken at random.
- **Bootstrap:** Poisson(1) weights on exam users, the same weights for every model so differences are paired. 200 redraws by default.
- **Class transformation** is weighted with 1/e for treated and 1/(1-e) for control (e = treated share); an unweighted copy is in the ablation.
- **SHAP** is computed on a LightGBM stand-in fitted to copy the final score on development users, because the score is built from several models. Fidelity (correlation and rank correlation on 20,000 exam users) is printed in the caption.
- **Money story ranking** is fixed by a development-data rule before the exam: whichever of the visit-trained and conversion-trained rankings scored higher conversion AUUC in notebook 2. The best share is also chosen on one exam half and measured on the other, to show how much a same-data pick flatters itself.
- **Assumed money numbers** (value per conversion 10, cost per ad 0.008, per 100,000 users) are placeholders and are swept over cost multiples in a heatmap. They are not facts about Criteo.

## Pitfalls met while writing (guards in the code)
- `Series.diff` is a method, so a decile table column called `diff` must be indexed as `tab["diff"]`.
- Newer matplotlib renamed the `labels` argument of `boxplot`; the code sets tick labels after the call.
- Another agent overwrote `/tmp/run_nb.sh`, so smoke tooling lives in `/tmp/criteo_tools` and smoke outputs in `/tmp/criteo_smoke`.
- Single-class or empty groups: `effect()` returns NaN when a group has no treated or no control users, `_p()` returns zeros when a model saw one class only, and error bars are clipped at zero.
- A learner tuned on the same folds it is judged on can look better than it is. Tuning uses development folds and the exam removes that bias (stated in notebooks 2 and 3).

## Findings
Taken from `reports/results.json` of the latest full Kaggle run (619 s in total, with the tie fix). The numbers match the run before it, because the seeds are fixed; only plot code and timings changed.

- Design held: balance max |SMD| 0.044, propensity AUC 0.507, exposure 3.6% treated and 0% control, placebo z 16.9 against a largest shuffled value of 3.92.
- Exam scoreboard (AUUC per 1,000 users): X-learner 3.74, S-learner 3.63, response model 3.51, S-logistic 3.36, T-learner 3.34, best single feature 3.29, class transform 2.75, random 0.22. Single ranges overlap among the top five learners and the baselines; class transformation sits lower. The development pick (S-learner, 3.63) was not the exam top (X-learner, 3.74). The paired bootstrap (figure 47) puts the S-learner clearly ahead of the response model, the best single feature, class transformation and random, and level with the T-learner, S-logistic and X-learner; the lead over the response model is small, so the simple rival is close.
- Class-transform weights scored lower with the 1/e weights (1.84) than without (2.97). Noted as a result, with a fold spread of 0.66.
- Heterogeneity: 11 of 12 features pass the Bonferroni line (H6 confirmed, f11 is the one that does not); baseline visit rate and effect across 48 segments have rank correlation +0.79; partial dependence agrees with the measured bins for 4 of the 4 features that have a usable curve (f5 and f11 have too few distinct grid values).
- Decile balance: treated share stays within 1.44 points of 85.0% (chance about 0.13). Gaps are real and small, in line with max |SMD| 0.044.
- Conversion rankings have wide ranges (few events per decile); the visit-trained ranking was used for the money story (dev conversion AUUC 0.538 against 0.381 for the conversion-trained one).
- Money story: best share 25% (693 per 100,000) against 250 for everyone and 671 on the split-half check. Ranges of the targeted options overlap the range for everyone. Break-even ad cost for treating everyone is 0.0105 (assumed value 10). All assumptions.
- Stability: top learner won 4 of 10 re-splits, rank correlation between re-splits 0.51, top-10% overlap 53%. One shuffled-label T-learner run reached AUUC 2.48, so a single run proves little.

## Tie bug found earlier (fixed, checked in the rerun)
`rank(method="first")` broke ties in feature values by row position. The dataset file is stored in blocks whose treated share runs from 0% to 100% (figure 7), so cells of features with many repeated values mixed file order into the groups. Symptoms were a treated share per decile off by up to 71 points (figure 8), a visit effect of -36 points in f11 quartile 1 (figure 19), nan slope and nan rank correlations (figures 59 and 64), and flat partial dependence for f5 and f11. Fix: `qbin` in `src/uplift.py` splits ties at random, empty segments are skipped and printed, partial dependence uses the full range of each feature, and the plots use `tight_layout`.

Checked in the latest rerun: figure 8 stays within 1.44 points of 85.0% (small real gaps, caption says so), figure 19 has no negative effects and f11 is flat near the overall 1.07 points, figures 20 and 21 have clean values (11 of 12 features pass, rank correlation +0.79), figure 59 has a finite slope (1.68) and figure 64 has curves for f6, f2, f8 and f9. Verdict H6 is confirmed with the fixed code.

## Open plot defects
* Figure 64: f5 and f11 have only a few distinct values (the histograms in figure 3 show most users on one value), so their partial dependence curves are flat lines at one point. This is a property of the data. The caption says "n/a (too few distinct values for a curve)".
* Figure 64: the legend in the f8 panel sits on top of one measured dot. Cosmetic; not changed, so no rerun is waiting.

## Run time (Kaggle CPU, latest run)
Data 39 s, notebook 0 13 s, notebook 1 36 s, notebook 2 173 s, notebook 3 220 s, report 4 s, whole run 619 s including the smoke pass. Notebooks 0 and 1 meet the 60 s target. Notebooks 2 and 3 are speed-up candidates: cut `CRITEO_TUNE_N`, `CRITEO_BOOT` or the learner grid if a faster rerun is wanted (notebook 2 fits five learners over tuning, out-of-fold, ablation, stability and placebo runs; notebook 3 runs the 200-redraw bootstrap, the money sweeps and SHAP).

## Known cosmetic defects (found by an edge-clipping scan of every figure)
Axis labels run past the picture edge in: Figure 10 (y label cut at the top edge) and figure 15 (right panel's y label cut). The numbers and captions are fine; the labels need shortening in the plotting code and a rerun. Not fixed yet.
