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
Taken from `reports/results.json` of the latest full run, on the Mac (24 Dec, 4 + 18 + 184 + 105 s). This run's numbers differ from the earlier Kaggle runs even though the sample file and seeds are the same (the Mac has a newer scikit-learn), and one conclusion flipped: the development pick is now S-logistic and the best exam point value is the S-learner. Both runs say the same thing in substance: the learners cannot be ranked on this exam.

- Design held: balance max |SMD| 0.044, propensity AUC 0.507, exposure 3.6% treated and 0% control, placebo z 16.9 against a largest shuffled value of 3.92.
- Exam scoreboard (AUUC per 1,000 users): S-learner 3.68 (3.19 to 4.16), T-learner 3.62, response model 3.52, X-learner 3.53, S-logistic 3.39, best single feature 3.29, class transform 2.87, random 0.22. All five learners are above random's range; the paired bootstrap (figure 47) puts S-logistic clearly ahead of only random and class transformation. The development pick (S-logistic, 3.39) was not the exam top point value (S-learner).
- Class-transform weights scored lower with the 1/e weights (1.84) than without (2.97). Noted as a result, with a fold spread of 0.66.
- Heterogeneity: 11 of 12 features pass the Bonferroni line (H6 confirmed, f11 is the one that does not); baseline visit rate and effect across 48 segments have rank correlation +0.79; partial dependence agrees with the measured bins for 4 of the 4 features that have a usable curve (f5 and f11 have too few distinct grid values).
- Decile balance: treated share stays within 1.44 points of 85.0% (chance about 0.13). Gaps are real and small, in line with max |SMD| 0.044.
- Conversion rankings have wide ranges (few events per decile); the visit-trained ranking was used for the money story (dev conversion AUUC 0.445 against 0.388 for the conversion-trained one).
- Money story: best share 20% (698 per 100,000) against 250 for everyone and 643 (top 15%) on the split-half check. Ranges of the targeted options overlap the range for everyone. Break-even ad cost for treating everyone is 0.0105 (assumed value 10). All assumptions.
- Stability: average ranks over ten re-splits run from 1.9 (S-logistic) to 4.9 (class transform), rank correlation between re-splits 0.51, top-10% overlap 52%. Shuffled-label T-learner runs average -0.13 with a largest value of 2.45, so a single run proves little.

## Tie bug found earlier (fixed, checked in the rerun)
`rank(method="first")` broke ties in feature values by row position. The dataset file is stored in blocks whose treated share runs from 0% to 100% (figure 7), so cells of features with many repeated values mixed file order into the groups. Symptoms were a treated share per decile off by up to 71 points (figure 8), a visit effect of -36 points in f11 quartile 1 (figure 19), nan slope and nan rank correlations (figures 59 and 64), and flat partial dependence for f5 and f11. Fix: `qbin` in `src/uplift.py` splits ties at random, empty segments are skipped and printed, partial dependence uses the full range of each feature, and the plots use `tight_layout`.

Checked in the latest rerun: figure 8 stays within 1.44 points of 85.0% (small real gaps, caption says so), figure 19 has no negative effects and f11 is flat near the overall 1.07 points, figures 20 and 21 have clean values (11 of 12 features pass, rank correlation +0.79), figure 59 has a finite slope (1.68) and figure 64 has curves for f6, f2, f8 and f9. Verdict H6 is confirmed with the fixed code.

## Open plot defects
* Figure 64: f5 and f11 have only a few distinct values (the histograms in figure 3 show most users on one value), so their partial dependence curves are flat lines at one point. This is a property of the data. The caption says "n/a (too few distinct values for a curve)".
* Figure 64: the legend in the f8 panel sits on top of one measured dot. Cosmetic; not changed, so no rerun is waiting.

## Run time
Mac, one thread (24 Dec): notebook 0 4 s, 1 18 s, 2 184 s, 3 105 s. Kaggle CPU earlier: data 39 s, notebooks 13, 36, 173 and 220 s. Notebooks 2 and 3 are above the 60 s target (about 20 uplift models on 750,000 users each); cut `CRITEO_TUNE_N`, `CRITEO_BOOT` or the learner grid if a faster rerun is wanted.

## Local rerun on the Mac (24 Dec)
Reran all four notebooks locally on the 1,499,303-row sample after merging the label-wrapping fix: no failed cells, 64 figures, no figure with cut-off labels (figures 10 and 15 are fixed). README and the findings above quote this run. Sections above that quote Kaggle numbers (the tie bug check, for example) describe the earlier run.
