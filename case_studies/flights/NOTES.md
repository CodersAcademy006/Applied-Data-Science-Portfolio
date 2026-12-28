# Flights project: working notes

Plain notes. The notebooks hold the evidence; every number here comes from `reports/results.json` or the executed notebooks.

## What the raw file looked like (notebook 00)
- 5,819,079 flights in the file; the sample has 1,196,589 rows (all departures from ATL, ORD, DFW plus 5% of the rest).
- Numeric airport codes appear from month 10: 303 found, 302 repaired, 0.001% of origin rows still numeric.
- Rule A holds loosely: 95.5% of cancelled flights have an empty departure delay. Rule B holds fully: cause columns are filled for 100% of flights 15+ late and 0% of on-time ones, so being filled gives the answer away.
- Weights recover monthly totals within 1.3%; the late-rate miss is 0.15 points weighted and 1.06 unweighted.
- Leaks: the best single leak is DEPARTURE_DELAY with AUC 0.925.

## Hypotheses (notebook 01)
- Confirmed: H1 (late rate climbs through the day, 20:00 is 2.47 times 07:00), H3 (slack protects: 79.3% late under 60 minutes against 15.5% over 120), H5 (airline gap 10.9 points), H6 (summer +2.6 points), H8, H9, H10, H12.
- Not confirmed: H2 (ratio 1.31, needed 2), H4 (hubs +1.4 points, needed 2), H7 (16.7% of cancellations on the five worst days, needed 20%), H11 (best single feature is prev_dep_delay, not an airport-state feature).

## Models (notebook 02)
- Best simple rule: R6 airline-hour plus late previous leg, AUC 0.627 on the tune month. Random split overstates AUC by 0.029 against a time split.
- Ladder (3 time folds): schedule only 0.634, all groups 0.746; airport state +0.032, aircraft chain +0.098.
- Leaked column: 0.926 against honest 0.735.
- Logistic 0.698, boosting 0.735 on October; tuned settings 63 leaves, 40 per leaf, 156 trees, a grid span of only 0.004. Final fit does not use sample weights (the weighted fit scored lower).
- Quantile range coverage 73.8% before calibration, 80.0% after on the held-out half of October.
- Cancellations: PR-AUC 0.494 with blocked CV, 38% of cancellations in the riskiest 1%.

## Exam (notebook 03)
- AUC 0.758 against 0.622 for the best rule, gain +0.137 (+0.125 to +0.148). Brier score 0.119 against 0.146. Riskiest 20% of flights hold 51% of late flights (rule 31%).
- Calibration gap 1.5 points; predicted 16.8% against actual 18.2%. Daily correlation 0.94 against 0.83.
- Exam range coverage after calibration 77.6% (target 80%), uncalibrated 71.7%.
- Cancellations: PR-AUC 0.542, 41% caught in the riskiest 1%.
- Permutation and SHAP agree at rank correlation 0.68, top-5 overlap 3. `month` is third by SHAP and far down by shuffling. The two methods rank some features differently.

## What did not work
- The minutes-late range never reached 80% coverage on the exam (77.6%). The offset was fitted on October, so it only partly carries over to the exam months.
- The sample-weighted fit scored lower than the unweighted fit, so the final model is unweighted.
- Airport state features add less than the aircraft chain (+0.032 against +0.098).

## Failures and guards
- Smoke run on made-up data found no failures; the real run had none either (all stages ok).
- Guard idea: `get_data.py` could assert the row count (5,819,079 matched this run).

## Figure problems
Checked on the second Kaggle rerun (24 Dec): `56_exam_auc`, `72_pdp_ice`, `40_ladder`, `70_perm_vs_shap` (every dot named) and `73_pdp_2d` are fixed. Also fixed and checked: `50_conformal` (the left x label fits), `70_perm_vs_shap` (the caption now explains why month ranks 3 by SHAP and 19 by shuffling: the exam model trained on January to October, so every November or December row sits on one side of every month split) and `71_shap_dependence` (the month panel is gone). `results.json` is unchanged from the first rerun.
- `71_shap_dependence`: the y labels of the panels touch the neighbouring tick labels (cosmetic, left as is).
- `49_quantile_scores` and `50_conformal`: the red 80% line runs through the "73.8%" bar label. Cosmetic, left as is.
- `70_perm_vs_shap`: the `prev_dep_delay` and `slack` names overlap a little at the bottom left because the two dots are one rank apart. Cosmetic, left as is.

## Real-data checks (24 Dec)
- `04_junk_codes`: October is numeric for 100% of rows and no other month is, which matches 972,330 numeric cells in the file (twice the 486,165 October flights). The repair covers all 302 accepted numbers.
- `36_feature_auc`: `prev_dep_delay` and `airline_delay_2h` both print as 0.64; the H11 verdict (not confirmed) rests on a third-decimal gap, so treat it as a tie.
- Month as a feature cannot learn November or December seasonality in this time split (see above). Honest limit, not a bug; a seasonal feature that exists in the training months (for example days to the nearest holiday) is the only calendar signal that carries over.

## Notebook run times (Kaggle CPU, 24 Dec run, target about 60 s each)
- Data build 57 s, notebook 00 = 27 s, 01 = 65 s, 02 = 175 s, 03 = 116 s. Whole run 547 s including smoke checks.
- Speed-up candidates: 02 (about 3 times the target: quantile models, tuning grid, learning curve, cancellation CV) and 03 (about 2 times: 200 bootstrap redraws, SHAP, 2D partial dependence). 01 is within 10% of the target.

## Local rerun on the Mac (24 Dec)
Reran all four notebooks locally on the full file (5,819,079 flights, 1,196,589 in the sample) after merging the label-wrapping fix. Notebooks took 7, 15, 68 and 43 seconds on one thread. No failed cells, 73 figures, no figure with cut-off labels (figures 33, 62 and 68 are fixed). One number moved: the share of late flights found by the rule in its riskiest 20% reads 31.2% (31.0% on Kaggle); everything else is identical.
