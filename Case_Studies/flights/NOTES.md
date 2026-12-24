# Flights project: working notes

Plain notes in the order I found things. The notebooks hold the evidence; this file is the short version. **TODO-after-run: fill every line below from `reports/results.json` after the Kaggle run.** Nothing here may carry a number that was not computed.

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
- Calibration gap 1.5 points; predicted 16.9% against actual 18.2%. Daily correlation 0.94 against 0.83.
- Exam range coverage after calibration 77.6% (target 80%), uncalibrated 71.7%.
- Cancellations: PR-AUC 0.543, 41% caught in the riskiest 1%.
- Permutation and SHAP agree at rank correlation 0.68, top-5 overlap 3. `month` is third by SHAP and far down by shuffling. The two methods rank some features differently.

## What did not work
- The minutes-late range never reached 80% coverage on the exam (77.6%). The offset was fitted on October, so it only partly carries over to the exam months.
- The sample-weighted fit scored lower than the unweighted fit, so the final model is unweighted.
- Airport state features add less than the aircraft chain (+0.032 against +0.098).

## Failures and guards
- Smoke run on made-up data found no failures; the real run had none either (all stages ok).
- Guard idea: `get_data.py` could assert the row count (5,819,079 matched this run).

## Figure problems that need a rerun to fix
- `56_exam_auc`: both axis labels are cut off at the picture edge.
- `72_pdp_ice`: the panel titles are long and overlap each other and the x labels.
- `40_ladder`: bar value labels sit on top of the error bars.
- `70_perm_vs_shap`: only some dots carry names in the right panel.
- `73_pdp_2d` caption was wrong ("adds 1 points" while the row averages go up then back down); the text is fixed, the picture is fine.
