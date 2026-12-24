# Criteo uplift: working notes

Decisions and pitfalls, in the order they came up. Findings (numbers) go here only after the full Kaggle run, taken from `reports/results.json`.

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
TODO-after-run.
