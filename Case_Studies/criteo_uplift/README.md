# Criteo uplift: for whom does an ad change what people do?

An advertiser can show an ad or hold it back. The useful question is which users the ad changes, since showing it to someone who would act anyway wastes money. This study uses the Criteo incrementality-test data (Hugging Face `criteo/criteo-uplift`, licence CC BY-NC-SA 4.0, non-commercial and share-alike, cite Diemert et al., AdKDD 2018). The dataset card lists 13,979,592 users, 12 anonymous features, a random treatment flag (about 85% treated), and two outcomes (`visit`, `conversion`).

**Read first (after the Kaggle run):** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different about this study
Treatment was assigned at random, so the work is causal and the yardsticks differ from ordinary prediction:
1. **Prove the experiment is clean first** (balance of every feature, can the features predict treatment, shuffled-label check) so that uplift is a fair question.
2. **Plain average effects with ranges**, and why the conversion rate is so noisy (range width as the sample grows, users required).
3. **Uplift models written by hand**, no uplift library: T-learner, S-learner (boosted trees and a logistic model with written-out interactions), class transformation, X-learner, plus three baselines (random, best single feature, the tempting "who visits anyway" model).
4. **Qini curves, uplift by decile and AUUC with bootstrap ranges.** Accuracy cannot be computed for a quantity nobody observes, and the notebook shows it failing.
5. **A budget story** (top k% of users) with an assumed cost per ad and value per conversion. Both are assumptions and are labelled wherever they appear.
6. **Who is hurt, who would act anyway**: sleeping dogs, sure things, lost causes, persuadables, with measured effects on the exam.
7. **Stability**: ten random re-splits show how much the ranking and the winning learner change, with a shuffled-treatment control. A held-out random half is opened once. Permutation importance, SHAP and partial dependence of the uplift score.

No claim goes beyond the randomised assignment: statements describe groups of users defined by their features and say nothing about changing a feature.

## Sample
The file is large (297 MB compressed), so `get_data.py` streams it and keeps a **fixed random sample of about 1.5 million rows** (seeded, so the same rows every run) and counts the whole file on the way for a sample-versus-file check. A fixed random shuffle splits the sample into a development half (notebooks 0 to 2) and a sealed exam half (notebook 3, opened once, marker file written).

## Results
TODO-after-run: this section is filled from `reports/results.json` after the full Kaggle run. No number is quoted before it exists.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | raw rows, audit, sample versus whole file, features, exposure, file order |
| `notebooks/01_experiment_audit_and_effects` | balance, propensity check, average effects, noise of conversion, exposure, first look at heterogeneity, placebo, shards; 9 hypotheses with computed verdicts |
| `notebooks/02_uplift_models_and_validation` | baselines, tuning, five learners out of fold, conversion, ablations, stability, placebo models, segment tree |
| `notebooks/03_final_exam_and_decisions` | exam once, bootstrap, budget story, who is hurt, four groups, error analysis, permutation, SHAP, partial dependence |
| `src/` | `data.py` (load, split, audit), `uplift.py` (learners, Qini, bootstrap, importance), `viz.py` |
| `tests/test_smoke.py` | pipeline check on 30,000 synthetic rows with a planted effect |
| `get_data.py` | streaming download and fixed sample (`--synthetic` for the Mac smoke test) |
| `kaggle/` | runner (smokes first, then the full run) and kernel metadata |
| `NOTES.md` | decisions, failures and guards |
| `reports/` | figures, `captions.json`, `results.json`, `report.html`, `report.pdf` (after the run) |

## Run it
```
python get_data.py                     # Kaggle or a big machine: streams the file, writes data/sample.parquet
jupytext --to ipynb notebooks/*.py && jupyter nbconvert --execute --inplace notebooks/0*.ipynb   # run in order
python build_report.py
python get_data.py --synthetic && CRITEO_SAMPLE=1 python -m pytest -q tests   # small smoke test, synthetic rows
```
Environment switches: `CRITEO_KEEP` (sample size, default 1,500,000), `CRITEO_TUNE_N`, `CRITEO_FINAL_N`, `CRITEO_BOOT` (bootstrap redraws, default 200), `CRITEO_VALUE` and `CRITEO_COST` (the assumed money numbers).

## Limits
- The 12 features are anonymous and randomly projected, so no segment can be described in business words.
- Conversions are rare, so every conversion result carries wide ranges, and the study says so each time.
- The money story rests on assumed costs and values. Break-even logic is shown for a sweep of costs.
- Exposure (whether a treated user really saw an ad) is decided after assignment and is never a model input. The study reports the assigned-group (intention-to-treat) effect.
