# Criteo uplift: for whom does an ad change what people do?

An advertiser can show an ad or hold it back. The useful question is which users the ad changes, since showing it to someone who would act anyway wastes money. This study uses the Criteo incrementality-test data (Hugging Face `criteo/criteo-uplift`, licence CC BY-NC-SA 4.0, non-commercial and share-alike, cite Diemert et al., AdKDD 2018). The dataset card lists 13,979,592 users, 12 anonymous features, a random treatment flag (about 85% treated), and two outcomes (`visit`, `conversion`).

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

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
Numbers below come from the latest full Kaggle run (`reports/results.json`). Sample: 1,499,303 of 13,979,592 rows; 749,652 development users and 749,651 exam users.

- **The experiment is balanced where it counts.** Largest standardised difference 0.044 (limit 0.1) and a boosted-tree model guesses treatment with AUC 0.507, a coin flip. Treated share is 85.0%.
- **Average effect (development half).** Visit rate 4.85% treated against 3.79% control, a gap of +1.065 points (range +0.942 to +1.189). Conversion 0.302% against 0.189%, a gap of +0.113 points (range +0.085 to +0.142). The exam half gives +1.004 and +0.105 points. Only 3.6% of treated users were exposed, so these are assigned-group (intention-to-treat) effects.
- **Ranking users beats random, but the winner is not clear.** Exam AUUC (extra visits per 1,000 users over random): X-learner 3.74, S-learner 3.63, response model 3.51, S-logistic 3.36, T-learner 3.34, best single raw feature 3.29, class transformation 2.75, random 0.22. The single ranges (about 0.5 either side) overlap among the top five learners and the baselines; only class transformation sits clearly lower. The S-learner, picked on development data, scored 3.63 (range 3.13 to 4.10). The paired bootstrap (same redraws for both models, figure 47) is sharper: the S-learner is clearly ahead of the response model, the best single feature, class transformation and random, and cannot be told apart from the T-learner, S-logistic and X-learner. The lead over the response model and the best single feature is small next to the score itself (see figure 47), so a plain "who visits anyway" ranking is a close rival and the extra machinery buys a modest gain.
- **Where the gain sits.** On the exam the top decile of the S-learner score shows a measured effect of +5.79 points and the bottom decile +0.02. Ten random re-splits crown different winners (the top learner won 4 of 10) and the top-10% lists overlap by 53%.
- **Money (assumed numbers).** With an assumed value of 10 per conversion and 0.008 per ad, targeting the top 25% gives about 693 per 100,000 users against 250 for everyone; choosing the share on one half and measuring on the other gives 671. The bootstrap ranges of the targeted options and of "everyone" overlap, so the exam does not settle that targeting pays. Both money numbers are assumptions.
- **Who is hurt.** Only 141 exam users (0.019%) get a negative predicted effect. Their measured effect is -2.66 points with a range from -14.27 to +8.95, which includes zero, so no harm is shown.
- **Importance.** Permutation importance and SHAP agree only moderately (rank correlation 0.52): f6 and f2 matter most for permutation, f8 and f6 for SHAP.
- **The effect differs a lot between users.** 11 of 12 features pass the Bonferroni line in the heterogeneity test (hypothesis H6 confirmed; only f11 does not), strongest f6. Across 48 feature-quartile segments the visit rate in control and the effect of the ad have rank correlation +0.79, so users who visit anyway also respond more. The widest quartile spread is 3.28 points on f0. The treated share is within 1.44 points of 85.0% in every feature decile, which is above what chance gives (about 0.13) but small; it matches the small balance gaps above.
- **Tie handling.** Features with many repeated values are cut into groups with ties split at random (`qbin` in `src/uplift.py`), never by row position, because the file is stored in blocks with different treated shares. The first Kaggle run cut by row position and gave wrong group results (figures 8, 19, 20, 21, 59, 64 and H6); the later runs use the fixed code, and those figures were opened and checked in the latest review.
- **Kaggle time.** Data 39 s, notebook 0 13 s, notebook 1 36 s, notebook 2 173 s, notebook 3 220 s, report 4 s, whole run 619 s including the smoke pass. Notebooks 2 and 3 are well above the 60 s target.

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
| `reports/` | figures, `captions.json`, `results.json`, `report.html`, `report.pdf` |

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

## Where this was last run
Last full run: Kaggle CPU. Library versions were not recorded for that run (Kaggle images carry an older scikit-learn than the Mac's 1.9.1). `reports/environment.json` says so.
