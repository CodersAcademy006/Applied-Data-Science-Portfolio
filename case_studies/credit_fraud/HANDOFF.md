# Handoff: credit card fraud case study (issue #16)

Branch case/credit-fraud, folder case_studies/credit_fraud. Everything below is committed and pushed (HEAD 7c2ab9d plus this file).

## Done
- Sources for notebooks 00-03 (.py, jupytext percent format), src/ (data, features, models), tests, kaggle_run.py (Kaggle runner: clones branch, runs 00-03 with nbconvert, copies to /kaggle/working/out).
- All four notebooks smoke-tested on Mac (20,000 rows): 45 figures, each with an f-string takeaway.
- First FULL Kaggle run (kernel srijan1upadhyay/ccf-fraud-case-study-16, private) completed, all four rc 0, 45 figures, ~20 min. Output was pulled to /tmp/ccf_out/out (scratch, may be gone). It exposed two bugs, both fixed in commit 7c2ab9d:
  1. LightGBM with class weight 100: predict_proba ties at 1.0, PR-AUC read 0.12 (no fix 0.36, oversample 0.77). Ranking now uses raw margin (models.score). Cause is a hypothesis until the new run's tie check (nb02, result key gb_weights_prob_vs_margin_pr_auc) confirms it.
  2. oversampler kind 'random oversample' fell through to SMOTE, so champion = challenger in nb03. Mapping fixed.
  Also: part 1 verdicts are now computed in code (two hand-typed ones were wrong).

## Blocked / next steps (exact)
1. Re-run on Kaggle: `kaggle kernels push -p /tmp/ccf_kernel` (metadata and kaggle_run.py copy are there; if the dir is gone, recreate: id srijan1upadhyay/ccf-fraud-case-study-16, code_file kaggle_run.py, kernel_type script, is_private true, enable_internet true, dataset_sources [mlg-ulb/creditcardfraud]). It failed repeatedly with "Maximum batch CPU session count of 5 reached" (other kernels on the account). Retry every 2 min until accepted.
2. Poll `kaggle kernels status srijan1upadhyay/ccf-fraud-case-study-16` until COMPLETE; `kaggle kernels output ... -p /tmp/ccf_out`.
3. Copy only out/notebooks/*.ipynb and out/reports/{figures,captions.json,results.json,report.html,report.pdf} into this folder; delete the scratch. Check status.json all rc 0 and 45 figures.
4. Open several PNGs with Read, match against captions (first run only checked in smoke). Check nb02 tie-check text, nb02 final_imbalance_fix, nb03 champion vs challenger now differ, no verdict text contradicts the numbers.
5. Write README.md (headline numbers with intervals, caveats) and finish NOTES.md (nb01-03 sections plus Kaggle failures). Commit per notebook, reference #16, push. No PR, no merge.
6. Trash data/creditcard.csv from the Mac when done (raw data must not stay).

## Headline numbers from the FIRST run (superseded after fixes, shown for scale only)
Test 56,746 rows, 74 frauds. PR-AUC: RF 0.82 (0.73-0.90), LR 0.76 (0.64-0.85), boosting+oversample 0.80 (0.71-0.88), isolation forest 0.07. RF ranks first in 82% of redraws. Assumed-cost rule (missed = Amount, alert = 5): 2,237 vs 7,728 for flagging nothing; misses 49 of 74 frauds, median missed Amount 1.00.

## Data oddities
1,081 exact duplicates (all within the same second, 19 fraud); train-vs-test detector AUC 0.85 (periods differ); test fraud rate 13.0 vs 17.6 per 10k (range excludes train rate); 13 of 29 V columns near random alone.

## Kaggle failures and guards
- "Maximum batch CPU session count of 5 reached": retry loop on push.
- Kernel log not visible mid-run: runner copies outputs after each notebook and writes status.json.
