# Retailrocket project: working notes

Findings come from the full Kaggle run (`reports/results.json`, `reports/captions.json`).

## Findings
- Data: 2,756,101 raw events, 2,662,581 after cleaning; 1,752,870 sessions; 87% of shoppers have one session. Train 95 days, validation 21, exam 21.
- Funnel: 1,404,104 viewers, 37,655 added to cart, 11,659 bought. Top 1% of items take 23% of views (guess was 25%: the one failed hypothesis, 9 of 10 held).
- Abnormal shoppers: 75 shoppers with 500+ events own 3.4% of events and 21% of purchase rows. Removing them moves validation hit@10 by -0.006 to +0.006, inside the noise.
- Validation (1,404 warm viewers): Co-visit 0.051, cosine 0.044, next-item 0.042, SVD 0.019, popular last 7 days 0.007, most popular 0.004, random 0.000. Ranges overlap between the top three.
- Exam (1,566 warm viewers, 18,178 cold): Co-visit 0.052 (0.042 to 0.061), cosine 0.052, next-item 0.036, SVD 0.020, best simple rule 0.010. Co-visit and cosine are level, so there is no clear winner. Co-visit versus the best simple rule is +0.042 (+0.030 to +0.053).
- A fancy method losing: SVD and the session next-item model score below the two co-counting models. SVD is only about twice the best popularity rule. The headline model was picked on validation (Co-visit) and ties the exam winner.
- Few buyers: 197 warm buyers in validation and 171 in the exam, so purchase gaps are not trustworthy. Co-visit leads on carts (0.075) and buys (0.035) but ranges overlap.
- Coverage: the widest reach is cosine at 4.5% of the catalogue; the exam winner Co-visit reaches 3.5%; every model sits at popularity percentile 0.99 to 1.00. Co-visit finds 0.099 of wanted top-1% pairs and 0.009 of bottom-half pairs.
- Activity: hit@10 for Co-visit goes 0.045 (1 item, n=889), 0.052, 0.076 (5-19 items), 0.091 (20+, n=33). It climbs, but the first and last ranges overlap, so the rise may be noise.
- Freshness: 0.176 when the last event was under a day ago, 0.031 at 14+ days.
- Hit rule: allowing repeats lets a list of the shopper's own recent items score 0.193 (views), so headline numbers exclude seen items.
- Interpretation: hiding the newest item costs 0.027; shuffled histories give 0.001. Median top pick shares 1 session with the newest history item (39 shoppers checked).
- Sample: view scoring uses 20,000 sampled exam shoppers; all buyers and carts are scored in full.

## Kaggle seconds per notebook (full rerun, 490 s in all)
| Notebook | Seconds | Flag |
|---|---|---|
| 00_what_we_have | 14.9 | |
| 01_audit_and_eda | 58.4 | at the limit |
| 02_recommenders_and_validation | 201.6 | above 60 s (about 30 model fits plus sweeps and 3 folds; model fits alone took 122 s) |
| 03_final_exam_and_interpretation | 65.4 | slightly above 60 s |
Other stages: data 26.9 s, pip 6.5 s, sample 2.4 s, smoke of all four notebooks 95.2 s, report 5.0 s.
Speed-up candidates: notebook 02 (cache fitted models between sweeps, fewer sweep values, 2 folds in smoke), and Co-visit, the slowest single fit (29.6 s).

## Figure review of the rerun
Checked and fixed: 66 (exam scoreboard, names no longer cut), 63 (example recommendations, cells wrap), 58 (y label fits), "Popular last 1 day" wording in legends, 32 (hit rate labels), 57 (activity).
Also fixed and checked in the second Kaggle rerun (code at 58cd880): 33 and 49 (model names under the bars wrap and no longer collide), 34 and 61 (no "0" tick on the log axis, the best points are labelled on different sides, model names stay out of the left panel) and the caption of 57. Every number in `results.json` is the same as the first rerun.

## Decisions made while building (with reasons)
- Smoke sample = all rows of 1 in 18 shoppers (about 150,000 rows, real categories), so the whole 4.5 months is covered and a time split still works. Item categories are synthetic only in the 20,000-row table made by `get_data.py --sample`.
- Abnormal visitors: rule is 500 or more events. In a first look at the full file about 75 visitors qualify and they own about a fifth of purchase rows, so removing them has a cost. Notebook 02 trains with and without them.
- A hit counts only items the visitor had not touched before the window, and seen items are never recommended. The relaxed rule (repeats allowed) is reported separately.
- Fallback for visitors with no history: the most popular items. All personalised models share it.
- SVD factors stand in for alternating least squares (truncated SVD of the visitor-by-item matrix, visitor folded in at query time).
- A setting changes from its default in tuning only when the gap beats the bootstrap half-width.
- Abnormal visitors stay removed in the exam whatever the ablation says (the ablation is reported).

## Kaggle failures and guards
Three full runs failed before the one that passed:
1. Runner syntax error: a mis-indented line (`bad = []`) in `kaggle/runner.py` stopped the run before any notebook started. Fix: indentation corrected. Guard to use next time: run `python -m py_compile kaggle/runner.py` before every push.
2. Real-data failure in a model fit: a model fit failed on real data. Guard: the runner now smokes every notebook on a real sample (about 150,000 rows, 1 in 18 shoppers, real categories), runs all notebooks, collects every failure, and only then stops.
3. `prune_topn` bug: it used `sp.csr_matrix(M)`, which does not copy a matrix that is already CSR, and then zeroed small entries in place. That corrupted the raw co-visit counts the other models read, and notebook 02 failed in the full run. Guard: `copy=True`, plus `test_prune_topn_leaves_the_input_alone` in `tests/test_smoke.py`.
The details of failure 2 were not kept in this repo's history; only the runner change that guards against it is.

## Standing guards
- Groups with fewer than 30 visitors are skipped with a printed note (1 in smoke mode so code paths run).
- Error bars are clipped at zero.
- No external recommender library; no sklearn display helpers.

## Local rerun on the Mac (24 Dec)
Reran all four notebooks locally on the full file (2,756,101 events; notebooks took 4, 16, 66 and 34 seconds), after merging the label-wrapping fix: no failed cells, 66 figures, no figure with cut-off labels (figures 4, 19, 34 and 65 are fixed). The Mac has a newer scikit-learn and a different order of tied scores, so a few numbers moved a little and the exam winner by hit@10 switched from cosine to Co-visit (0.0517 against 0.0524 before for cosine; they were level then and are level now). README and the exam lines above quote the Mac run. Older lines in this file that quote Kaggle seconds describe the Kaggle run.
