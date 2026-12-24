# Retailrocket project: working notes

Findings are filled after the full Kaggle run from `reports/results.json`. TODO-after-run.

## Decisions made while building (with reasons)
- Smoke sample = all rows of 1 in 138 visitors (about 18.7k rows), so the whole 4.5 months is covered and a time split still works. Item categories are synthetic in smoke mode only.
- Abnormal visitors: rule is 500 or more events. In a first look at the full file about 75 visitors qualify and they own about a fifth of purchase rows, so removing them has a cost. Notebook 02 trains with and without them.
- A hit counts only items the visitor had not touched before the window, and seen items are never recommended. The relaxed rule (repeats allowed) is reported separately.
- Fallback for visitors with no history: the most popular items. All personalised models share it.
- SVD factors stand in for alternating least squares (truncated SVD of the visitor-by-item matrix, visitor folded in at query time).
- A setting changes from its default in tuning only when the gap beats the bootstrap half-width.
- Abnormal visitors stay removed in the exam whatever the ablation says (the ablation is reported).

## Failures and guards
- Groups with fewer than 30 visitors are skipped with a printed note (1 in smoke mode so code paths run).
- Error bars are clipped at zero.
- No external recommender library; no sklearn display helpers.
