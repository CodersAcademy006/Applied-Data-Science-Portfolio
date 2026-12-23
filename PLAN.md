# PLAN: rebuild repo notebooks as data-inspection case studies

Goal: every kept notebook shows the author interrogating the data (audit, hypotheses, checks, corrections), not just producing charts and metrics.

## Standard per notebook (sections, in order)
0. Question, decision it supports, data source and licence
1. Data audit: shape, dtypes, missingness pattern (MCAR/MAR guess), duplicates, impossible values, clipping/ceiling spikes, synthetic-data tells. Each finding in words.
2. Univariate EDA: every column, with skew, outliers and a "so what"
3. Bivariate and multivariate EDA: feature vs target, segment cuts, interactions, correlation vs mutual information, statistical tests
4. Hypotheses: stated before modelling, then confirmed or rejected with evidence
5. Feature work with reasons; leakage check
6. Baseline, then models; CV mean +/- std; tuning where it pays
7. Evaluation: error analysis by segment, residuals or calibration, confusion cases
8. Interpretation: permutation importance, SHAP, partial dependence
9. Limitations, what did not work, recommendations

Rule: under every figure, one sentence takeaway; text is re-checked against the figure before commit.
Target: 30+ figures saved to `reports/figures/`, PDF report per project.

## Triage (from audit; saved outputs only, notebooks not re-run)
- Rebuild first (Featured): Diamond, Ethereum, Genshin.
- Rebuild next (broken): Finance, MIMIC (needs MIMIC demo data), Resume_Screening, SMS_Spam, Solar_Panel.
- Rebuild then (Draft): Olist, Home Credit, Loan_Approval, Diabetes, Real Estate, Book Recommender, Laptop, Olympics, Optiver, Bitcoin AML, FinBERT, others.
- Archive (tutorial or no data): Archived/*.
- Add: 300k students (`students-300k/`, outside repo for now).

## Execution rules
- Heavy compute (LSTM, BERT, GNN, 300k-row grids) on Kaggle only. Mac runs a smoke on a sample, then a real-data check (not fake rows).
- Per-stage timeouts and a whole-run deadline in every notebook.
- Order: shared `reportkit` helper (figure save, takeaway captions, PDF export) first, then one project at a time, commit and push each.
- Each project gets its own GitHub issue; decisions commented; commits reference the issue.
- Two failed tries on one step: stop, note, re-plan.

## Proof per project
Notebook runs top to bottom on real data with saved outputs, >=30 PNGs exist, PDF exists, smoke test passes, takeaway text checked against figures.

## Tracking
Umbrella: #6 (cleanup), #27 (rebuild), #7-#26 (new datasets 01-20).
