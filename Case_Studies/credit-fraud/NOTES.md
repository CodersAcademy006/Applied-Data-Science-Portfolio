# Credit card fraud project: working notes

Plain notes in the order I found things. The notebooks have the evidence.

## Reading the raw file (notebook 00)
- 284,807 rows, 31 columns (Time, V1..V28, Amount, Class), 492 frauds = 0.173%, about 578 normal rows per fraud. No missing cells.
- Amount: median 22, max 25,691. Most common value is exactly 1.00 (13,688 rows). 1,825 rows have Amount 0.
- Frauds are small: median 9.25, max 2,125.87. 37% of frauds have Amount of 1 or less (normal rows: 10.7%). 113 frauds are exactly 1.00, 27 are 99.99. Looks like card testing.
- V1..V28 are PCA output. Normal rows average about 0 in all of them. Frauds average far from 0 in V3, V14, V17, V12, V10, V7, V1 (negative) and V4, V11, V2 (positive). Their real meaning is hidden, so only Time and Amount can be explained in words.
- Time runs 48 hours. Traffic follows the day but fraud does not: hour 11 has 43 frauds, hour 26 has 36 frauds in 1,752 transactions (205 per 10,000 against 17 overall).
- 281 frauds fall in the first 24h and 211 in the second 24h.
- Decisions so far: split by time; do not use raw Time as a number; main score is precision-recall AUC plus an expected-cost view.

## Kaggle and modelling pitfalls (notebooks 01-03)
- LightGBM class weight 100 made predict_proba saturate at 1.0 on full data (PR-AUC 0.12 vs 0.77 with oversampling). Guard: models.score ranks by raw margin; nb02 prints a tie check. Smoke on 20,000 rows did not show it, so full-data checks matter.
- oversampler mapped an unknown kind to SMOTE silently. Guard: explicit KIND map in nb03.
- Kaggle push: "Maximum batch CPU session count of 5 reached" means retry later.
