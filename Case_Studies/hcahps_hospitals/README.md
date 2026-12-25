# Do patient ratings follow the hospital or its context?

**Data source:** [Kaggle, abrambeyer/us-hospital-customer-satisfaction-20162020](https://www.kaggle.com/datasets/abrambeyer/us-hospital-customer-satisfaction-20162020)

When US patients leave a hospital, a federal survey (HCAHPS) asks them to rate it from 0 to 10. The number that gets reported is the share of patients who gave a 9 or 10, which this study calls `top`. A hospital with `top = 72` had 72 out of 100 surveyed patients give a 9 or 10. This study uses the Kaggle file `abrambeyer/us-hospital-customer-satisfaction-20162020` (CMS data, licence CC0): five yearly files, 23,928 hospital-years, 4,944 hospitals. The raw download is 41 MB (1.1 GB unpacked), so `get_data.py` reads the zip directly and keeps a 1.7 MB table with one row per hospital and year.

**The question.** How much of a hospital's rating comes from the kind of place it is (type, owner, state, size, response rate, CMS clinical comparisons), how much from the hospital itself (shown by its own past scores) and how much is luck of who answered the survey?

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different here
The usual public notebook on this file draws bar charts of star ratings by state or owner and fits a model on a random split of rows. This study builds everything around one idea that those notebooks skip: **a rating has three parts, and each part needs its own test.**
1. **Two prediction questions, scored separately.** A hospital we have never seen (only context known) and a hospital we know (its earlier scores are known too). A random row split mixes the two up; the study measures how much it flatters the score (0.07 of R squared here).
2. **Signal versus luck, measured.** Each hospital's score rests on a few hundred answers. The study splits the spread of scores into stable hospital differences, sampling luck (computed from survey counts) and other change, and tests whether pulling small hospitals toward a sensible guess ("shrinkage") predicts next year better.
3. **A data trap found and priced.** The year in a file name is the publication year. The 2020 file covers July 2018 to June 2019 and shares half of its survey window (183 days) with the 2019 file, so copying the 2019 score looks 38% better than copying 2018 on the 2020 exam. The study keeps 2019 out of every training step for that reason.
4. **A rank lottery test.** How often does a hospital move between fifths of the league table, compared with a simulated world where every hospital's true level never changes?
5. **Raw versus context-adjusted league tables.** Who is in the top decile before and after removing what hospital type, owner and place predict?

## Data and splits
Each hospital-year has: survey count, response rate, the share giving 9 or 10 (`top`), nine question groups, the 1 to 5 summary star rating, hospital type, owner, state, ZIP, emergency-room and EHR flags, and six CMS clinical comparisons (mortality, safety, readmission, effectiveness, timeliness, imaging use). A random 20% of hospitals (974) is sealed for good and every hospital's 2020 row is sealed too. Notebooks 0 to 2 use only the other 80% of hospitals and the years 2016 to 2019. Training uses 2016 to 2018; 2019 is the development test year (its survey window shares no patients with 2016 to 2018). The star rating is built from the same survey answers as `top` (rank correlation 0.80), so it never enters a feature list.

## Results
Numbers come from the latest full run on the Mac (`reports/results.json`).

- **Hospitals differ, and luck is a big part of small hospitals.** 57% of hospital-years sit outside the range that sampling luck alone would give. Hospitals with under 150 surveys have a standard deviation of 9.7 points, those with over 1,500 have 5.8. Even among hospitals with over 3,000 surveys the spread is 8.4 times what luck alone would give.
- **Stable hospital differences dominate.** Using 2017, 2018 and 2019 (windows that share no patients) for 3,131 hospitals, 84% of the variance of one year's score is stable hospital difference, at least 12% is plain sampling luck and about 5% is other change. The correlation between 2017 and 2018 is 0.84.
- **Context.** Critical access hospitals score 5.7 points above acute care hospitals, state averages run 15.3 points from best to worst, response rate has a rank correlation of +0.45 with `top` and survey count -0.17. Owner type barely matters (non-profit 0.2 points above government). Of the 13 guesses in notebook 1, 9 held and 4 failed (government vs non-profit gap, nurse item above 0.80, quiet at night being the weakest question, and clinical quality being unrelated to patient scores: timeliness shows a 6.3 point gap).
- **A random split flatters the score.** The same model scores R squared 0.475 with a random row split and 0.404 when whole hospitals and a later year are held out (inflation 0.072; my guess of at least 0.10 was wrong).
- **New hospitals (sealed exam, 805 hospitals in 2020).** Context alone misses by 5.34 points (95% range 5.08 to 5.63) against 6.85 for the global average: skill 21.9% (18.0% to 26.0%), R squared 0.398 (0.341 to 0.451). Shuffling a column ranks response rate first, then state and the mortality comparison. Moving only the response rate from its 2nd to its 98th percentile shifts the average prediction by 12.3 points. Whether the response rate reflects the hospital's effort or the kind of patients it serves cannot be told apart in this file.
- **Known hospitals (sealed exam, 3,974 hospitals).** Average miss: global average 6.87, context only 5.30, copy 2018 3.71, history average 3.48, shrunk history 3.40. Shrinking beats the plain history average by 0.078 points (range 0.041 to 0.111) and gains most (0.18 points) for the quarter of hospitals with the fewest answers. It does not improve the ranking of the top: the shrunk history finds 62.7% of the true top 10%, the raw history average 66.8% and context only 51.9%.
- **The overlap trap.** On the exam, copying the 2019 score misses by 2.29 points, copying 2018 by 3.67 and shrunk history from clean years by 3.36.
- **Rank lottery.** 73% of the top fifth in 2017 are in the top fifth in 2018 and 70% of the bottom fifth stay at the bottom. A simulation with frozen true levels and only sampling luck (a lower bound for luck) predicts 74% for the top fifth, so year-to-year reshuffling of the league table is about what sampling alone produces. Only 71% of hospitals keep the same summary star rating from 2017 to 2018; the share that changes is 34% for the third of hospitals with the fewest answers and 25% for the third with the most.
- **Context versus hospital versus luck, for a known hospital in 2020.** Context explains 41% of the spread of a score, the hospital's own history adds 31%, 12% is stable but unexplained and about 16% is luck or change (the luck share comes from the development hospitals).
- **League tables follow the kind of hospital.** Adjusting 2020 scores of sealed hospitals for type, owner, state and the local average keeps 57% of the raw top decile in the adjusted top decile. Critical access hospitals are 59% of the raw top decile and 38% of the adjusted one (24% of all sealed hospitals).
- **Calibration and errors.** The calibration slope is 0.996 (range 0.97 to 1.01) on the exam. The average miss grows with how few answers sit behind a score (5.5 points for the smallest fifth, 2.1 for the largest). The largest owner or hospital-type bias is 0.85 points; the largest state bias is 1.10 points.
- **Two importance methods agree.** Shuffling a column and SHAP both put response rate first (rank correlation of the two orderings 0.90).

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | rows, survey windows, missing values, survey counts, the sealed split |
| `notebooks/01_audit_and_eda` | funnel plot, type, owner, state, persistence, signal versus luck, 13 hypotheses with computed verdicts |
| `notebooks/02_baselines_and_experiments` | validation schemes, baseline ladder for new and known hospitals, shrinkage, tuning, ablation, rank lottery, star flips |
| `notebooks/03_final_exam_and_interpretation` | sealed exam with bootstrap ranges, calibration, errors by group, raw versus adjusted league table, two importance methods |
| `src/` | `hc.py` (load, split, place encoder, history, shrinkage, scores, bootstrap), `nbutil.py` |
| `tests/` | 10 tests of the helper code |
| `reports/` | 61 figures, `captions.json`, `results.json`, `report.html`, `report.pdf`, `environment.json`, `EXAM_OPENED.txt` |

## Run it
```
python get_data.py            # downloads the 41 MB zip with the Kaggle CLI once, builds data/hospital_year.parquet
# execute notebooks 00 to 03 in order, then
python build_report.py
```
A smoke run on every 4th hospital of the real file: `./smoke.sh 00_what_we_have` and so on.

## Limits
- The file has no patient mix (age, diagnosis, income). Context here means hospital type, owner, place, size, response rate and clinical comparisons, so "patient mix" can only enter through proxies such as state and response rate.
- Survey results are for hospital-years with enough answers; children's hospitals and some small hospitals are missing, so the study says nothing about them.
- The luck-only noise is a lower bound (independent answers); real surveys have weights and clusters.
- The year labels follow the publication year, and only 2017, 2018 and 2019 are fully free of shared patients.
- No COVID-period survey window is in this file; the latest window ends June 2019.
- Observational data: nothing here says that changing a hospital's response rate would change its score.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
