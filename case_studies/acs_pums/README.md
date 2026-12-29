# ACS PUMS: pay, jobs and commutes with honest survey error bars

**Data source:** [US Census Bureau, ACS 2024 1-Year PUMS](https://www.census.gov/programs-surveys/acs/microdata.html)

**Question.** The American Community Survey (ACS) interviews about 1 in 40 US households a year. The Census Bureau publishes the answers as PUMS, one row per person, with a person weight and 80 replicate weights. For one state (Pennsylvania, 2024 1-Year file) this study asks: how much do people earn per hour, who commutes how, do women and men and different race groups see different pay and different model errors, and how much do the survey weights change the picture?

**Data.** US Census Bureau, ACS 2024 1-Year PUMS person file for one state, from `https://www2.census.gov/programs-surveys/acs/data/pums/`. The Census Bureau publishes this as US federal statistical data. The download page states no separate licence terms; cite the Census Bureau as the source and read the Census data-use notice before reuse. The state file is a 23 MB zip (94 MB csv, 134,347 person rows, 286 columns including PWGTP1 to PWGTP80). Nothing from the raw download is committed (`data/` is gitignored); `get_data.py` fetches it with curl.

**Run mode: LIGHT.** The full state file fits comfortably in memory on a laptop. Set `ACS_STATE` (default `pa`) and `ACS_YEAR` (default `2024`) to change the file.

## What is inside
| Notebook | What it does |
|---|---|
| `00_what_we_have` | Reads raw rows, household structure, empty cells, weights, replicate weights in action, Census-filled answers, pay and commute codes. |
| `01_audit_and_eda` | Row funnel, impossible-value counts, 12 guesses written before testing with computed verdicts: weighted vs plain numbers, four ways to size an error bar, pay gaps by sex and race with Oaxaca-Blinder split, education, age, occupation and industry structure, commute mode and time, working from home. |
| `02_wage_model` | Predicts log hourly pay. Dumb rules first, ridge and boosting, weighted vs unweighted training, tuning on a 15% sample, block ablation, sex-and-race-blind vs aware model, leakage canary, held-out areas, learning curve, calibration and residuals. |
| `03_final_exam_and_interpretation` | Untouched exam households (20%, fixed hash), replicate-weight and household-bootstrap ranges, fairness slices by sex, race, intersections, age, education and occupation, permutation importance, SHAP, hand-made partial dependence. |

Sections of the code: `src/survey.py` (replicate-weight statistics, weighted regression, Oaxaca-Blinder, variance shares, household bootstrap), `src/features.py`, `src/models.py`, `src/data.py`, `src/plots.py`. Figures and their computed takeaways land in `reports/`; `build_report.py` makes `reports/report.html` and `report.pdf`.

## How to run
```
python get_data.py                       # download, cache parquet, make a 10,000-row smoke sample
for nb in 00_what_we_have 01_audit_and_eda 02_wage_model 03_final_exam_and_interpretation; do
  jupytext --to ipynb notebooks/$nb.py -o notebooks/$nb.ipynb
  (cd notebooks && jupyter nbconvert --to notebook --execute --inplace $nb.ipynb)
done
python build_report.py
ACS_SAMPLE=1 python -m pytest -q tests   # tests on the 10,000-row sample
```
Set `ACS_SAMPLE=1` for a smoke run on the sample (figures then go to `/tmp/acs_smoke`).

## How errors are sized
The standard error of any estimate is `sqrt(4/80 * sum over r of (estimate_r - estimate)^2)`, where `estimate_r` is the same estimate computed with replicate weight r. Ranges shown are 90% (1.645 standard errors), the Census convention. Train and test splits keep whole households together.

## Results
All numbers come from `reports/results.json`. Ranges are 90% ranges from the 80 replicate weights.

* **Size.** 134,347 person rows in 63,027 households, standing for about 13.1 million Pennsylvanians. After weights, the sample is as informative as about 63,400 independent people. The Census filled in part of the wage answers for 19.6% of all rows and 21.2% of wage workers.
* **Weights matter for some numbers and not for others (H1, H2).** 7 of 10 headline numbers move by more than 1.645 standard errors if you ignore the weights, for example mean age and the Hispanic share. Pay and commute minutes barely move. The replicate-weight error bar for mean log wage (0.469) came out a bit smaller than the textbook one (0.506), so H2 was not supported.
* **Pay gap by sex (H3, H4).** Women's median hourly pay is 86.6% of men's (range 83.5% to 89.6%). In log points the raw gap is 15.2 and 12.2 are left after the full set of controls (range 11.2 to 13.2). About 39% of women and men would have to switch occupation to even out the sexes (dissimilarity index 0.39).
* **Race and ethnicity (H11).** Black workers: raw gap -27.0 log points, -11.1 after controls. Hispanic workers: raw -25.7, -4.4 after controls.
* **Commutes (H8 to H10).** 76.4% drive. The between-area spread in transit use is 19.1 times what sampling noise alone would give. The top income fifth of areas travels 32.8 minutes against 25.3 for the bottom fifth. Working from home is 22.7% for bachelor degrees against 7.7% for high school.
* **Exam (8,698 untouched workers).** The final model explains 43.0% of the variation in log hourly pay (range 40.8% to 45.2%). The best one-line rule (education by occupation group) explains 29.3%. The gain over the rule is at least 12.1 points in 95% of bootstrap draws. 41.7% of predictions land within 25% of the true hourly pay.
* **The model does not use sex or race.** Adding them lifted the score by only 0.010, below the bar set in advance, so the shipped model leaves them out. It still reproduces 49% of the actual sex gap through the other columns.
* **Fairness slices.** Women are predicted about 10.6 log points too high (range 8.1 to 13.0), which is close to the size of the leftover gap. No race group has a bias that differs from White workers.
* **Honest checks.** Scores on areas the model never saw are 0.348 against 0.430 on the exam, so part of the skill is local. Permutation importance and SHAP agree on ranking (Spearman 0.98). 10 of 12 written guesses were supported.

## Limits
* One state and one year.
* Wages exclude tips; part of each answer was filled in by the Census (share reported in notebook 0 and 1).
* The model describes the pay patterns that exist. It says nothing about what pay should be.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
