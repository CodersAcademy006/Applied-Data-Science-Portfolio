# ACS PUMS: pay, jobs and commutes with honest survey error bars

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
Numbers are filled in after the full run from `reports/results.json`.

* TODO-after-run: person rows, households, people represented
* TODO-after-run: weighted vs plain numbers (hypothesis H1), design effect (H2)
* TODO-after-run: sex pay gap raw and after controls (H3, H4)
* TODO-after-run: race and ethnicity gaps (H11)
* TODO-after-run: commute shares (H8 to H10)
* TODO-after-run: exam score against the best one-line rule, with ranges
* TODO-after-run: fairness slice findings (sex, race, intersections)

## Limits
* One state and one year.
* Wages exclude tips; part of each answer was filled in by the Census (share reported in notebook 0 and 1).
* The model describes the pay patterns that exist. It says nothing about what pay should be.
