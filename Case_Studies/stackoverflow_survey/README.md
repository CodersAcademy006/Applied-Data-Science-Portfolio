# Stack Overflow Developer Survey: what do developers earn, and what makes them happy?

**Data source:** [Stack Overflow Developer Survey archive](https://github.com/StackExchange/Survey)

Issue: #21. Data: the public results file of the Stack Overflow Developer Survey, from the official StackExchange/Survey archive on GitHub (the files linked from survey.stackoverflow.co). Licence: Open Database Licence (ODbL). One row is one person who chose to answer, so the sample is self-selected.

## The two questions
1. What should a developer with a given profile expect to earn, and how wide is an honest range?
2. What goes with job satisfaction, and how much of it can a survey explain at all?

## What makes this study different
This is a survey, so the interesting work is in the survey craft, and a bigger model adds little.
- **Multi-select columns.** Languages, databases, clouds and roles are semicolon lists. They become 0/1 columns, and a skipped question stays unknown and never becomes "uses nothing".
- **Currency and outliers.** Typed pay is audited against the dollar column (one fixed rate per currency?), tiny and giant values get stated rules, and outliers are judged inside each country with a robust z-score.
- **Response bias.** Only part of the employed people give pay. A model of who answers feeds inverse-probability weights, and the study measures how much they move medians and whether training with them helps.
- **Country shrinkage.** 100+ countries, many with a handful of people. Country averages are pulled toward the overall average by an amount estimated from the data, checked against a mixed model and tested by country size.
- **Quantile regression and honest ranges.** Linear quantile models show how experience pays at the bottom and top; boosted quantile models with conformal widening give ranges whose promised coverage is tested on the sealed exam.
- **What predicts satisfaction.** Same discipline, modest expectations, a leakage rule (columns from the same question block stay out of the model) and a relative-pay hypothesis.

## Method in four notebooks (jupytext `.py` files in `notebooks/`)
| Notebook | What it does |
|---|---|
| 00_what_we_have | Eyeball raw rows, column families, skip logic, multi-select cells, junk codes, currencies, heaping, impossible experience, who is in the sample |
| 01_audit_and_eda | Logged cleaning rules, currency check, country outliers, who answers pay (model, weights, effective sample size), weighted vs plain medians, multi-select EDA, pay patterns, 9 hypotheses written before the tests |
| 02_models_on_dev_data | Napkin rules, a 9-rung model ladder, shrinkage experiments, outlier and weighting policies, tuning on a sample, ablation, learning curve, quantile regression, conformal ranges, satisfaction models |
| 03_final_exam_and_interpretation | Sealed exam opened once with bootstrap ranges, error slices, range calibration, permutation importance, SHAP, hand-made partial dependence, the satisfaction exam |

The split is a fixed rule on `ResponseId` (80% dev, 20% exam). Every figure goes through `reportkit` with a takeaway built from computed numbers. `build_report.py` writes `reports/report.html` and `reports/report.pdf`.

## Results
All values come from `reports/results.json`. Ranges are 90% bootstrap ranges on the untouched exam.

| Item | Value |
|---|---|
| Responses in the file | 30,903 rows, 212 columns (179 columns answered by under half) |
| Share with a usable pay figure | 39.3% of responses (12,145 rows); 50.5% of the employed |
| Who-answers model AUC | 0.884 (pay answers depend strongly on country and job type) |
| Best napkin rule, typical % off (exam) | 35.2% (country plus experience) |
| Final model, typical % off (exam, with range) | 28.9%, R2 0.545 (range 0.507 to 0.574); gain over the rule in R2 terms 0.054 to 0.075 |
| Promised 80% range, actual coverage (exam) | 79.3% after widening (73.5% before); high end is about 2.9 times the low end |
| Satisfaction R2 (exam, with range) | 0.074 (range 0.059 to 0.089) |

What stands out: country alone explains about 46% of the spread in log pay (in sample), and country is the top SHAP driver. Pay against the number of languages ticked is flat (rank correlation 0.04 raw, -0.04 inside country). The raw gender gap is -7.5% and grows to -11.5% after adjusting. Plain and country-equal global medians differ a lot ($85,096 against $73,923) because the plain median follows the countries that supplied the most answers. 8 of 9 written guesses held. Job satisfaction is barely predictable from this file.

## Run it
```
python get_data.py                 # full file, about 120 MB, into data/ (gitignored)
python -m jupytext --to ipynb notebooks/*.py
# run the notebooks in order 00, 01, 02, 03 (they share reports/*.json, so one at a time)
python build_report.py
```
Mac smoke test (10,000-row real sample, one thread): `python get_data.py --sample`, then `SO_SAMPLE=1 python -m pytest -q tests` and the notebooks with `SO_SAMPLE=1` (outputs go to `/tmp/so_smoke`). Kaggle: `kaggle/runner.py` and `kaggle/kernel-metadata.json`.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
