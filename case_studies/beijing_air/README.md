# Beijing air: does knowing what is upwind help forecast PM2.5, or does the whole city just move together?

Twelve air-quality stations around Beijing wrote down hourly readings from 1 Mar 2013 to 28 Feb 2017 (420,768 rows). The task is to forecast PM2.5 (the smog particle number, in ug/m3) 1, 3, 6, 12 and 24 hours ahead, tested in time order with the last year sealed until the end.

Data: OpenML dataset 42933, a copy of UCI dataset 501 "Beijing Multi-Site Air Quality". Licence CC BY 4.0 on the UCI page (OpenML itself only says "Public"). Citation: Chen, S. (2017), UCI Machine Learning Repository, https://doi.org/10.24432/C5RK5G. Tracked in issue #66.

## What is different here
Most public notebooks for this file forecast one station (or all stations stacked) from lags and weather with an LSTM or boosted trees, often with a shuffled train and test split, and the stacked versions add neighbouring stations without asking why neighbours help. This study asks that question directly.

The idea: wind carries smog from one station to the next, so a station should see a change coming when the stations upwind of it change first. That is a physical claim, so I test it three ways before relying on it:
* **A compass check** (notebook 01): when the wind blows from A to B, A's 3-hour changes should show up at B a few hours later, and B's changes should not show up at A. I run it with the wind aligned, with the wind reversed and in calm air.
* **Placebo features** (notebooks 02 and 03): an upwind-weighted neighbour feature is compared with the same recipe pointed downwind and with the same recipe on a shuffled map of the stations. If the wind story is true, the real feature wins and the placebos do not.
* **The city-average baseline**: a plain average of the other 11 stations needs no wind at all. The wind-aware features have to beat a model that already has it.

The usual approach also misses how much a shuffled split flatters the score (measured here) and that the 12 sites use only 8 different weather series.

## Notebooks (jupytext percent files in `notebooks/`)
| file | what it does |
|---|---|
| 00_the_stations_and_the_file | columns, missing readings, PM2.5 above PM10 rows, weather sharing between sites, wind coding, the time plan |
| 01_rhythms_wind_and_hypotheses | daily and yearly rhythms, wind effects, station correlations, the compass check, surge and clearing event studies, nine written-down guesses with computed verdicts |
| 02_baselines_neighbours_and_placebos | simple rules, the random-split mistake, the neighbour ladder with placebos, horizon-aware arrival feature, tuning, where the gain lives, ridge, history length, surge classifier |
| 03_the_sealed_exam | the exam year opened once, day-bootstrap ranges, paired tests against placebos, early-warning alarm and cost curve, calibration, errors by station, month, hour and wind, worst day, permutation importance, SHAP, partial dependence |

72 figures in `reports/figures/`, each with a takeaway computed from the numbers in `reports/captions.json`; headline numbers in `reports/results.json`; `reports/report.html` and `report.pdf` hold everything.

## Results
All numbers are from `reports/results.json`; exam ranges are 95% ranges from resampling whole days.

| question | answer |
|---|---|
| Does wind carry changes between stations? | Yes. With aligned wind, 83.6% of station pairs lead in the wind direction; with the wind reversed 91.7% flip; in calm air the mean lead score is 0.012 against 0.149 for aligned wind. Best lag grows with distance over speed (rank correlation 0.48). |
| Do the models beat persistence on the exam? | A little. At 1 hour the average miss is 9.81 ug/m3 with own columns (range 9.16 to 10.44) against 10.51 for persistence; at 24 hours 48.5 against 57.98. |
| What do neighbours add? | At 3 hours the city average cuts the log-scale error by 5.78%, upwind by 4.66%, city plus upwind by 6.61%. |
| Is the wind direction real, judged by placebos? | Yes, partly. At 3 hours the upwind feature beats the downwind placebo by 0.0085 (range 0.0071 to 0.0101) and the shuffled-map placebo by 0.0051 (range 0.0038 to 0.0066). The horizon-aware arrival feature beats both placebos at 1, 3 and 6 hours. |
| Does wind add to the city average? | A small amount. On top of the city average, upwind features cut the 3-hour log-scale error by 0.0027 (0.87% of that model's error). The plain city average already delivers 70.9% of the full neighbour gain at 1 hour and 93.2% at 6 hours. Closeness-only weighting beats the upwind feature at 3 hours (by 0.0028, range 0.0016 to 0.0040). |
| Early warning of surges (clean now, 150 or more within 6 hours) | PR-AUC on the exam: own 0.124, city average 0.176, upwind 0.149, downwind placebo 0.143, city plus upwind 0.198. A surge is 1.94% of clean station-hours. At the threshold that caught 60% of surges on the holdout, the exam recall was 43.5% (own) and 41.7% (city plus upwind), with precision 9.8% and 16.2%. |
| Cost curve | If a missed surge costs 12 times a false alarm, the alarm saves 12.3% (own) and 24.5% (city plus upwind) against never alarming. |
| How much does a random split flatter? | 9.0% at 6 hours ahead with own columns and up to 16.4% at the worst horizon, on the same hours. |

In short: the wind effect is real and can be seen directly, and wind-aware features beat their placebos, but forecasts gain much more from knowing the city-wide level than from knowing which direction it came from. Guess scores: 5 of 9 confirmed in notebook 01, 3 of 9 in notebook 02 and 2 of 7 on the exam (see `NOTES.md`).

## Honest limits
* Station positions are not in the data. I typed approximate ones from public maps (they can be off by a couple of km). The compass check passing says they are good enough, but it does not prove precision.
* The 12 sites share 8 weather series, so the wind seen by two nearby sites is the same measurement.
* PM2.5 is above PM10 in 5.18% of rows, which cannot be right; I kept those rows.
* The exam is one year (Mar 2016 to Feb 2017) from one city. The alarm threshold chosen on a 2015-16 holdout caught fewer surges on the exam than on the holdout (43.5% against the 60% target), so thresholds drift between years.
* The cost ratio of a missed surge to a false alarm is an assumption I state, and the data cannot measure it.
* The worst station-days (for example Wanshouxigong on 3 Jan 2017, average miss 241 ug/m3) are all heavy-smog days; 19 of the 20 worst fall in Nov to Feb.

## Run it
```
python get_data.py                       # downloads 6 MB from OpenML into data/
python -m pytest -q tests                # causality checks, fold gaps, weights, bootstrap
BJ_SMOKE=1 jupyter nbconvert ...         # smoke mode: small sizes, output in /tmp/bj_smoke
python build_report.py                   # report.html and report.pdf from reports/
```
Notebooks 00 and 01 take seconds, 02 about 2 to 3 minutes and 03 about 1 minute on one CPU thread. Pure Python, no GPU.
