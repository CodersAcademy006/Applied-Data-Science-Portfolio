# Household electricity use: forecasting tomorrow, and how far ahead is too far

**Data source:** [UCI, Individual household electric power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

One home near Paris, one meter reading every minute for almost four years (16 Dec 2006 to 26 Nov 2010). The study asks how much electricity the home will use tomorrow and in the days after, and whether a model beats simple rules such as "same weekday last week".

Data: UCI "Individual Household Electric Power Consumption" (2,075,259 rows, 9 columns), licence CC BY 4.0, https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption . Citation: Hebrail, G. and Berard, A. (2006), UCI Machine Learning Repository. Tracked in issue #9.

## What is different about this study
It is a time series, so it is built around time-ordered tests.
* Rolling-origin backtest: three 90-day blocks, each preceded by a 7-day gap, each trained on more history than the last.
* The last 180 measured days are sealed and opened once (notebook 03).
* The blank (`?`) minutes are kept as unknown. A day counts as measured only when 90% of its minutes have a reading. Zero-filling is tested as an experiment and reported.
* Simple rules first (last value, same weekday, average of 4 same weekdays, 7-day average, same day last year), then Holt-Winters, then gradient boosting on lag features.
* Error against forecast horizon (1 to 14 days ahead), prediction-interval coverage (normal, conformal, quantile boosting), odd days, error by hour, weekday, month and holiday period, SHAP and permutation importance, partial dependence.

## Notebooks (jupytext percent files in `notebooks/`)
| file | what it does |
|---|---|
| 00_the_meter_and_its_gaps | raw lines, units, sanity checks, blank stretches, the rule for measured hours and days |
| 01_rhythms_and_odd_days | STL decomposition, autocorrelation, nine written-down guesses with computed verdicts, hour-by-weekday and hour-by-month, odd days |
| 02_backtests_and_horizon | rules, Holt-Winters, ridge, random forest, gradient boosting, tuning, ablation, unknown-day handling, window and gap, horizon curve, intervals, hourly model |
| 03_sealed_forecast | the exam, block bootstrap, interval calibration, error cuts, worst days, SHAP, permutation, partial dependence |

## Results
The model forecasts tomorrow a bit better than the simple rules, but on the sealed exam the gap is smaller than the noise.

| quantity | value |
|---|---|
| exam average miss, gradient boosting | 3.9 kWh per day (95% range 3.27 to 4.70) |
| exam average miss, best simple rule picked on development days (average of the last 7 days) | 4.1 kWh per day (range 3.40 to 4.99) |
| how often the model beats that rule in 200 resampled exams | 83%, with an average gap of 0.19 kWh whose range (-0.56 to +0.22) includes zero |
| 90% interval coverage on the exam (conformal / normal / quantile) | 94% / 94% / 91% |
| gain over seasonal naive, 1 day and 14 days ahead (development) | 29% and 25% |

On the development backtest the model beat the best rule by 9.5% (4.30 against 4.75 kWh), and the weekly pattern and the winter peak are strong (winter uses 1.95 times as much as summer). On the six-month exam that lead shrank to about 5% and the ranges overlap, so I call it a small edge and not a clear win. Intervals were close to their promise on average, but the 30-day rolling coverage of the conformal interval swung between 80% and 100%.

Things worth knowing: 1.25% of minutes are blank, six stretches of a day or more hold 95% of them, and 24 days are unknown. 28 days sit far from the usual pattern.

## Honest limits
One household; no weather data; the exam is six months from one period; holidays are French public holidays plus a rough break calendar. Notebook 01 describes all measured days including the sealed ones, but no model setting comes from it.

## Run it
```
python get_data.py --sample           # about 20 seconds: small tables built from every row, plus a 20k-row minute sample
POWER_SAMPLE=1 python -m pytest -q tests
./smoke.sh 02_backtests_and_horizon   # smoke mode: real series, small sizes, output in /tmp/power_smoke
python get_data.py                    # full: also keeps every minute row (run on Kaggle)
python build_report.py                # report.html and report.pdf from reports/
```
`kaggle/runner.py` runs all of it on a Kaggle CPU kernel.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
