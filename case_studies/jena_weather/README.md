# Jena weather: how far ahead is each variable predictable beyond a simple calendar rule?

**Data source:** [OpenML, data id 46219 (source: Max Planck Institute for Biogeochemistry, Jena)](https://www.openml.org/d/46219)

A weather station on the roof of the Max Planck Institute for Biogeochemistry in Jena, Germany, wrote down 21 measurements every 10 minutes from 24 Nov 2003 to 24 May 2024 (1,078,742 rows, 24 columns, 20.5 years). This study forecasts six hourly variables (temperature, pressure, relative humidity, specific humidity, wind speed, sunlight) from 1 hour to 7 days ahead, plus a yes or no forecast for rain in the next 6 hours. Everything is tested in time order and the last 12 months are sealed until the final notebook.

Data: OpenML dataset 46219 "Weather-Beutenberg", licence CC BY 4.0, from https://www.bgc-jena.mpg.de/wetter/ (Max-Planck-Institut fuer Biogeochemie). Citation given on the OpenML page: "Max-Planck-Institut Fuer Biogeochemie - Wetterdaten", accessed 24 May 2024. Tracked in issue #80.

## What is different here
Public notebooks for this file mostly come in two kinds. One is the Keras and book example: the 2009 to 2016 file, an LSTM, temperature 72 hours ahead, one horizon and "tomorrow equals today" as the only rival. The other is the long-horizon benchmark kind (a one-year slice scored by MSE at a few fixed horizons). Both report one number per model and compare with persistence only. That rival gets weak very fast for anything with a daily cycle (temperature persistence misses by 4.5 C at 12 hours and by 2.6 C at 24 hours), so "skill against persistence" grows for reasons that have nothing to do with the model.

This study builds the whole question around that gap:
* **A ladder of simple rules.** Persistence, the calendar average (a smooth average for each hour of the day and day of year), and a damped persistence rule that starts from the calendar average and keeps a fading share of the current anomaly. Every model is scored against the best rung, which is the damped rule.
* **A skill atlas.** The gain over the damped rule for every variable, every horizon (1, 3, 6, 12, 24, 48, 72, 120, 168 hours) and every season, with the **predictability horizon**: the longest horizon at which a model still beats the damped rule by at least 5%.
* **Two rivals side by side.** The same trees are scored against persistence and against the damped rule, so the overstatement is a measured number (5.0 points for 24-hour temperature on the sealed year, up to 19 points for wind speed).
* **A sealed final year with day-bootstrap ranges**, a stale-calendar check (a calendar average fitted on old years makes the trees look better than they are) and a random-split check (a shuffled split adds 5.8 points to the trees' 24-hour temperature gain, but only 0.5 points to a straight-line model).
* **A file audit that changes the data**: 621 repeated timestamps and 8,906 leftover -9999 codes that the data page says were removed.

## Notebooks (jupytext percent files in `notebooks/`)
| file | what it does |
|---|---|
| 00_the_file_and_its_audit | columns, leftover -9999 codes, repeated timestamps, holes, formula checks, the logger temperature, stuck sensors, rain sensors, the time plan |
| 01_cycles_trend_and_hypotheses | daily and yearly rhythm, 16-year drift, how much the calendar explains, how fast surprises fade, wind and rain, seven written-down guesses with computed verdicts |
| 02_rule_ladder_and_ridge | persistence, calendar average, damped rule, ridge on 40 features, skill against both rivals, years of history for the calendar average, a random-split check for ridge |
| 03_boosted_trees_atlas | boosted trees on the same folds, the atlas by horizon and season, predictability horizons and their sensitivity to the 5% bar, stability across folds |
| 04_tuning_history_and_leaks | tuning grid, years of training history, rows needed, seeds, the random-split check for trees, own history against the other variables, shuffling by feature group |
| 05_the_sealed_exam | the sealed year opened with frozen settings, day-bootstrap ranges, development against exam, horizons with ranges, the stale-calendar check, months and worst days |
| 06_intervals_rain_and_what_the_model_uses | 80% prediction intervals, an "I do not know" option, a 6-hour rain forecast, SHAP and partial dependence |

76 figures in `reports/figures/`, each with a takeaway computed from the numbers in `reports/captions.json`; headline numbers in `reports/results.json`; `reports/report.html` and `report.pdf` hold everything.

## Results
All numbers are from `reports/results.json` and the figure takeaways. "Gain" means 1 minus (average miss of the trees / average miss of the damped rule). Ranges are 95% ranges from resampling whole days of the sealed year 1,000 times.

| question | answer |
|---|---|
| How good is the damped rule against persistence? | At 12 hours it cuts the temperature miss by 48% (2.34 C against 4.52 C on the validation years). The calendar average alone beats persistence from 12 hours on for temperature, from 6 hours for humidity and wind speed, from 3 hours for sunlight, from 48 hours for specific humidity and only from 72 hours for pressure. |
| What do the trees add on the sealed year at 24 hours? | Temperature 8.6% (range 5.6 to 11.2), pressure 10.9% (8.1 to 13.5), humidity 4.2% (2.5 to 5.8), specific humidity 6.3% (3.2 to 9.4), sunlight 7.3% (4.9 to 9.5), wind speed 0.5% (-1.0 to 1.9). In degrees: persistence misses 2.62 C, the damped rule 2.47 C, the trees 2.26 C. |
| Where is the predictability horizon (5% bar)? | Sealed year: temperature 48 hours, pressure 24, humidity 12, specific humidity 24, wind speed 6, sunlight 48. Validation years: 48, 24, 12, 24, 12, 24. The two agree for 4 of 6 variables; the others differ by one step on the hour grid. At 168 hours no variable has a gain whose range sits above 2%. |
| Does the validation result carry over to the sealed year? | Yes. Over the 54 variable-and-horizon cells the correlation of gains is 0.98 and the median change is -0.66 points. 37 of 54 cells have a range above zero on the sealed year. |
| How much does the choice of rival matter? | For 24-hour temperature on the sealed year the trees' skill is 5.0 points higher against persistence than against the damped rule. For wind speed at 24 hours the difference is 19 points. |
| Does a stale calendar average inflate the gain? | Yes. Without the refresh (shifting the calendar average by the last training year's anomaly) the sealed-year gain for temperature at 72 hours is 4.6% and with it 0.3%. The largest inflation anywhere is 7.4 points. |
| Does a random split flatter? | For the trees yes: +5.8 points for 24-hour temperature and up to 24.0 points elsewhere. For ridge only +0.5 points, because a straight line cannot memorise neighbouring hours. |
| Where does the gain come from? | The other five variables and the wind parts. Trees that see only the variable's own history and the calendar keep 26% of the 24-hour temperature gain. Shuffling and SHAP both put the other five variables first (48% and 53% of the total importance). |
| Are the intervals honest? | The 80% interval for 24-hour temperature holds 76.3% of sealed-year hours at 6.8 C average width. A fixed-width rival holds 78.0% at 7.8 C. Dropping the 20% widest intervals cuts the miss by 5.7%. |
| Rain in the next 6 hours | Rain follows in 22.6% of sealed-year hours. Brier skill over the calendar frequency 0.32, AUC 0.85, average precision 0.67. At an alarm rate equal to the rain rate the trees catch 59.8% of rainy periods with 59.8% of alarms right. |

Guess scores (guesses were written before each test): 4 of 7 confirmed in notebook 01, 4 of 8 in 02, 3 of 5 in 03, 4 of 6 in 04, 6 of 7 in 05 and 5 of 6 in 06. The rejected ones are listed in `NOTES.md`.

## Honest limits
* One station, one climate. The result "wind speed has almost nothing beyond the damped rule after 6 to 12 hours" is about this roof, hourly averages and this feature set.
* The models see only this station. A weather forecast built on a regional pressure map or numerical weather prediction would push every horizon out, and the atlas says nothing about that.
* The exam was opened twice. The first run used a calendar average without the refresh; the sealed year was 1.9 C warmer than that average, so I added the refresh (one setting, 365 days, nothing else tried) to every rule and reran all notebooks. Notebook 05 says so and marks that guess as added afterwards.
* The 5% bar for the predictability horizon is a choice. Moving it between 2% and 10% moves the average horizon from 62 to 10 hours on the validation years, and the horizon differs between folds for 3 of 6 variables (humidity 168, 12 and 12 hours; specific humidity 24, 24 and 48; sunlight 24, 48 and 24).
* For sunlight, the standard rival in solar forecasting is "smart persistence" (keep the current share of clear-sky light). I did not build it, so the sunlight gains are against a weaker rule than the best one in the literature.
* At 120 and 168 hours the trees can be worse than the damped rule (the sealed-year temperature gain is -8% at 168 hours, with a lower range end of -11%). Those cells are shown as they are.
* The logger temperature column (Tlog) reads about 10 C above the air temperature and jumps in 2008. Its meaning is not described on the data page. I did not use it.
* A stuck humidity sensor shows one value for up to 112 hours in Dec 2022. I kept those rows.
* Timestamps are on a fixed UTC+1 clock; hour-of-day statements use that clock.
* Wind speed and sunlight are scored by average absolute miss; sunlight is exactly 0 at night in half of all hours, so percentages of miss are computed on averages over all hours.

## Run it
```
python get_data.py                       # downloads 41 MB from OpenML into data/ and builds the hourly table
python -m pytest -q tests                # no-future-information checks, fold gaps, refresh, bootstrap (uses made-up data)
JW_SMOKE=1 jupyter nbconvert ...         # smoke mode: smaller samples
python build_report.py                   # report.html and report.pdf from reports/
```
Notebooks 00 to 02 take under 20 seconds each, 03 to 05 about 30 to 45 seconds and 06 about 10 seconds on one CPU thread. Pure Python, no GPU.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
