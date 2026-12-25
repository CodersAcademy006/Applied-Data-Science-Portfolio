# US air pollution 2000 to 2016: how much of "cleaner air" is monitors switching on and off?

**Data source:** [OpenML, data id 43586](https://www.openml.org/d/43586)

204 EPA air monitors, four gases (NO2, O3, SO2, CO), daily numbers from 1 January 2000 to 31 May 2016. The study separates the slow trend from the yearly season, checks how much a plain average is fooled by monitors opening and closing, looks for level shifts around dates people tie to air rules, and forecasts the last 29 months from the earlier years in a sealed exam.

Data: OpenML dataset 43586 "U.S.-Pollution-Data" v1 (a copy of the Kaggle dataset `sogun3/uspollution`, collected from the US EPA download pages). OpenML lists the licence as the Open Database Licence (ODbL) with database contents under their own terms; the numbers were produced by a US government agency. The file is 26 MB, `get_data.py` downloads it and no rows are republished here, only charts and summary numbers. Tracked in issue #69.

## What is different here
Most public notebooks on this file draw state maps and yearly averages, then fit a Prophet or ARIMA model on one city or on the pile of all rows. They add up whoever reported in a given month and call it "the air". They also split rows at random, which hurts here because **the file writes about 76% of its monitor-days several times** (a typical day appears 4 times), so a random split puts an exact twin of every test row into the training part.

This study builds everything around one question the usual notebooks skip: **how much of an apparent trend, break or forecast gain comes from which monitors happened to be switched on?**
* The **like-for-like index** compares every monitor only with itself (log value = monitor level + month effect, the matched-model idea from price statistics) and sets it against the plain average.
* Repeated monitor-days are collapsed first, and all tests run in time order.
* **Level shifts** are searched with a penalty calibrated on made-up series that have no break but the same month-to-month stickiness as the real data, and the policy dates are ranked against every other date plus a recession control.
* The trend slope used in forecasts comes either from the plain state average or from the like-for-like state index, and the two are compared on development tests and on the sealed exam.
* The last 29 months are sealed and opened once, with 95% ranges that resample whole monitors.

## Notebooks (jupytext percent files in `notebooks/`)
| file | what it does |
|---|---|
| 00_what_we_have | raw rows, the 4-times repeat, who monitors are, timelines, part-year monitors, units, negative readings, the 20-day rule |
| 01_audit_and_eda | six written-down guesses, plain against like-for-like averages for country, state and city, trend and season split (STL), season shapes, who changed most |
| 02_change_points_and_policy_dates | penalty calibration on null series, level shifts in 120 city series, six policy dates and a recession control ranked against random dates, churn-made breaks |
| 03_forecast_backtests | three rolling-origin tests, nine forecasters, tuning of the trend recipe, plain against like-for-like slope, since-break level, boosting, "I do not know" rule |
| 04_sealed_exam | the exam, bootstrap ranges, subgroups, prediction ranges, ablation ladder, permutation importance |

`reports/` holds 64 figures with computed captions, `results.json`, `captions.json`, `finalists.json` (settings locked before the exam), `report.html`, `report.pdf` and `environment.json`.

## Results
| quantity | value |
|---|---|
| file | 1,746,661 rows, only 412,856 different monitor-days, 204 monitors, 47 states, 176 city labels (155 with a single monitor) |
| monitors working per year | between 63 and 102; 36 of 142 monitors with 4 or more years run only April to October |
| national change 2000 to 2013, plain average / like-for-like | NO2 -44% / -41%, O3 +19% / +21%, SO2 -78% / -71%, CO -54% / -55% |
| churn gap (plain minus like-for-like, points) | NO2 -2.6, O3 -1.4, SO2 -6.5, CO +1.5 |
| 19 cities with 2 or more monitors | 38% of city-gas pairs differ by more than 5 points; median 2.4, largest 57 |
| share of monthly variation that is season | NO2 53%, O3 84%, SO2 20%, CO 37% |
| level shifts found (120 usable city series, penalty 6 x ln n) | 36 shifts, 16% of series; SO2 37%, CO 13%, NO2 10%, O3 3% |
| policy dates in the top 10% of all dates | 2 of 6 (NOx SIP Call 2004 for NO2, Cross-State rule 2011 for SO2); 1 of 4 recession control pairs also reaches the top 10% |
| plain-average breaks without a like-for-like partner (19 multi-monitor cities) | 64% (9 of 14), against 29% the other way round |
| backtest (3 tests, 42 to 56 monitors), error as % of level | seasonal naive 29.4, level + season 30.2, plus plain slope 26.6, plus like-for-like slope 26.2, boosting 25.0 |
| **exam**, 46 monitors, 29 months, error as % of level | seasonal naive 30.9 (95% range 27.3 to 34.4), boosting 26.6 (23.2 to 30.6), skill +14% |
| skill against naive per gas, 95% range above zero | NO2 +19%, O3 +15%, SO2 +14%, CO +9%; range clears zero for 3 of 4 gases (the CO range includes zero) |
| like-for-like against plain slope on the exam | closer for 54% of monitor-gas pairs, mean gain 0.55 points (95% range -0.01 to +1.10) |
| 80% prediction range built on development errors | covered 79% of exam values (NO2 76, O3 81, SO2 76, CO 82) |
| refusing the noisiest 20% of monitors | exam error 26.6 down to 21.5; refused monitors 43.4 |

**In plain words.** Taking the whole country, the plain average and the like-for-like index tell nearly the same story, so the headline "SO2 fell by about three quarters" is safe (the plain average overstates it by 6.5 points). The distortion is large for single cities and for level-shift hunting: in cities with several monitors, 64% of the shifts found in the plain average vanish when each monitor is compared with itself. For forecasting, swapping the plain slope for the like-for-like slope helps by about half a point of error, and on the exam that gain is too small to separate from zero. The part that matters most for next year's air is the calendar month, then last year's value in the same month, then the monitor's own level. Level shifts line up with two policy dates better than with most other dates, but the same test gives a recession date nearly the same rank, so timing alone cannot name a cause.

## Hypotheses (written before testing, verdicts computed)
* Notebook 1: 0 of 6 held. The closest misses: SO2 -71% and CO -55% fell most as guessed, but ozone rose 21% (guess: under 20% either way); ozone peaks in May (guess: June to August); season carries 37% of CO (guess: over half).
* Notebook 2: 3 of 4 held. The search found a break in 16% of series, below the 30% I guessed.
* Notebook 3: 3 of 6 held. Seasonal naive is not the worst forecaster (climatology over all years is), trend helps O3 a little too, and error does not grow with horizon for SO2.
* Notebook 4 (exam): 3 of 5 held. The development winner did still win, but its range overlaps the naive range on the four-gas average, so the hypothesis (range fully below) failed. The exam error was only 1.03 times the development error, below the 1.10 guessed.

## Honest limits
* Only 46 monitors can be forecast on the exam (a monitor needs 60 good months by 2013 and a reading in the last 24 months). A few monitors carry the ranges.
* Only 21 cities have two monitors or more, so the "inside one city" churn evidence rests on about 19 cities.
* 36 level shifts is a small count for ranking dates; ranks near 90 move with one or two series. The policy dates in `src/data.py` were written from memory of public EPA pages and are labels, not checked facts.
* Tuning chose the edge of its grid (slope fitted on 8 years, run forward up to 3 years, level over 5 years). A wider grid might choose more.
* The exam horizon reaches 29 months while the boosted model only practised up to 24.
* Nine monitors had a level shift in the last 3 years of development and their exam error is three times the rest; with n=9 treat that number as a warning, not an estimate.
* Notebook 0 describes the whole file including the exam months; no model setting comes from it.
* No weather, traffic or industrial data. The exam is one origin (end of 2013).

## How to run
```
python get_data.py                       # needs internet once; set SSL_CERT_FILE=/etc/ssl/cert.pem on a Mac if certificates fail
for f in notebooks/0*.py; do jupytext --to ipynb $f; jupyter nbconvert --to notebook --execute --inplace ${f%.py}.ipynb; done
python build_report.py
python -m pytest tests
```
Each notebook runs in under a minute on a laptop with one thread.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
