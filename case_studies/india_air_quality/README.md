# India air quality: how much do missing readings change the city ranking and the 2020 lockdown drop?

Daily readings from 110 monitoring stations in 26 Indian cities, 1 January 2015 to 1 July 2020 (108,035 station-days). PM2.5, the usual smog number, is empty on 20.0% of station-days. People still rank cities and report the lockdown drop from this file. This study measures how much those two answers depend on what is done about the empty days.

Data: Kaggle dataset `rohanrao/air-quality-data-in-india`, compiled from India's Central Pollution Control Board (CPCB), licence CC0 on the Kaggle page. `get_data.py` downloads it and no rows are republished here. Tracked in issue #107.

## What is different here
The popular notebooks for this file average whatever each city reported, sort the cities, and compare 2020 with 2019 or before with after 25 March, filling blanks forward or backward. The number of stations behind a city changes a lot (Delhi 10 in 2015 and 36 in 2020), some cities only appear in 2020, and nobody says how far the answer would move under another reasonable choice.

This study treats the empty days as the subject:
* The holes are counted, dated and checked for being unusual days.
* Gap filling is tested by **hiding readings that exist**, in blocks as long as real outages.
* The city ranking is recomputed under ten rules, then with filled values redrawn 300 times, then with no model at all (worst-case fills), so some city pairs come out as "cannot be ordered".
* The lockdown drop is computed under up to 72 combinations of file, mean or median, coverage rule and comparison period.

The us_pollution study asks how monitor churn bends a long trend. This one asks what the missing values themselves do to a ranking and a before/after comparison.

## Notebooks (jupytext percent files in `notebooks/`)
| file | what it does |
|---|---|
| 00_what_we_have | raw rows, station starts, empty cells, the city file against its own stations |
| 01_holes_and_headlines | gap lengths, unusual-day check, five guesses, ranking rules, lockdown specifications |
| 02_filling_the_holes | hide-and-fill test on 2017 to 2019, simple rules, ridge and boosted trees, single-day shortcut, tuning |
| 03_exam_and_headlines | sealed 2020 exam, ranges and calibration, error by subgroup, two kinds of interpretation, ranking and lockdown with uncertainty |

`reports/` holds 76 figures with computed captions, `results.json`, `captions.json`, `narrative.json`, `finalists.json` (settings locked before the exam) and `environment.json`.

## Results
All numbers are from `reports/results.json` or the captions.

| quantity | value |
|---|---|
| station-days with no PM2.5 | 20.0% |
| missing station-days that sit in gaps of a week or longer | 91% |
| city file equals the plain average of its stations | 73% of city-days |
| 2019 ranking, cities every rule can score | 14; 3 of them move 3 or more places between rules |
| 2019 ranking with model-filled holes | 6 of 23 cities keep one rank in at least 95% of draws |
| city pairs that cannot be ordered under worst-case fills | 15% |
| Delhi lockdown drop over all combinations | 31% to 48%, median 44% |
| cities with a drop under every combination | 12 of 18 |
| same stations both years: cities with a drop whose 95% range stays below zero | 13 of 17 |
| **exam**, 5,101 hidden 2020 readings, average miss | boosted trees 10.5 ug/m3 (95% range 9.0 to 12.1), simple rule 10.7 |
| exam gain of the model over the rule | +0.16 ug/m3 (-0.15 to +0.49), within noise |
| 80% range, after widening on 2019 | holds 80.5% of exam readings |

**In plain words.** The top of the ranking is fairly stable (Delhi, Patna, Lucknow, Gurugram) and Delhi's lockdown drop is large whatever you choose. Trouble starts with cities that have one station or a short record. The fill model is barely better than "city average today plus this station's usual habit", so use the simple rule.

## The questions, one by one

### Q1. Are the holes mostly short blips? (H1)
* **Thought:** more than half of missing station-days sit in gaps of 7 days or more.
* **Done:** measured every run of empty days.
* **True:** 91% do, although 44% of gaps last one day.
* **Consequence:** the fill test hides real-length blocks.
* **Verdict: CLOSED** (held).

### Q2. Do stations go quiet on unusual days? (H2)
* **Thought:** neighbours read at least 5% differently on a station's missing days.
* **Done:** compared within the same station and calendar month.
* **True:** +5.5% on average, with a 95% range of -1.6% to +11.7%, and cities run from -42% to +21%.
* **Consequence:** there is no single direction of bias to correct. It differs by city.
* **Verdict: SPLIT** (the size passes, the range includes zero).

### Q3. Do reasonable rules change the ranking? (H3)
* **Thought:** at least 3 cities move 3 or more places.
* **Done:** ten rules for 2019.
* **True:** exactly 3 of 14 did, the most being Hyderabad. Rules also disagree on which cities can be ranked at all.
* **Consequence:** publish a rank with its rule, and mark thin cities.
* **Verdict: CLOSED** (held, only just).

### Q4. Is Delhi's lockdown drop solid? (H4)
* **Thought:** between 20% and 60% under every combination.
* **Done:** 72 combinations.
* **True:** 31% to 48%.
* **Consequence:** the direction and rough size are safe for Delhi.
* **Verdict: CLOSED** (held).

### Q5. Is the drop just as solid elsewhere? (H5)
* **Thought:** for a third of cities or more, estimates span over 10 points.
* **Done:** the same combinations for every city.
* **True:** 83% of 18 cities span more than 10 points and 6 can be shown rising or falling. The comparison period moves the answer most (16.0 points). Mumbai is the clearest case: only one of its stations reported in the 2019 window, and on its own it shows +71% while the city file shows -1%.
* **Consequence:** quote the comparison period and station count with any city figure.
* **Verdict: CLOSED** (held).

### Q6. Does hiding single days flatter a fill method? (H6)
* **Thought:** the error looks at least 20% smaller.
* **Done:** same model, single hidden days against real-length blocks, 2019.
* **True:** 16% smaller for the model, 40% smaller for straight-line filling.
* **Consequence:** still test with blocks; how flattering the shortcut is depends on the method.
* **Verdict: SPLIT** (failed for the model, far past the bar for straight-line filling).

### Q7. Is a model worth it? (H7)
* **Thought:** boosted trees beat the best simple rule by 5% or more.
* **Done:** three time-ordered years, then the sealed 2020 exam.
* **True:** 1.8% on development. On the exam the gain's range includes zero.
* **Consequence:** the simple rule is enough for this file.
* **Verdict: CLOSED** (failed).

### Q8. Can the fill say how unsure it is? (H8)
* **Thought:** the 80% range holds 75% to 85% of exam readings.
* **Done:** quantile models widened by their 2019 shortfall.
* **True:** 80.5%.
* **Consequence:** the ranges are usable on average. Coverage by gap length runs from 74% to 85%.
* **Verdict: CLOSED** (held).

### Q9. Does the fill hold up in 2020? (H9)
* **Thought:** exam miss at most 1.15 times the 2019 miss.
* **Done:** same recipe, both years.
* **True:** 0.78 times in ug/m3, and 1.14 times when measured as a share of the average level.
* **Consequence:** the smaller raw miss comes from cleaner 2020 air, so compare shares too. The share version passes by 0.01.
* **Verdict: CLOSED** (held).

## What this study cannot state
* Why a station went quiet. The file has no maintenance log, and the status column says nothing about single days.
* What the air was on a missing day. Worst-case fills use each station's own 5th and 95th percentiles, and reality can fall outside them.
* That the lockdown caused the change. There is no weather data, so wind and rain in spring 2020 are mixed in.
* How the city file was built. It differs from its stations on 27% of city-days and the files do not say why.
* Anything about places without stations, or about one-station cities beyond that one spot.
* Long outages: the model practised on blocks of up to 60 days, and many real gaps are longer. Filled values flatten the peaks (the dirtiest band is filled far too low).
* The exam covers half a year (January to 1 July 2020). Parts 0 and 1 describe the raw 2020 readings; no model setting came from them.

## Run it
```
python get_data.py                       # needs the Kaggle command line tool and credentials
for f in notebooks/0*.py; do jupytext --to ipynb $f; jupyter nbconvert --to notebook --execute --inplace ${f%.py}.ipynb; done
python build_report.py
python -m pytest tests
```
Each notebook runs in under a minute on a laptop with one thread.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
