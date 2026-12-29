# Fitbit steps: what does a personal baseline add to tomorrow's forecast?

**Data source:** [Zenodo record 53894](https://zenodo.org/records/53894)

Thirty-five people let a Fitbit tracker record their steps, sleep and heart rate for about two months in spring 2016 (Crowd-sourced Fitbit datasets, Zenodo record 53894, licence CC-BY-4.0, two zip files of about 46 MB). This study forecasts each person's steps for the next day and asks one question: how many days of a person's own history are worth having, compared with a model that has only seen other people and with a model that already sees the last week of steps?

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different here
The usual public work on this data (the Kaggle "Fitbit Fitness Tracker" set and the Bellabeat case studies built on it) cleans the daily file, joins sleep and reports correlations such as steps against calories. Hardly any of it forecasts, and none that I found holds out whole people. This study builds everything around one question and a ladder of three levels of knowledge about a person:
1. **Stranger**: the model knows the weekday and nothing about the person (it was trained on other people only).
2. **Lag-aware**: it also sees the person's last week of steps (yesterday, the day before, the 3 and 7 day averages, the same weekday last week).
3. **Personal baseline of k days**: the average miss of either model over the person's own k most recent days, added to the forecast and trusted k/(k+tau) of the way (shrinkage, so a few days count for little).

Every score is person-held-out (the model never trains on the person it forecasts) and time-held-out (it never sees dates after the forecast window). The study also measures two common shortcuts: shuffling rows into a random split, and keeping days when the tracker was off as zero steps.

## Data and splits
35 people, 12 March to 12 May 2016, 1,935 person-days. Daily steps are added up from the minute table because it is the only table that covers everyone (the tracker's own daily summary covers 1,373 person-days). A **worn day** needs all 1,440 minutes and at least 30 minutes with a step; other days stay unknown, never zero. Forecast target: steps on day t+1, known features up to day t. Development window V is 15 to 28 April; the sealed exam is 29 April to 11 May (notebooks 00 to 02 cannot see those days). The population model for a person is trained on other people's days before the window starts.

## Results
All numbers come from `reports/results.json`. "MAE" is the average miss in steps per day (lower is better). Ranges come from resampling whole people.

- **Wear audit.** 245 of 1,535 whole days (16.0%) fail the worn rule, and they come in runs: median run 2 days, longest 25 days. The share of worn days went up over the study (75.1% in the first 14 days, 89.1% in the last 14), the opposite of what I guessed.
- **People differ as much as their own days do.** Between-people differences carry 49.7% of the variance of daily steps. Averages run from 3,154 to 17,239 steps per worn day.
- **Hypotheses (8 in notebook 01, 7 in notebook 02).** Right: not-worn days come in runs, the busiest hour is 19:00, the population model beats "same as yesterday" by 18.5%, a stranger with 14 days of history gets within 5% of the lag-aware model, adding sleep changes the lag-aware error by 0.25%, and keeping zeros hurts the plain 14-day average by 12.7% on window V. Wrong: weekends are lower for most people (only 55.9% of people), most variance is between people (49.7%), yesterday's correlation above 0.2 (it is 0.17), sleep barely matters (within-person correlation of -0.20 with same-day steps), calories follow steps weakly (0.51 within people), a random split flatters the score by 10% (3.0%), shrinkage beats the plain average at every k up to 7 (4 of 5), and the gain from history is larger for people far from the crowd in the lag-aware model (0.23).
- **Split check.** A random shuffle of rows scores 3.0% lower error than holding out people for this model, because the last-week features already describe the person.
- **The ladder on window V.** A stranger is off by 3,917 steps a day. A lag-aware model is off by 2,798. A stranger with 14 days of the person's own history is off by 2,803, so two weeks of history buy about what one week of recent steps gives for free. On top of the lag-aware model, a personal baseline cuts the error by at most 0.51%.
- **Sealed exam (24 people, 275 forecast days).** Stranger 3,569, same as yesterday 3,574, last 7-day average 2,895, lag-aware 2,770, lag-aware plus 14 days of history 2,767. The stranger with history reaches 2,766 at 7 days and 2,872 at 14 days. Personal history cuts the stranger's error by 20% at 14 days (range 7% to 31%) and the lag-aware model's by 0.12% (range -0.61% to 0.86%). The lag-aware model beats the best simple rule (the 7-day average) by 4.3% (range -2.5% to 9.6%), which is a small edge that the range does not separate from zero.
- **Who gains.** The stranger model gains most for people far from the crowd (rank correlation 0.84 in development, 0.42 on the exam). The lag-aware model gains nothing systematic (0.23 and 0.09). On the exam, 12 of 24 people have a lower error with the 14-day offset.
- **Zeros.** Keeping not-worn days as zeros raised the error of the plain 14-day average by 12.7% on window V and 24.7% on the exam. For the lag-aware model with no history the change was +5.1% on window V and -0.2% on the exam.
- **Intervals.** 90% ranges sized on window V cover 91% (stranger), 87% (stranger + 14 days), 87% (lag-aware) and 88% (lag-aware + 14 days) of exam days. Their median widths are 18,309, 12,845, 13,837 and 13,778 steps, so personal history makes the stranger's range about 30% narrower.
- **What the model uses.** Permutation importance ranks yesterday (lag1) first, partial dependence ranks the 7-day average first; the rank correlation between the two methods is only 0.10, because the last-week columns overlap.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | tables, people, days, which table covers whom |
| `notebooks/01_audit_and_eda` | wear rule, people and rhythms, 8 hypotheses with computed verdicts |
| `notebooks/02_baselines_and_experiments` | yardsticks, split check, tuning, the ladder, who gains, zeros, error analysis |
| `notebooks/03_exam_and_interpretation` | sealed exam, subgroup errors, intervals, two importance methods |
| `src/` | `data.py` (rules, windows, sealed split), `features.py`, `models.py`, `nbutil.py` |
| `tests/` | 6 tests: unknown stays unknown, features see only the past, exam stays sealed, a person never trains their own forecast |
| `reports/` | 79 figures, `captions.json`, `results.json`, `config.json`, `report.html`, `report.pdf`, `environment.json` |

## Run it
```
python get_data.py            # downloads two zip files (46 MB) from Zenodo once; on a Mac set SSL_CERT_FILE=/etc/ssl/cert.pem if certificates fail
# execute notebooks 00 to 03 in order (jupytext --to ipynb, then nbconvert --execute), then
python build_report.py
```
Each notebook runs in under 40 seconds on one thread.

## Limits
- 35 people and 13 exam days each: differences of a percent or two between methods cannot be told from luck, and many ranges above include zero.
- The people in the exam are the same people as in development (later dates). The shrinkage strength tau was chosen on window V, so the development curves are a little optimistic.
- Two months in one spring: no seasons, and shared events (holidays, weather) hit everyone at once.
- Not-worn days are defined by a rule (30 moving minutes), not by a sensor flag. A real sedentary day with under 30 moving minutes would be dropped.
- Sleep and heart rate cover only some people, so they play a small part.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
