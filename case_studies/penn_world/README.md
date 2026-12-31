# Penn World Table 11.0: which countries converge, and how honest is the score?

**Data source:** [Penn World Table 11.0, Groningen Growth and Development Centre](https://www.rug.nl/ggdc/productivity/pwt/)

Rich countries and poor countries started the 1950s far apart. This study asks two linked questions on the Penn World Table (PWT) version 11.0 (185 countries, 1950 to 2023, licence CC BY 4.0, Groningen Growth and Development Centre, doi 10.34894/FABVLR). First, which groups of countries close the gap to the USA? Second, if we forecast a country's growth over the next five years, how much should we believe the score a validation scheme gives us?

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different here
The usual public work on this table is one regression of growth on starting income (the slope is read as the convergence speed), sometimes a forecast for about a dozen countries, and a single score from a random split of rows. This study puts a **validation audit** at the centre:
1. **The same model is scored four ways** (random rows, random rows with a 4-year buffer, held-out countries, forward in time) and then compared with a **sealed exam of the final years** (origin years 2014 to 2018, windows ending 2019 to 2023, which include the 2020 shock, plus 37 countries development never saw). The question is which scheme told the truth.
2. **A leakage dial.** Neighbouring years of one country share four of their five target years. Widening a buffer around every hidden row shows the inflation falling as the overlap goes away.
3. **Tuning under each scheme.** The settings picked by random rows are re-scored on splits that did not pick them.
4. **A convergence thread with written guesses.** Nine guesses about convergence and persistence, written before testing, and who catches up measured on the sealed years, with country-level bootstrap ranges and prediction intervals that say "I do not know" in a measured way.

The usual baselines (textbook beta line, persistence, ridge, boosted trees) are all here as the supporting cast.

## Data and splits
PWT 11.0, one row per country and year, 13,690 rows, 51 columns, 5.8 MB Excel file from the Dataverse link on the PWT page. Target: average yearly growth of real GDP per person (output side) over the next 5 years. Features come from the origin year and earlier: income gap to the USA, last two five-year growth rates, investment share, human capital, population growth, labour share, price levels, trade share, workers per person, productivity level, capital per output, hours worked. There are 10,276 usable forecasting rows.

- **Development:** origin years 1955 to 2008 for 148 countries, 6,477 rows (windows end by 2013).
- **Sealed exam:** origin years 2014 to 2018 for all 185 countries (925 rows), including 37 hidden countries (185 rows). A purged gap keeps every development window out of the exam years.

## Results
Numbers come from the latest full run on the Mac (`reports/results.json`).

- **Who converges.** Average growth against starting income: slope +0.0017 for 1960 to 1990 (range -0.0026 to +0.0052, no convergence), -0.0065 for 1990 to 2019 (range -0.0092 to -0.0039), -0.0077 for 2000 to 2023. The spread of log income across a fixed set of countries peaked in 1995 and fell from 1.32 (2000) to 1.20 (2019), a 9.3% drop. Of 182 countries, 113 are clearly converging on the USA over 1990 to 2019, 44 are stuck and 25 are diverging. The share of countries growing faster than the USA, poorest quarter by 1990 income: 54% (1990 to 2005), 83% (2005 to 2019), 37% (2019 to 2023).
- **Hypotheses.** 6 of 9 written guesses held. Wrong: past growth predicts future growth only weakly (correlation 0.19, guess was above 0.3); origin year alone explains 8.5% of growth variance (guess was above 15%); the poorest quarter was not less likely to catch up than the second quarter (54% against 53% in 1990 to 2005).
- **The audit (boosted trees, 5 folds, same rows).** Random rows +19.4% skill, random rows with a 4-year buffer +4.7%, held-out countries +8.6%, forward in time -1.7%. Ridge: +12.5%, +5.4%, +10.3%, +2.9%. Skill means the share of squared error removed against always guessing the training mean. In a random split, 95.6% of hidden rows have a same-country training row within one year.
- **The dial.** Boosted skill falls from +19.4% with no buffer to +4.7% at 4 years and -7.4% at 8 years. Six different random seeds per scheme: the worst random-row seed (+19.4% or more) beats the best held-out-country seed by 9.1 points.
- **Tuning.** Random rows pick depth 8 with at least 10 rows per leaf; held-out countries pick depth 5 with at least 150. Re-scored on splits that did not pick them, the random-row pick gets +8.6% (held-out) and -10.3% (forward); the held-out pick gets +11.8% and -1.8%.
- **The exam.** Skill against the development mean: beta line +0.4% (range -0.5 to +2.9), ridge -6.5% (-18.3 to +1.5), boosted -12.8% (-24.7 to -2.8). The score each scheme promised for boosted trees was 32.2 points too high (random rows), 17.5 (buffered), 21.3 (held-out countries) and 11.0 (forward in time); forward in time was the closest for both models. The ten worst ridge misses (Venezuela and a few other collapses) carry 55% of the squared error; in absolute-error skill ridge is -4.3% and the beta line +1.8%. Leaving out the worst country (VEN) changes nothing about the order.
- **Why the exam is hard.** Exam windows grew 1.3% a year on average against 2.2% in development, and the ridge model over-predicts by 1.5 points a year. Ridge skill by origin year runs from -5.6% (2014) to -11.9% (2018).
- **Intervals.** Nominal 80% intervals built from held-out-country errors (half-width 4.8 points) cover 83.2% of exam rows for ridge and 81.1% for boosted.
- **Who catches up in the exam.** Ridge ranks catch-up windows with AUC 0.62 (range 0.56 to 0.68), the beta line 0.56, boosted 0.58. At country level the rank correlation of predicted and actual exam growth is +0.33. Actual growth minus USA growth by starting income: poorest quarter -0.35 points a year, second +0.22, third -0.14, richest -0.29, so no group clearly caught up in 2014 to 2023 windows.
- **What the models use.** Shuffling features in the exam ranks population growth, income gap and human capital first for ridge, income gap, population growth and investment for boosted. The two importance methods agree with rank correlation +0.55 (ridge) and +0.40 (boosted).

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | rows, missing values, coverage, price data quality, overlap picture |
| `notebooks/01_audit_and_eda` | audit, sigma and beta convergence, groups and clubs, target, drivers, 9 guesses with verdicts |
| `notebooks/02_validation_audit_and_models` | split, baselines, four validation schemes, leakage dial, tuning, experiments, final model rule |
| `notebooks/03_sealed_exam_and_who_converges` | exam, promised against delivered, ranges, year and group errors, intervals, two importance methods, catch-up |
| `src/` | `pw.py` (panel, splits, models, scores), `nbutil.py` |
| `tests/` | 6 tests of the splits and scoring code |
| `reports/` | 65 figures, `captions.json`, `results.json`, `report.html`, `report.pdf`, `environment.json` |

## Run it
```
python get_data.py            # downloads the 5.8 MB Excel file once (the script uses the Mac certificate file /etc/ssl/cert.pem)
# execute notebooks 00 to 03 in order, then
python build_report.py
python -m pytest tests -q
```
Each notebook runs in under 30 seconds on one thread.

## Limits
- Growth numbers in the final years rest on more estimated price levels (25% of 2014 to 2023 rows have extrapolated prices). Venezuela dominates the squared-error scores: its exam windows starting 2014 and 2015 show about -64% and -66% a year on the output-side series used here (`rgdpo`). The fall is real in direction, and its size depends on the series. The national-accounts series in the same file (`rgdpna`) gives about -18% and -24% a year for those windows, and PWT marks Venezuela from 2015 on as an outlier with estimated exchange rates. I kept `rgdpo` and report the scores with and without Venezuela.
- The exam is one short era with a world shock. Its result says what happened to these forecasts in 2019 to 2023 and says little about other eras.
- The development average growth (2.2%) is far above the exam average (1.3%), so every model over-predicts. A model that could forecast the level shift would win, and none of these can.
- Country groups use 1990 income as the cut; that is one of several reasonable cuts.
- No region or political data was added, so groups are defined by income only.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
