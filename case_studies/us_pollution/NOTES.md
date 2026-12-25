# Notes: US air pollution

## Findings
* The file repeats monitor-days: 1,746,661 rows but 412,856 different monitor-days (76% repeats; 4 copies is typical, up to 324). For NO2 and O3 the copies agree (0.2% and 0.8% disagree), for SO2 and CO they differ at 89% and 92% of monitor-days (a second instrument). We average them. Random row splits would leak.
* All four gases share the same 204 monitors in this file, so the network is the same for every gas. Monitors working in a year ranged from 63 to 102. 97 monitors start after 2005 and 98 stop before 2014.
* 36 of 142 monitors with 4 or more years run only part of the year (about April to October). A plain monthly average mixes different monitors in summer and winter.
* Country level: SO2 -78% plain, -71% like-for-like; NO2 -44% / -41%; CO -54% / -55%; O3 +19% / +21%. The like-for-like index is closer to flat early on because the reporting set got cleaner for SO2 (-23% in average usual dirtiness between first and last year).
* In 19 cities with 2 or more monitors the median gap between plain and like-for-like change is 2.4 points, but the largest is 57 (Fresno CO).
* Season carries 84% of O3 variance and 20% of SO2. Peak months: NO2 and CO in December, SO2 in January, O3 in May.
* The seasonal swing grew for SO2 (+56%) and NO2 (+37%) and shrank for O3 (-28%) between the first and last three years.
* Dirtier cities fell more for O3 (rank correlation -0.66), SO2 (-0.50) and CO (-0.37) but not NO2 (+0.06).
* Level shifts: penalty multiplier 6 (false-break rate on null series: 0.0 to 0.3%). 36 shifts in 120 series. SO2 shifts cluster near 2011-04 (17% of series). Policy ranks: NOx SIP Call 91, Cross-State 98, others 28 to 59, recession start (CO) 91.
* Forecasts: boosting beat every rule on development (25.0 against 26.2 for the best rule) and on the exam (26.6 against 28.6 for the best rule). Ranking of the nine forecasters on the exam correlates +0.88 with the development ranking.
* Monitors with a level shift in the last 3 years of development (n=9) have an exam error of 74%, against 24% for the rest.

## What went wrong or surprised me
* My first scoring used errors on the log scale. SO2 and CO monitors sitting near zero made those errors 50 to 70% for every method. I switched to error in real units as a percent of the monitor's recent level.
* The biggest "jumps" in the break search (for example Arden-Arcade SO2, +971%) sit on monitors whose readings hit the log floor, so the percent is large because the starting level is tiny. They are real level changes in the data, but the percent is not a good size measure near zero. The caption says so only through the numbers; treat sizes of SO2 and CO breaks with care.
* The like-for-like slope for forecasting needs to be refitted at every forecast date. A first version computed one index on all development months and then cut it at the origin, which leaks the future through the monitor levels. `slopes_at` now refits using rows up to the origin, and `tests/test_smoke.py` checks that changing the future changes nothing.
* Tuning landed on the corner of the grid. I did not widen it after the exam, because the exam settings were locked first.
* Six of six hypotheses in notebook 1 failed. They were written before looking, with sharp thresholds. A few were near misses (CO season share 37% against 50%, O3 change +21% against 20%).
* Notebook 3 took 52 seconds when other jobs shared the machine, so the boosting model uses 100 trees.

## What I did not do
* No weather, traffic or industrial data, so no cause is claimed for any shift.
* No spatial model (no coordinates in the file).
* No comparison of the boosting model against tuned versions of the other forecasters at the same effort.
* Cross-checking the policy dates against the original EPA rule notices was not done.
