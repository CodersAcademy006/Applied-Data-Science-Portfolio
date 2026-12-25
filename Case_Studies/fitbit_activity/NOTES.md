# Notes: Fitbit steps

## What went wrong along the way
- The extra daily table (the tracker's own summary) covers only 1,373 of the 1,935 person-days, and the minute table disagrees with it on part of the days that both cover. The study uses the minute table for every day.
- First colour map for the wear calendar was off by one: worn days showed up red and not-worn days yellow. The caption talked about red blocks of not-worn days, so the caption and picture disagreed until the codes were set explicitly.
- sklearn's partial dependence with the fast tree method returns values centred at zero for absolute-error models, so the first plot said every input moves the forecast by 1 step. The brute-force method gives real levels.
- Partial dependence for the same-weekday-last-week column came out empty because the grid was built from rows with missing values; the plot now drops those rows per column.
- The last cell of notebook 02 sat under a markdown heading, so jupytext made it a text cell and `config.json` was never written. The exam notebook failed on the missing file. Code cells now come before the closing note.
- The first zero-days experiment scored the raw pipeline on days the clean pipeline never scores. Both pipelines are now scored on the same worn forecast days.
- `reports/` was cleared before the final run so no stale keys stayed in `results.json`.

## Findings
- 16.0% of whole days are not worn; they come in runs (median 2 days, longest 25).
- Between-people differences carry 49.7% of daily step variance; a person's own days carry the rest.
- Within-person correlation of today with yesterday is 0.17, with the same weekday last week 0.075.
- The weekday pattern is weak: a Tuesday peak and a Sunday low of 1.04 and 0.94 times the person's average, with ranges that overlap 1.
- A personal baseline matters a lot to a model that knows nothing about the person (20% lower error at 14 days on the exam) and almost nothing to a model that sees the last week (0.12%).
- Hypotheses that failed: more than half of the variance is between people, weekends are lower for most people, lag-1 correlation above 0.2, sleep is unrelated to steps, calories follow steps weakly, a random split flatters the score by 10%, shrinkage always beats the plain average up to 7 days, and the gain is larger for people far from the crowd (lag-aware model). The exact numbers are in `reports/results.json`.
- Exam and development agree on the shape: the lag-aware error is within 1% between the two windows. The stranger's gain from history is 20% on the exam and about 28% on window V.
