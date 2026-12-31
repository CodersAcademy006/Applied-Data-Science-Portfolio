# Notes

## Findings in order
1. Strength alone is a poor judge here: 60% of development flipped stars pass the 7.1 line.
2. Noise is correlated: 6 hour noise is 1.4 times what independent points would give (H2).
3. Cleaning helps less than guessed (H3), and most stars do not ripple more than ten Earth dips (H4).
4. Of the five written guesses only H1 held.
5. On 200 stars with no listed planet or candidate the frozen rule claimed 7 signals, and 2 of them also pass every named check. The same stars turned upside down, where nothing real can be found, gave 4 claims and 2 that pass every check. So this study has no evidence of a new planet. The signals left are candidate signals nobody has confirmed, and they look like noise.

## What went wrong
- One fast varying star scored in the tens of thousands: the median based noise came out as zero. Noise is now the width holding 80% of points.
- The light centre and second dip tests read high even on planted planets, because neighbouring points are correlated. They now compare against pretend transit times and upward bumps.
- The random forest claimed stars' own waves as finds on blank stars. The named checks are now printed next to every claim. This was added after seeing the hunt output; the exam numbers did not change.
- The false find budget of 2 per 100 was missed on the exam (4), and the named tests rule missed it on development too.
- A running median window of 1 day did better than the 2 day window used, on 40 planted planets (82% against 75%). The choice was left as made.
- Kepler's own vetting uses pixel images to spot a neighbouring star. This study only uses the centroid columns.
- The report was cut to 27 figures to keep the job small; the notebooks draw the rest without saving them (`src/picked.py`).
