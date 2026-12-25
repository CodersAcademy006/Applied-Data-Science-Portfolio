# Notes: hospital patient ratings

## What went wrong along the way
- The download is 1.1 GB unpacked and the Mac has little disk. `get_data.py` reads each CSV straight out of the zip in chunks, so nothing is unpacked (peak memory about 0.8 GB, 5 seconds).
- Some CMS comparisons looked 100% missing from 2017 on. The labels changed case between files ("National average" in 2016, "national average" later). Lower-casing the text before mapping fixed it.
- About 4% of rows (2016 to 2018 files) have a score but a masked survey count. The history weights turned into NaN and a first run printed "nan" in three captions. The count is now filled from the same hospital's other years (its own size, never its scores), and `n_was_missing` marks those rows.
- First version of the local-average feature (average score of other hospitals in the same state and 3-digit ZIP area) left out only the hospital itself. This leave-one-out trick is a known trap: the average moves opposite to the hospital's own score and a tree can read the answer from it. R squared dropped from 0.40 to 0.36. It is now built out of fold (`place_train`). A test then found a second small leak, the global average inside the shrinkage still contained the hospital; fixed.
- The first rank-lottery simulation used the raw three-year average as each hospital's frozen level. That average still holds luck, so the simulated world looked too stable and the real data looked less stable than luck-only (guess G8 read "wrong" for a bad reason). Levels are now pulled toward the national mean by their reliability. G8 still reads "wrong", this time because the observed stay rates are 1 to 6 points below the luck-only world, not above it.
- One caption ("memorising hospitals explains the random-split gain") was written before the test. The test showed 0.29 against 0.27, so the sentence and the notebook text are now computed or phrased as a test.
- The known-hospital exam first used a context model that had already seen those hospitals in training, which flatters the context-only column. Development hospitals now get a context prediction from models that never saw them (5 hospital folds).

## Findings
- 23,928 hospital-years, 4,944 hospitals; 85.8% of hospital-years have a `top` score. Children's hospitals have none.
- Survey windows: 2016 file Apr 2015 to Mar 2016, 2017 to 2019 files are calendar 2016 to 2018, the 2020 file is Jul 2018 to Jun 2019. So 2016 and 2017 share 90 days, 2019 and 2020 share 183 days.
- 57% of hospital-years sit outside the luck-only funnel. The spread of `top` is 9.7 points for hospitals under 150 surveys and 5.8 over 1,500.
- Variance of one hospital-year (3,131 hospitals with 2017, 2018 and 2019): tau squared 60.5, within 11.8, of which binomial luck 8.4 (lower bound). ICC 0.837.
- Critical access +5.7 points, state spread 15.3 points, response rate rank correlation +0.45, owner type about nothing (0.2 points between non-profit and government).
- Context-only R squared on never-seen hospitals: 0.404 on development (2019), 0.398 on the sealed exam (range 0.341 to 0.451). Size and response rate is the most useful group (drop 0.090 when removed; alone 0.258).
- Local average of nearby hospitals added nothing once state and type were in the model (R squared 0.401 against 0.404).
- Shrinkage pseudo-count k = 100 (chosen on development 2019). Exam: shrunk 3.40 against history average 3.48 (difference -0.078, range -0.111 to -0.041). It helps the thinnest histories (0.18 points) and does nothing for the top-decile ranking (62.7% against 66.8% for the raw average).
- The overlap trap: copying 2019 on the 2020 exam misses by 2.29, copying 2018 by 3.67.
- League tables: 43% of the raw top decile of sealed hospitals leave it after adjusting for type, owner, state and local average.
- Response rate is the strongest column by both importance methods and moves the average prediction by 12.3 points across its range. It could be effort (more follow-up of patients) or patient mix (who answers surveys). The file cannot separate the two. I did not test either.

## Checks run
- 4 notebooks run on the Mac, 0 failed cells, figure edge scan flags none, phrase scan clean, 10 tests pass, smoke run of all four notebooks on every 4th hospital of the real file.
- Figures opened by me: see the PR text.

## Checks not run
- No second machine and no Kaggle run.
- No check against the CMS source site for each year's numbers (only the Kaggle copy was used).
- No patient-mix data exists in the file, so the "patient mix" part of the question is only approached through proxies.
- Not every figure was opened.

## Run time
Mac, one thread: notebook 0 2 s, notebook 1 3 s, notebook 2 16 s, notebook 3 10 s, build_report a few seconds. All four are under the 60 s target.
