# Notes

## Findings
* Clock only against everything, warning hours: A 2.26 and 2.39, B 2.17 and 2.41.
* Shuffling the clock costs 1.50 hours. Shuffling any other family did not cost hours.
* The budget holds on average, yet it is uneven: 0.01 to 2.43 false alarms per bed per day across 12 hour blocks of a stay.
* AUC ranges from 0.696 to 0.819 while warning hours range from 0.98 to 2.47. Best by AUC: everything; best by hours: clock only.
* Warning hours with 1, 4, 8, 12 and 24 quiet hours. Everything: 0.67, 1.83, 2.44, 2.40, 1.58; clock only: 0.50, 1.41, 2.47, 2.32, 1.23. The alarm policy changes the answer as much as the choice of input.
* Thresholds set in B and used in A give: clock only 0.11, values, gaps filled 0.11, values, gaps left in 0.18, ordering only 0.11, ordering, counts only 0.59, no clock inputs 0.22, everything 0.18 false alarms per bed per day, against 0.1 bought.
* On hospital B, never seen the mean predicted risk is 1.67% and the observed share 1.41%; in the highest tenth, 10.5% predicted against 6.9% seen.

## What went wrong or surprised me
* Guess 2 was wrong: before onset, sepsis patients did not get many more lab results per hour than others at the same ICU hour.
* Guess 7 was wrong for the full model going from A to B, though it was far off for some other inputs.
* Guess 8 was wrong: ordering only kept more of its hours in B than filled values did.
* I first planned "values against ordering" as the whole story. The clock-only baseline turned out to beat or match everything, so it became the main finding.
* The hours-since columns act as a hidden clock. I added "ordering, counts only" and "no clock inputs" after seeing this. Both were added after a first look at the exam numbers, so read them as follow-up checks.
* Leaving out the sepsis patients labelled from their first hour removes some of the sickest arrivals.
* EtCO2 is never recorded in hospital A, so it cannot be filled from hospital A values.

## Sealed sets
* Opened once on 1 patient in 10 (16:32), in four full runs (16:39, 16:46, 16:56, 17:04) and in one run of notebook 03 alone (17:12), all 29 December 2026. The table in the README says what changed in between.
* No model setting, alarm assumption or carried threshold changed. Exam numbers shared by the first, second and final results files are identical.
* The "threshold re-set" hours use exam labels to place the threshold. The carried-threshold table in the README is the version without that.

## Decisions
* Onset = first label hour + 6. Hours from onset on are not scored.
* Useful window 12 h, quiet time 8 h, budget 0.1 false alarms per bed per day.
* Bed-days count every scored hour outside the useful window.
* Negative hours are thinned to 30% for training and the risk is corrected back.
