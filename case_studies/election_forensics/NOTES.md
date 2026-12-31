# Notes

## Findings
* Running eight textbook rules and reporting any hit flags 98% of honest regions in W3.
* The Monte Carlo integer rule is the one that keeps near its promised rate (worst 5.7%). The last digit and multiples-of-five rules are quiet on honest data too, but catch little besides round targets.
* Integer checks catch round targets almost always and are nearly blind to stuffing and switching once the flat-rule artefact is set aside.
* The sealed exam gives detection 45% at 3.5% false alarms (AUC 0.785).
* All 6 written guesses held. They were loose thresholds, so this is weak praise.

## What went wrong or surprised me
* The source file has lost its Cyrillic text, so region names are useless. I rebuilt regions from where commission numbers restart, then checked each one against published vote totals.
* The first rebuild split voting abroad into two blocks (88 regions where the official count has 87). Found by the totals check and fixed, then everything was rerun, the sealed exam included.
* The leave one world out, learning curve and drop one input figures had been computed with boosted trees although the random forest was the chosen model. They now use the chosen model.
* The planted stuffing pushes many stations to exactly 100% turnout, which the flat integer rule reads as a round result.
* Leaving the most realistic world out of training makes the model flag 93% of its honest regions. The model mostly learns what the training worlds look like.
* The Monte Carlo integer score sits a bit below zero on several honest worlds, so that rule leans cautious there.
* Worlds W2 and W3 read their typical levels from the real table, which may already hold whatever one is looking for.

* A five seed repeat shows the unseen world false alarm rate (6% to 17%) and the count of flagged real regions (25 to 36) depend a good deal on the seed, so the text gives them as ranges.

* The spread of the Monte Carlo integer score divided by the number of draws where it needed one less, which made honest scores too wide with 5 draws. Fixed, and the honest false alarms of that rule moved down.
* A region could keep its tampered label when the planted change altered no station. Such regions are now labelled honest, and the share of stations used in the power figures counts stations that really changed.

## Choices
* Alarm level fixed on practice folds at 5% false alarms and left alone for the exam.
* Exam regions picked by a hash of the region block number, about 30%.
* Results shown without region or station names.
