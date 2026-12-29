# Notes

## Findings
* Running eight textbook rules and reporting any hit flags 96% of honest regions in W3.
* The Monte Carlo integer rule is the one that keeps near its promised rate (worst 7.4%). The last digit and multiples-of-five rules are quiet on honest data too, but catch little besides round targets.
* Integer checks catch round targets almost always and are nearly blind to stuffing and switching once the flat-rule artefact is set aside.
* The sealed exam gives detection 47% at 4.0% false alarms (AUC 0.787).
* All 6 written guesses held. They were loose thresholds, so this is weak praise.

## What went wrong or surprised me
* The source file has lost its Cyrillic text, so region names are useless. I rebuilt regions from where commission numbers restart.
* The planted stuffing pushes many stations to exactly 100% turnout, which the flat integer rule reads as a round result.
* Leaving the most realistic world out of training makes the model flag 90% of its honest regions. The model mostly learns what the training worlds look like.
* The Monte Carlo integer score sits a bit below zero on several honest worlds, so that rule leans cautious there.
* Worlds W2 and W3 read their typical levels from the real table, which may already hold whatever one is looking for.

## Choices
* Alarm level fixed on practice folds at 5% false alarms and left alone for the exam.
* Exam regions picked by a hash of the region block number, about 30%.
* Results shown without region or station names.
