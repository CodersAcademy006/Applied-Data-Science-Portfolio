# Notes

## Findings
* The raw Black gap (8.9 points) barely moves when loan kind, income, loan size and county are matched (8.7, 95% of applicants kept).
* It drops to 7.5 only when neighbourhood and lender join, and that keeps 20% of Black applicants.
* Asian applicants look level with White applicants raw (0.7) and 3.2 points higher once matched.
* The American Indian gap falls from 11.0 to 3.2, but part of that is who can be matched: the development rows show a raw gap among the matchable of only 2.4.
* Refinancing carries a much larger matched gap than purchase.
* The E-value at the low end of the lender range is 1.70 for Black, 1.46 for Hispanic and 1.53 for Asian applicants, and 1.00 for the two small groups.

## What went wrong
* The full ladder is too fine for this file. The sealed rows gave 2.5 points where development gave 5.8, with a range that spans zero. I added the coverage and stability figures and report the county rung beside the last one.
* A second pass put numbers on this with 200 random slices per size. The gap stays above zero, but two guesses that held on all rows (lender over income, E-value of 2 or more) flip between slices and are now marked unstable.
* The tuning heatmap had white numbers on white cells, the sensitivity plots had labels on top of each other, and several captions from the 80% development rows did not say so. All fixed.
* An earlier draft said the neighbourhood rung lowers the gap. On the development rows it raises it (9.0 to 9.4); only the lender rung lowers it.
* The first learning curve came out empty: the file is sorted by outcome and the test slice took the first rows, which had one class. The slice is now random.
* "Share of the gap that survives" is meaningless for Asian applicants, whose raw gap is close to zero, so that group is left off that chart.
* The first guess about denial reasons was too hopeful: nearly half of denials have no reason.

* The first stability test for lender against income removed a different income block from the one the main test removes. It now uses the same blocks, and the support for that guess dropped.
* The first low-end E-value kept the White denial rate fixed. It now uses the 2.5th percentile of the risk ratio over resampled lenders.
* The three-method comparison mixed matched applicants with everyone. All three now use the matched applicants, and they agree much better for Black applicants.
* The yardstick dots on the sensitivity plots compare a trait with nothing matched. The plots and text now say so.

## Decisions
* Outcome is denied against approved (originated or approved and not taken).
* Hispanic of any race is one group; other people go by first listed race; White (not Hispanic) is the reference.
* The model never gets race, ethnicity or sex as input.
* 20% of rows were sealed with a fixed random draw.
