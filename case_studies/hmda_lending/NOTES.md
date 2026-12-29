# Notes

## Findings
* The raw Black gap (8.9 points) barely moves when loan kind, income, loan size and county are matched (8.7, 95% of applicants kept).
* It drops to 7.5 only when neighbourhood and lender join, and that keeps 20% of Black applicants.
* Asian applicants look level with White applicants raw (0.7) and 3.2 points higher once matched.
* The American Indian gap falls from 11.0 to 3.2, but part of that is who can be matched: the development rows show a raw gap among the matchable of only 2.4.
* Refinancing carries a much larger matched gap than purchase.

## What went wrong
* The full ladder is too fine for this file. The sealed rows gave 2.5 points where development gave 5.8, with a range that spans zero. I added the coverage and data size figures and report the county rung beside the last one.
* The first learning curve came out empty: the file is sorted by outcome and the test slice took the first rows, which had one class. The slice is now random.
* "Share of the gap that survives" is meaningless for Asian applicants, whose raw gap is close to zero, so that group is left off that chart.
* The first guess about denial reasons was too hopeful: nearly half of denials have no reason.

## Decisions
* Outcome is denied against approved (originated or approved and not taken).
* Hispanic of any race is one group; other people go by first listed race; White (not Hispanic) is the reference.
* The model never gets race, ethnicity or sex as input.
* 20% of rows were sealed with a fixed random draw.
