# NYC taxi: working notes

## Findings from the full Kaggle run (415 s)
- Duration at booking: trees 3.40 min against 4.11 for the best simple rule (median by zone pair); paired gain -0.71 (range -0.73 to -0.69). The range model covers 77.0% against a target of 80%.
- Tip share: trees 4.03 points against 4.04 for a flat guess. The paired range excludes zero but the gain is 0.4%, so the tip model is no real improvement. The first summary table said "worked"; the verdict rule now needs a gain of at least 3%.
- Fare: formula $1.55, refit line $0.56, formula plus trees $0.44. A simple refit line gets about 89% of the tree gain.
- Waterfall: the ordered steps add up to the 78,740 removed rows; the biggest step shows 31,452 because earlier rules took overlapping rows (39,046 alone).
- Cash trap: 15.05% averaged over every payer against 17.97% for card payers; cash trips always show a tip of 0.
- Map of median card tip share is almost one colour (19.6% to 20.0% between the 5th and 95th percentile of zones), because most riders press the 20% button everywhere.
- The mean actual tip sits about 2 points under the model's predictions in every prediction decile; the median sits on the diagonal. The model aims at the typical tip.
- Kaggle seconds: data 4, notebook 0 16, notebook 1 36, notebook 2 103, notebook 3 95, report 8. Notebooks 2 and 3 are above 60 s.

## Fixed in code after the run (rerun needed for the pictures only)
- Figure 31: value labels on the three bar panels (cash bars are 0% and were invisible).
- Figure 80: wrapped cell text and wider table (columns were clipped); tip verdict now uses the size of the gain, duration-range verdict says "a little too narrow" when the whole range is under 80%, fare row mentions the refit line.
- Captions for waterfall order, fares above $120, tip map colour scale, tip reliability bias, coverage and permutation labels now compute these statements. The saved `captions.json` carries the same text by hand edit, and the executed notebooks still print the old text until the rerun.

## Seen in the 20,000-row smoke sample (noisy, code check only)
- About 28% of rows have a total_amount that differs from the sum of its parts by an exact surcharge amount (mostly 2.50). Kept as a flag, trips stay; total_amount is never a model input.
- Payment type 0 (flex fare) rows come with empty passenger count, rate code and congestion surcharge, and are dropped by one rule.
- Card tip share spikes on the 20, 25 and 30 percent buttons when the tip is divided by the bill before the tip (total minus tip). Divided by the fare alone, the spikes blur.
- JFK flat fare rows (rate code 2) show a metered fare of exactly 70.
- The meter rule 3.00 + 0.70 * max(minutes, 5 * miles) is a lower bound for the metered fare.

## Failures and guards
- matplotlib boxplot `labels` keyword was renamed in new versions: tick labels are set after plotting.
- Nested double quotes inside f-strings break on Python 3.11: use single quotes inside.
- Python urllib SSL fails on some Macs: get_data.py uses curl.
