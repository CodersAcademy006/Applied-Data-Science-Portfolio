# NYC taxi: working notes

Findings go here after the full run (TODO-after-run). Seen in the 20,000-row smoke sample (noisy, code check only):
- About 28% of rows have a total_amount that differs from the sum of its parts by an exact surcharge amount (mostly 2.50). Kept as a flag, trips stay; total_amount is never a model input.
- Payment type 0 (flex fare) rows come with empty passenger count, rate code and congestion surcharge, and are dropped by one rule.
- Card tip share spikes on the 20, 25 and 30 percent buttons when the tip is divided by the bill before the tip (total minus tip). Divided by the fare alone, the spikes blur.
- JFK flat fare rows (rate code 2) show a metered fare of exactly 70.
- The meter rule 3.00 + 0.70 * max(minutes, 5 * miles) is a lower bound for the metered fare.

## Failures and guards
- matplotlib boxplot `labels` keyword was renamed in new versions: tick labels are set after plotting.
- Nested double quotes inside f-strings break on Python 3.11: use single quotes inside.
- Python urllib SSL fails on some Macs: get_data.py uses curl.
