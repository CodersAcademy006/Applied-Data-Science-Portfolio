# EU public procurement: do contract values pile up under the legal thresholds?

Above certain values, EU public buyers must publish a contract across the whole EU. If buyers trim contracts to stay under, values should pile up just below those lines. This study checks the 2015 award notices and measures how often its own test is wrong.

## What is different here
Most notebooks on this data describe or classify contracts. Here the test itself is tested: on invented data with no rule, on made-up lines in the real data, and with piles I plant myself.

## Results
- A quick below-against-above test fires at 26% of made-up lines.
- None of the four lines beats its bar on the sealed half. The largest is other public bodies, score 2.4 against 2.8.
- France in that group shows 1.83 times the expected count below the line on the sealed half and 1.45 on the working half; without tidy values these fall to 1.44 and 1.11.
- Data: 565,163 award rows, 172,594 notices, 97,944 usable.

## Question by question
| Question | What I expected | What I did | What happened | So | Verdict |
|---|---|---|---|---|---|
| Do tidy numbers make the false spikes? | Yes | Invented data with and without rounding | The quick test fires without any rounding too | The slope of the counts is the cause | CLOSED, guess wrong |
| Does the quick test fire at made-up lines? | Yes | 400 made-up lines | It fires 26% of the time | Use a fitted curve and made-up lines | CLOSED |
| Is there a pile under a real line? | At least one | Sealed half, four lines | None beats its bar | No pooled evidence | CLOSED for this test, small piles stay possible |
| Is France different? | Not asked at first | Both halves, with and without tidy values | Higher than expected, much lower without tidy values | Needs more years | SPLIT |

## What this study cannot state
- One year of notices (2015).
- Publishing below a threshold is voluntary, so notices just under a line are only those buyers chose to send.
- Buyer type codes are mapped to thresholds by my own reading of the codes.
- Values of non-euro countries were converted, which hides their rounding habits.
- Only about half of the notices have a usable value.
- Splitting a purchase into several notices would not show up here.
- Nothing here says anything about any named buyer.

## Thresholds used (2014-2015)
Central government supplies and services EUR 134,000; other public bodies EUR 207,000; utilities EUR 414,000; works EUR 5,186,000. Buyer codes 1, N, 5 and 5A are read as central, 4 as utilities.

## Run it
`python get_data.py` (downloads about 340 MB), then run `notebooks/00` to `03`, then `python build_report.py`.

## Where this was last run
Local Mac; versions are in `reports/environment.json`.
