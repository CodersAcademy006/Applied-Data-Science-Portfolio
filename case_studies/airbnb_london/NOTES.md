# Notes: findings and failures with guards

Findings from the first real-data sample, confirmed on the full local run (all numbers in `reports/results.json`).

## Data findings (from the real sample)
* Price is empty for about two thirds of listings in the sample. It lines up with having zero bookable nights in the next 365 days: no price is shown for dormant listings. Guard: the price model uses priced listings only and says so in every caption.
* `estimated_revenue_l365d` equals price times `estimated_occupancy_l365d` to within 0.1%. Guard: both columns are banned from the price features (`features.LEAKY`), and notebook 2 shows the score jump when they are let in.
* `estimated_occupancy_l365d` follows last-year review counts. Guard: the occupancy model predicts the calendar's unavailable share instead.
* Several columns are completely empty in this scrape (host_since, host_response_rate, license, instant_bookable, neighbourhood_group_cleansed, bathrooms, host_response_time). Guard: `get_data.py` keeps only columns that exist and prints the missing ones; features use the replacement columns (`hosts_time_as_host_years`, `bathrooms_text`).
* The calendar has no price column. Guard: no price seasonality is claimed.
* The currency sign is `$` but the quote data says GBP. Guard: prices are called pounds.
* A rating of exactly 0 is a placeholder. Guard: set to empty.
* The file schema changes between scrapes. Guard: `usecols` as a function, missing columns reported, loose asserts only.

## Code failures met while writing (with guards)
* Truncated gzip prefix left an open quote and pandas crashed with "unexpected end of data". Guard: `prefix_text` closes an open quote.
* matplotlib 3.11 removed `boxplot(labels=...)`. Guard: set tick labels by hand.
* pandas nullable Float64 columns broke `imshow` and sklearn. Guard: `type_listings` casts them to float64.
* `ladder()` sets are cumulative, so adding two of them duplicated columns. Guard: `XY` removes duplicate names.
* A comment placed before a `;` swallowed the rest of a line twice. Guard: comments go on their own line.
* Group ordering: `qcut(...).astype(str)` sorts interval labels as text, so the cheapest fifth was not first. Guard: integer fifths with labels.

## What the full run showed
* Price is empty for 34.9% of listings; 98.9% of listings with no bookable night have no price, against 6.4% of the rest.
* 9 of 61 columns are completely empty in this scrape.
* Random folds flatter R-squared by only 0.04 (0.77 against 0.73 for boroughs). Hosts leak little in this setting; the revenue column is the big leak (0.72 to 0.98).
* Exam R-squared 0.72 (0.70 to 0.74), typical miss 20.2%. The tidy calibration curve hides a spread by borough: bias from -11% to +18%.
* Review words add nothing measurable to price (0.780 to 0.784).
* Occupancy: the near-term calendar carries the signal (R-squared 0.31 on dev, 0.15 on the exam against -0.21 for persistence). Estimated occupancy from Inside Airbnb follows review counts (rank correlation 0.996), so it is not used as a target.
* Hypotheses H6 and H10 were rejected, the other 10 held.

## Local run
* No failures in the full run. Timings: notebook 0 about 2 s, 1 about 9 s, 2 about 24 s, 3 about 27 s after the data step, which streams 417 MB of compressed files into small tables.
* Figure 71 shortens a few long borough names so the labels fit.
