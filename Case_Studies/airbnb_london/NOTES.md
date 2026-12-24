# Notes: findings and failures with guards

Written from the first real-data sample (the first rows of each file, about 10,000 listings). Result numbers are TODO-after-run.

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
