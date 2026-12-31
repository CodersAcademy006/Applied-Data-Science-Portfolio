# Notes

## Findings worth remembering
* The top four cities of 2019 stay the same set under every rule. The movement is in the middle of the table and in thin cities.
* The coverage rule (0%, 50%, 75%) hardly ever changes a lockdown estimate. The comparison period does (typical 16.0 points).
* "Before and after 25 March" makes the median city look 12 points better than "same days of 2019", because spring air is cleaner anyway.
* The boosted model is a small correction on "city average today plus station habit". Its two strongest clues are that same value and the city average.
* The city file is a different object from the station average on 27% of city-days, Delhi on 74% of days.

## What went wrong or surprised me
* I expected a model to beat the rule clearly. It did not (1.8% on development, within noise on the exam), and it lost to the rule in one of the three development years.
* H6: the single-day shortcut flattered the model less than I guessed (16%), and straight-line filling much more (40%).
* Some lockdown combinations give absurd values (a rise of over 100% for Mumbai, and worse for NO2 in Patna) because a single station or a handful of readings carries the city. They are kept, since a quick analysis would compute exactly those.
* Readings do not go missing mainly on dirty days. Averaged over cities the tilt is small and its range includes zero, with large differences between cities in both directions.
* The tuning grid moved the error by under 0.4 ug/m3.

## Choices
* Station-level PM2.5, daily file only. The 220 MB hourly file is skipped.
* Holes are filled only between a station's first and last row. A station that did not exist yet is never invented.
* Fill error in the ranking draws is shared across a whole gap, so long outages do not average themselves away.
