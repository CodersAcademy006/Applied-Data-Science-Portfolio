# Notes

## Decisions
* No new packages: spherical harmonics and map projections are written with numpy, scipy and matplotlib.
* Craters stay out of the province grouping so they can test it.
* Fake planets keep the power in every degree, including the strong degree 1 term, so they are a hard null for the two-sided claim.

## What went wrong
* The PDS and ASU servers are slow per connection; `get_data.py` asks for byte ranges in parallel and resumes dropped ones.
* The crater service gives longitude from -180 to 180. The first run of notebook 02 failed on it; the loader now wraps to 0 to 360.
* The thermal inertia header says longitude runs west. All four orientations are tested against albedo in notebook 01.
* A 96 point province with almost no large craters made one ratio infinite. Ratios now use provinces with at least 1% of the area.
* After the score was seen, only figures, captions and two checks in notebook 03 were changed. The claims hash is the same before and after.

## Misses
* Utopia: broad and shallow inside the northern lowlands. Neither the height filter nor the gravity filter passed it.
* Alba Mons: very wide and low, so the 300 km drop test does not see it.

## Fixes after review (the held-back blocks were opened a second time)
* Age model: training and test points shared craters, since each target counts a 300 km circle. Training points within 600 km of a test point are now dropped (10255 of them for the final exam). Exam R^2 went from 0.38 to 0.17, its 90% range from 0.20 to 0.52 down to -0.09 to 0.41, and province averages from -0.09 to -0.28. Tree settings were picked again with the same rule. The first, higher numbers were inflated.
* Detector checks: notebook 03 had built its own thresholds and skipped the 10 of 12 sector test. It now loads the ones saved by notebook 02 and runs the same function. Tentative false alarms went from 39% to 48%, strong stayed at 4%, and recovery of the 2,000 km bowl went from 92% to 100%.
* The saved thresholds come from fake planets that keep degree 1, while it is removed from the planet being scanned. I left discovery as it was, because changing it after the score was seen would move the frozen claims. The claims hash and the scorecard are unchanged.
* Downloads: a server that ignores byte ranges is now noticed (the whole file is fetched in one go), and every grid has to match a pinned sha256. The pins come from my first download over plain HTTP, so they catch later changes only.
