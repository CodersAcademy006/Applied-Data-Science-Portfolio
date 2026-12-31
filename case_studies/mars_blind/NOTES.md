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
