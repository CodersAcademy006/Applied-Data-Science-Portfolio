# Reading Mars from raw grids, with no prior knowledge in the code

**Data:** NASA PDS, ASU TES archive, NASA GSFC and USGS. Public data, fetched by `python get_data.py` (about 115 MB, checksums in `reports/data_manifest.json`).

| Layer | Instrument and product |
|---|---|
| Elevation and local relief | MGS MOLA laser altimeter, MEGDR `megt90n000eb`, 16 pixels per degree (PDS) |
| Gravity | GMM-3 spherical harmonic model from radio tracking, `gmm3_120_sha`, used to degree 90 (PDS) |
| Albedo | MGS TES Lambert albedo, `global_albedo_8ppd` (ASU) |
| Thermal inertia | MGS TES night thermal inertia, `ti_nmap2003`, 20 pixels per degree (ASU) |
| Magnetic field | MGS MAG/ER filtered radial field, 1 degree (Connerney et al. 2005, GSFC) |
| Craters | Robbins crater catalogue, 384,343 craters, position and diameter (USGS API) |

## What is different here
Most Mars notebooks draw the maps and type the names on them. Here the code gets grids and points only. It has to find the two-sided planet, the terrain provinces, relative ages, impact basins and volcanoes by stated rules. Where possible a rule also runs on **fake planets**: random worlds with the same amount of hill and valley at every size, in random places. All claims are written to `reports/claims.json` and hashed before notebook 03 reads `sealed/published.json` and scores each one hit, partial or miss.

## Results
**Score: 13 hits, 1 partial, 2 misses out of 16.**

| Question | What the data said | Verdict |
|---|---|---|
| Is the planet two-sided? | A low region of 41% of the surface centred at 80°, 141°E, 3.5 km below the rest | partial, centre 1,244 km from the published one |
| Two height levels? | Two peaks, merging into one when the degree 1 term is removed | hit |
| Kinds of surface material | 3 | hit |
| Strongest magnetised crust | 51°S, 173°E, and weaker inside large basins | hit, hit |
| Which half is older? | South | hit |
| Basins | Hellas, Argyre and Isidis found, Utopia not | 3 hits, 1 miss |
| Volcanoes | Olympus, Ascraeus, Pavonis, Arsia and Elysium found within 100 km, Alba not | 5 hits, 1 miss |

Other numbers:
* Three surface materials come out in 13 of 15 smoothing settings.
* 4 of 7 topography bowls, 5 of 8 gravity highs and 7 of 12 mountains match nothing in the reference list.
* Provinces built without craters explain 0.43 of the variation in large-crater density, against 0.21 for height bands and 0.26 for latitude bands.
* Age from the other layers, on 30 degree blocks held back until the end: boosted trees R^2 0.17 (90% range -0.09 to 0.41, so it may be no better than the average). Province averages score -0.28 there, after 0.44 in cross validation, so they do not carry to new regions. Training points within 600 km of a test point are left out, because their crater circles overlap.
* On 100 unused fake planets the strong basin tier fires 4% of the time and the tentative tier 48%, with the full detector including the sector test.
* A 2,000 km bowl 4 km deep is recovered 100% of the time, a 600 km bowl 1 km deep never.

## Questions, one by one
**Two sides.** Thought: one round low region will explain the heights. Done: searched every centre and size. Turned out: it explains 36%, and fake planets with the same spectrum do as well (p 0.67). Consequence: the split is real in the data but the circle fit is weak evidence, and resampling moves the size between 25% and 50%. Verdict: SPLIT.

**Old and new ground.** Thought: high ground has more than twice the craters of low ground. Done: compared the two halves at the median height. Turned out: the ratio is 1.67, so the guess failed; splitting by the fitted region gives 137 against 49 large craters per million km². Verdict: SPLIT.

**Basins.** Thought: a ring-minus-floor filter finds giant impacts. Done: scanned seven radii on heights and on gravity. Turned out: three of four listed basins found, plus other bowls and highs that match nothing in the list. Consequence: a detection alone is a candidate. Verdict: SPLIT.

**Volcanoes.** Thought: tall round mountains can be found from the drop around a summit. Turned out: five of six found; 7 of 12 detections match none, and some are rims or canyon walls. Verdict: SPLIT.

**Magnetism and age.** Thought: magnetised crust is old crust. Done: compared against random rotations of the magnetic map. Turned out: held. Verdict: CLOSED.

## What this study cannot state
* The person writing the rules knows roughly what Mars looks like. The blindness belongs to the code, and design choices may carry hints.
* The reference list is short and typed by hand from the sources named in `sealed/published.json`, several of them encyclopedia pages. The scoring rules were also mine.
* Absolute ages: only relative crowding of craters is measured.
* Thermal inertia: the row order of that file was picked by its match with albedo, so the albedo against inertia guess is a weaker test than the others.
* The magnetic layer is a filtered along-track difference, and gravity stops at degree 90 (about 118 km).

## Run it
```
pip install -r ../../requirements.txt jupytext
python get_data.py
# then run notebooks/00 to 03 in order, and python build_report.py
python -m pytest -q tests
```

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
