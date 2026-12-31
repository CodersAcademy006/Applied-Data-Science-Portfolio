# What can orbit say about a scoop of Moon soil?

Soil types and provinces of the Moon worked out from orbit data alone, then tested against the soil that Apollo and Luna brought home.

## What is different here
The usual approach stacks element maps on one grid, runs k-means and names the groups. It treats a pixel as if it were one patch of soil. A gamma ray pixel is an average over a circle at least 150 km wide, and lunar soil is itself a mixture. This study asks how much that matters: it measures the blur using a sharper iron map, counts how much "middle" ground the blur invents, describes each pixel as a mix of extreme soils, and then checks the result against returned samples one site at a time.

## Data
| Source | What | Where |
| --- | --- | --- |
| Lunar Prospector gamma ray spectrometer (Prettyman et al. 2006) | FeO, TiO2, Th with errors, 11,306 pixels | NASA PDS Geosciences |
| Kaguya multiband imager mineral maps | FeO from reflected light, 50S to 50N | USGS Astrogeology |
| LOLA topography | heights | NASA PDS Geosciences |
| Lunar Sourcebook, chapter 7, Table 7.15 | average soil chemistry at nine landing sites | LPI |

No account is needed. ISRO Chandrayaan data on PRADAN answered 403 without a login, so it was left out. Clementine and Diviner were left out to keep the study small.

## Results
Numbers come from `reports/results.json`.

- Iron averages 9.8 wt% on the near side and 5.0 on the far side; thorium 2.63 and 0.85 ppm.
- The sharp iron map matches the gamma ray map best after a blur of 340 km (mismatch 2.11 wt%). At the nominal 150 km the mismatch is 2.21, and with no blur it is 2.80.
- After a 150 km blur, 40% of the ground reading 9 to 13 wt% FeO reads outside that range on the sharp map.
- TiO2 is below twice its own error on 76% of the surface, so titanium is only informative over the dark plains.
- Against the nine soils, mean iron error: sharp map 2.32, province average 2.94, gamma ray pixel 3.68, whole Moon average 6.07 wt%.
- Gamma ray pixels, hit / partial / miss over nine sites: FeO 3 / 2 / 4, TiO2 7 / 1 / 1, Th 6 / 1 / 2.
- Counting hits only, the plain Moon average gets 7 of 9 for thorium and the gamma ray pixel 6; most sites happen to have low thorium.
- Iron from the sharp map is 6 hit, 1 partial, 2 miss.
- Published terranes: highlands hit, South Pole-Aitken hit, Procellarum KREEP partial.

## Questions

### Does iron split the Moon into two clean kinds of ground?
- Thought: the area weighted FeO histogram would have two humps (dark plains and bright highlands).
- Done: weighted histogram, lightly smoothed, peaks counted.
- Turned out: one hump at 4.7 wt% with a long tail.
- Consequence: the dark plains are too small a share of the area to make their own hump.
- Verdict: CLOSED, hypothesis failed.

### How wide is the blur?
- Thought: blurring the sharp map would make it agree better with the gamma ray map.
- Done: Gaussian blur from 0 to 650 km, straight line fit at each width.
- Turned out: agreement improves and is best at 340 km.
- Consequence: treat one gamma ray value as a regional average, hundreds of kilometres across.
- Verdict: SPLIT. The blur is real; its exact width also absorbs noise and calibration differences between the two methods.

### Does the blur invent middle ground?
- Thought: it would raise the share of middle iron values.
- Done: compared the share at 9 to 13 wt% before and after a 150 km blur.
- Turned out: 14.9% becomes 16.6%, and 40% of the blurred middle ground is new.
- Consequence: the net change is small but which places count as middle changes a lot.
- Verdict: CLOSED, held.

### Can four extreme soils describe the surface?
- Thought: mixtures would give cleaner provinces than hard groups.
- Done: found the four pixels spanning the largest tetrahedron in (FeO, TiO2, Th), unmixed every pixel, labelled those at 60% or more.
- Turned out: the average mix is 70% iron poor, 16% iron rich low titanium, 9% iron and titanium rich, 5% thorium rich. As a map it is poor: 79% iron poor, 18% mixed and under 2% each for the other three.
- Consequence: the extreme pixels are far from ordinary ground, so a province map needed k-means after all (71%, 16%, 7%, 6%). The fraction maps remain useful.
- Verdict: SPLIT.

### Can orbit predict what is in the returned soil?
- Thought: a local pixel would beat the Moon average.
- Done: nine sites, three elements, hit bands of 2 wt% FeO, 1 wt% TiO2, 1 ppm Th.
- Turned out: it does for iron and titanium, barely for thorium (1.33 against 1.47 ppm). The blind province average is worse than the Moon average for thorium (2.31). Apollo 11 titanium is missed badly (about 3.5 predicted, 7.8 in the soil).
- Consequence: a sharper instrument helps iron, though not everywhere: at Apollo 16 the sharp map reads about 11 wt% and the soil holds 5.1.
- Verdict: SPLIT.

### Were the published terranes found?
- Thought: a thorium province, iron poor highlands and a southern far side mafic patch.
- Done: position and size rules in notebook 03.
- Turned out: two hits and one partial. The blind thorium province is in the right place but is only 1% of the surface with 9.6 ppm, so it captures the hot core of the terrane.
- Verdict: SPLIT.

## What this study cannot state
- What any single scoop will contain. Soil groups at Apollo 17, a few kilometres apart, differ by 7.9 wt% FeO.
- That the test is fully independent. Gamma ray abundances were calibrated with highland and meteorite associations, optical maps are normally tuned against returned samples, and I (the author) already knew the broad story of the Moon when choosing methods. The code of notebooks 00 to 02 reads no sample or published value.
- That the terrane scores are as strict as the sample scores. Their position rules were written in notebook 03.
- Anything about the far side from samples: all nine sites are on the near side.
- Anything about soil minerals, grain size or depth.
- "91% of the surface resembles some returned soil" uses a loose band (4 wt% FeO, 2 wt% TiO2, 2 ppm Th).

## Run it
```
python get_data.py
python tests/test_moonlib.py
jupytext --to ipynb notebooks/*.py && jupyter nbconvert --execute --to notebook --inplace notebooks/*.ipynb
python build_report.py
```

## Sources
- Prettyman et al. (2006), https://doi.org/10.1029/2005JE002656
- Jolliff et al. (2000), https://doi.org/10.1029/1999JE001103
- Lunar Sourcebook, chapter 7, https://www.lpi.usra.edu/publications/books/lunar_sourcebook/pdf/Chapter07.pdf
- Landing sites: https://nssdc.gsfc.nasa.gov/planetary/lunar/lunar_sites.html and https://nssdc.gsfc.nasa.gov/planetary/lunar/lunar_artifact_impacts.html

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
