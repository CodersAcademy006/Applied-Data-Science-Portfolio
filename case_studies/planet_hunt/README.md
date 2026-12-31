# Planet hunt: a blind search of Kepler light curves

**Data:** NASA Kepler long cadence light curves ([MAST](https://archive.stsci.edu/missions-and-data/kepler), public bucket), star properties and planet lists from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), eclipsing binaries from Kirk et al. 2016 via VizieR. 300 stars, 17,215,184 brightness measurements, 2.25 GB.

A planet crossing its star dims it a little, once per orbit. This study looks for those dips from brightness alone, opens the planet lists only afterwards, and asks how far a find can be believed.

## The answer first
On 200 stars with no listed planet or candidate the frozen rule claimed 7 signals, and 2 of them also pass every named check. The same stars turned upside down, where nothing real can be found, gave 4 claims and 2 that pass every check. So this study has no evidence of a new planet. The signals left are candidate signals nobody has confirmed, and they look like noise.

## What is different here
The usual public notebooks on this data classify signals somebody else already found. Here the search starts from the raw light curve, and every claim gets a price: the same search and the same rule also run on flipped light curves, where every find is invented. Planted planets show what the search can see, so an empty result on a star becomes a statement about which planets are ruled out there. The usual approach reports accuracy on a labelled table and says neither of those two things.

## Results
- **Exam stars, opened once:** 92% of 51 listed planets recovered (95% range 83% to 100%), and 76% of planted planets.
- **Price:** 4 invented finds per 100 flipped stars (range 1 to 8). The budget was 2, so it was missed. The Kepler mission's simple 7.1 strength line, used alone on this data, invents 118.
- **Weak spot:** the rule still claims 53% of listed false positives.
- **Periods** found blind differ from the catalogue by 0.0014% in the middle case.
- **Empty results:** on a 10 day orbit the middle star rules out planets above 1.34 Earth radii at 90% confidence. An Earth sized planet there would be found 58% of the time, a 2 Earth radii one 89%.
- **Completeness curve** fitted on development stars is off by 4% on average on exam stars.
- **The model beat the named tests** at the same price on development stars: 85% of listed planets against 38%. On blank stars it then claimed some stars' own waves, which the named tests reject.

## The hunt
Full table in `reports/candidates.csv`.
- KIC 2165356 (57.7 d) passes every named check, but 57% of its dip depth sits in two of its dips, so a glitch is the likely cause.
- KIC 10789401 (1.62 d) passes every named check at 18 ppm and signal to noise 7.1, right at the floor.
- The other 5 fail at least one named check, and one of them (KIC 9408440) is a listed eclipsing binary.
- The Kepler mission's own pipeline reports nothing at these periods, which also counts against them.

## Questions
| question | what was thought | what was done | what turned out true | consequence | verdict |
|---|---|---|---|---|---|
| Can a blind box search find the listed planets? | most of them | scored against the list on exam stars | 92% recovered | the search itself works | CLOSED |
| Is the mission's 7.1 line enough here? | close to enough | ran it on flipped curves | 118 invented per 100 stars | strength alone cannot be trusted on this simple pipeline | CLOSED |
| Can the price be held at 2 per 100? | yes, with vetting | rule frozen on development, checked on exam | 4 per 100 | budget missed, range includes 2 | SPLIT |
| Is a model better than named tests? | unsure | same budget for both | model keeps far more planets, tests give safer reasons | read both together | SPLIT |
| Is there an unlisted planet in these stars? | unlikely | hunt with flipped control | 2 left, flipped leaves 2 | no evidence | CLOSED |

## Written guesses
- H1: held: rank correlation 0.61
- H2: failed: 6 hour noise is 1.4 times the ideal
- H3: failed: 41% of stars
- H4: failed: 26% of stars
- H5: failed: 85% of stars

## What this study cannot state
- That any signal is a planet or is not one. Confirming needs other telescopes.
- Anything about periods under 1 day or over 60 days; they were never searched.
- Anything about stars unlike the ones sampled. Hunt stars are bright, Sun like stars; scored stars were picked using the lists.
- How common planets are. The sample is small and the scoring stars were chosen for having signals.
- A precise false find rate: the rule was tuned on 100 flipped stars, so a budget of 2 rests on very few counts.

## Files
| path | what |
|---|---|
| `get_data.py` | picks stars, downloads light curves and lists |
| `src/` | FITS reader, cleaning, box search, vetting tests, planted planets, scoring |
| `notebooks/00` to `03` | what we have, audit and guesses, choosing the rule, exam and hunt |
| `reports/` | figures, `captions.json`, `results.json`, `candidates.csv`, `narrative.json` |
| `tests/test_smoke.py` | checks that need no download |

## Run it
```
python get_data.py          # about 2 GB, about 30 minutes on a home connection
python src/run.py           # the searches, about 75 minutes on one thread, safe to stop and restart
jupytext --to ipynb notebooks/*.py && jupyter nbconvert --execute --inplace notebooks/0*.ipynb
python build_report.py
python -m pytest -q tests
```

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
