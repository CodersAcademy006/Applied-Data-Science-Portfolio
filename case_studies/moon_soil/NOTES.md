# Notes

## Findings
- Titanium from gamma rays is weak over the highlands (below twice its error on 76% of the surface) yet scores best at the sample sites.
- The sharp optical iron map wins on average at the sites and is badly off at Apollo 16.
- Apollo 14 and 15 thorium are overestimated by the gamma ray pixel (about 10.7 and 6.4 ppm against 6.7 and 2.3). Both sites sit near very thorium rich ground, which the blur drags in.

## What went wrong
- The first blur search stopped at 340 km and the best value sat on that edge. The range was widened to 650 km and the minimum stayed at 340.
- The extreme soil search picks very unusual pixels, so the province map is mostly one colour. A k-means map was added after seeing this. It is not scored. The frozen claims were left as they were.
- The thorium claim covers only 1% of the surface for the same reason.
- ISRO PRADAN needs a login (403 without it). Skipped.

## Scope
Kept to about 30 figures. No Clementine, no Diviner, no ISRO data.
