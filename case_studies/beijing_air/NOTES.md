# Notes: findings and what went wrong

## Findings (numbers are in `reports/results.json` and the figure takeaways)
1. **Wind really carries smog changes between stations.** Compass check on development data: 83.6% of station pairs lead in the wind direction, 91.7% flip when the wind is reversed, best lag rank-correlates 0.48 with distance over wind speed. Calm air is not perfectly neutral (mean lead score 0.012, so the guess "within 0.01 of zero" was rejected, narrowly).
2. **But neighbours help mostly because the city moves together.** On the exam the plain city average delivers 70.9% of the full neighbour gain at 1 hour and 93.2% at 6 hours.
3. **Wind-aware features beat their placebos.** At 3 hours the upwind feature beats the downwind placebo and the shuffled-map placebo with ranges clear of zero; the horizon-aware arrival feature beats both at 1, 3 and 6 hours. It does not beat closeness-only weighting (guess X3 rejected: upwind is worse by 0.0028 at 3 hours).
4. **On top of the city average, wind adds a small real amount** at 1 and 3 hours (ranges clear of zero, 0.87% of that model's 3-hour error), and nothing visible for the arrival feature at 6 hours (guess X7 rejected as a whole).
5. **Early warning helps a little.** City plus upwind has the best surge PR-AUC (0.198 against 0.124 for own columns). The alarm saves 12.3% (own) to 24.5% (city plus upwind) of the cost of never alarming when a miss costs 12 false alarms, an assumed ratio.
6. **A shuffled split flatters the score** by 9.0% at 6 hours and up to 16.4% at the worst horizon.
7. The most accurate upwind setting in the development grid (100 km radius, power 1) is the least wind-selective one. I kept 25 km and power 2 on purpose (the study asks what wind selectivity adds) and show the price: 0.92% more error than the best setting.

## Guesses that were rejected (kept as rejected)
Notebook 01: H1 (heating season ratio 1.17, needed 1.5), H2 (weekday swing 16.8%), H7 (calm-air lead score), H9 (upwind rises before downwind ahead of a surge: gap +0.026, range -0.003 to +0.073). Notebook 02: B1 (boosted trees beat persistence by only 1% at 1 hour and 10% at 24 hours), B2 (random split flatters 9% at 6 hours, needed 15%), N2, N3, W1 (the upwind gain is larger in calm air than in strong wind), L1 (ridge is 5% worse, needed 10%). Exam: X2, X3, X5, X6, X7.

## What went wrong, and what I did
* First model learned the log level directly and lost to persistence at 1 hour. Fix: learn the change from the current level (the "anchor").
* A test that scrambles the future caught a leak: when a station's reading was missing, my first anchor fell back to the mean of the whole series. It now falls back to the 24-hour average and then to a fixed typical value.
* The shuffled-map placebo had one station left in its own place (Dingling). A test now checks that nobody stays put, and the shuffle was fixed before the final run.
* The 12 stations share only 8 weather series. I found it by comparing the wind columns pair by pair (the data page does not say), and it changes what "own wind" means.
* Station coordinates are not in the data. The approximate positions I typed passed the compass check, which is the only validation they have.
* The alarm threshold chosen on the 2015-16 holdout caught 43.5% of exam surges, below the 60% target, so thresholds do not carry over between years unchanged.
* The first draft of several captions had fixed wording (for example "the methods agree"); captions are now conditional on the numbers.

## Checks
Run: pytest (8 tests: no future information in features, arrival features, fold gaps, upwind weights, shuffle map, bootstrap, surge labels), 0 error cells, figure count 72 equal to caption count, edge-label check, banned-phrase scan, a smoke run of notebooks 02 and 03 in small mode, and a full local run.
Not run: Kaggle or GPU runs, other Python or library versions, a second random seed for the model fits, an alternative set of station coordinates.
