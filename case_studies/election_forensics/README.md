# Election anomaly tests: how often do they fire on honest data?

**Data source:** [OpenML, data id 43661](https://www.openml.org/d/43661), licence listed there as GPL 2. The description credits the raw numbers to Sergey Shpilkin.

97,704 polling station protocols from the 2018 Russian presidential election, one row per station: voters on the roll, ballots, and votes per candidate.

## What is different here
The usual analysis draws the turnout against share picture, the spikes at round percentages or a digit test, and reads an odd shape as a sign of trouble. It seldom asks how often the same test would complain about an election with nothing wrong in it. This study builds simulated elections that are honest by construction, measures the false alarm rate of eight common checks on them, plants known tampering to see what each check catches, and only then looks at the real table.

The published work this leans on (integer percentage peaks, Kobak, Shpilkin and Pshenichnikov; fingerprint plots, Klimek and co-authors) does use simulated baselines for the peaks. The new part here is putting eight checks side by side on a ladder of honest worlds, with planted tampering and a sealed exam.

## The honest worlds (the assumptions)
All keep the real voter roll of every station. Parameters are read from the real table with medians.

| World | Assumption |
|---|---|
| W0 | every voter and every station is alike |
| W1 | stations vary around one national turnout and share |
| W2 | regions differ, stations vary inside them |
| W3 | local commissions differ, and turnout and share move together inside them |
| WX | W2 plus 6% closed places (hospitals, ships, army units). Never used in training |

**Important:** W2 and W3 take their typical levels from the real data. If something moved a whole region or commission, these worlds treat it as normal. So they are generous to the real table.

## Results
| Measure | Value |
|---|---|
| Honest regions with at least one textbook flag, W3 | 98% |
| False alarms of the "turnout and share move together" rule, W3 | 89% |
| False alarms of the fingerprint corner rule, W3 | 63% |
| False alarms of the Shpilkin excess rule, W3 | 59% |
| False alarms of the second digit rule, worst world | 64% |
| False alarms of the integer rule with a flat 10% chance, worst world | 24% |
| False alarms of the integer rule with a Monte Carlo baseline, worst world | 5.7% |
| Real integer peak score against the largest of 200 honest elections | 14.4 against 1.9 |
| Best single check, detection at 5% false alarms (practice folds) | 44% |
| Random forest on all checks, same setting | 54% |
| Sealed exam: detection | 45% (95% range 42% to 47%; 41% to 47% over five seeds) |
| Sealed exam: false alarms | 3.5% (range 2.3% to 4.7%; 2.3% to 4.7% over five seeds) |
| Sealed exam: AUC | 0.785 |
| Sealed exam: false alarms in the unseen world WX | 11% (6% to 17% over five seeds) |
| Sealed exam: detection of unseen "careful" tampering | 14% |
| Worst false alarm rate when one world is left out of training | 93% (89% to 92% over five seeds) |
| Real regions that look unusual, depending on the assumed world | 22 to 72 of 87 |

## Question by question
### 1. Do the textbook rules stay quiet on honest elections?
* **Thought:** the flat integer rule and the digit test would complain too often.
* **Done:** eight rules on region-sized samples from five honest worlds.
* **Turned out:** at least one rule fires on 98% of honest regions in W3. Correlation (89%), corner (63%) and Shpilkin excess (59%) are the loudest there.
* **Consequence:** a single flag from a long list says very little.
* **Verdict: CLOSED** for these worlds.

### 2. Is the real excess of whole percentages explained by counting chance?
* **Thought:** no.
* **Done:** Monte Carlo baseline from each station's own rates, compared with 200 honest elections.
* **Turned out:** real score 14.4, largest honest score 1.9.
* **Consequence:** this pattern is far outside what counting and arithmetic produce under these assumptions. It does not say where it came from or why.
* **Verdict: CLOSED.**

### 3. Do the shape tests (corner, correlation, Shpilkin) settle anything?
* **Thought:** they depend heavily on the assumed honest world.
* **Done:** compared real national values with each world.
* **Turned out:** honest elections in the richer worlds reach the real Shpilkin excess in 40 of 200 runs. Correlation and corner stay above every honest run, but their thresholds move enormously between worlds.
* **Consequence:** the shape result holds only together with a statement about which world is assumed.
* **Verdict: SPLIT.**

### 4. Does combining the checks help?
* **Thought:** yes, a little.
* **Done:** logistic regression, random forest and boosted trees on the check values, folds split by region, then a sealed exam.
* **Turned out:** detection 54% against 44% for the best single check on practice folds; 45% against 35% on the exam.
* **Consequence:** better, and still misses more than half of tampered regions.
* **Verdict: CLOSED.**

### 5. Can the model be trusted outside the worlds it saw?
* **Thought:** not fully.
* **Done:** left one world out; held back WX and "careful" tampering for the exam.
* **Turned out:** leaving W3 out gives 93% false alarms on it. In WX the alarm rate is 11% (6% to 17% with other seeds), and careful tampering is caught 14% of the time.
* **Consequence:** the promised 5% holds only for worlds like the training ones.
* **Verdict: CLOSED**, and the answer is no.

## How much the numbers move with the random seed
`seed_check.py` repeats the simulation, training, alarm level and exam with five new seeds (`reports/seeds.json`). Detection and the failure on a left out world are steady. The false alarm rate in the unseen world swings from 6% to 17%, and the count of real regions above the model's alarm level runs from 25 to 36 of 87 (24 in the notebooks, just under that range). Read that count as "somewhere between a quarter and two fifths", under these simulated worlds.

## What this study cannot state
* Whether fraud happened at any station, commission or region. A score says a region looks unlike the simulations.
* Who did anything, or how.
* Anything about tampering that moves a whole region or commission evenly: W2 and W3 absorb it.
* Vote moving between candidates. It was caught no better than chance (3% on the exam).
* Anything by region name. Every Cyrillic letter is missing from the source file, so regions are rebuilt from commission numbering and stay unnamed here.

## How the rebuilt regions were checked
`region_totals.csv` holds the votes for all eight candidates in each of the 87 units of the official count (85 federal subjects, Baikonur and voting abroad), taken from the Central Election Commission figures as tabled on Wikipedia. The rebuild gives 87 blocks and each one lands on its own row. `reports/results.json` records how many match exactly and how large the worst mismatch is. An earlier version had 88 blocks, because voting abroad sits in two places in the file.

## Caveats
* Planted stuffing stops at 100% turnout, so 28% of stuffed stations in the test figure hit exactly 100%. The flat integer rule counts these as round, which flatters it, and the model leans on that rule most.
* The tampering sizes and the 6% closed places are my own choices.
* Turnout here means ballots found in the boxes over the roll.
* Turnout and share change with station size, and the honest worlds do not model that link directly.
* The sealed exam has been run again twice, after the region fix and after two bug fixes from review (the spread of the Monte Carlo integer score, and the label of regions where planted tampering changed nothing). No model setting was changed in response to exam results.

## How it is built
`notebooks/00` the protocols, the file problem and the region check, `01` cleaning, guesses and honest worlds, `02` power of each check and the models, `03` sealed exam and the real table. 56 figures, each with a takeaway computed from the run (`reports/captions.json`, `reports/results.json`).

## Run it
```
pip install -r ../../requirements.txt jupytext nbconvert ipykernel pyarrow lightgbm
python get_data.py
cd notebooks && for f in 0*.py; do jupytext --to ipynb $f && jupyter nbconvert --execute --inplace ${f%.py}.ipynb; done
cd .. && python build_report.py
python seed_check.py
python -m pytest -q tests
```

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
