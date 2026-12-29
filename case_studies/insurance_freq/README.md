# Car insurance claim frequency: who wins a price war?

**Data source:** [OpenML, data id 41214](https://www.openml.org/d/41214)

An insurer needs to know how many claims a year to expect from each kind of driver, because that number sets the price. This study uses 678,013 French car-liability policies (OpenML 41214, `freMTPL2freq`, licence CC0). Each policy was insured for a different part of a year, so the study spends most of its effort on handling insured time properly and on checking what a pricing model is worth once rivals have one too.

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different here
The usual public notebook fits a Poisson model and a boosted model to this file and compares two scores. This study adds three things the usual notebook skips:
1. **A measured cost for each common shortcut with insured time** (five of them, same model, same folds, same score). The textbook treatment (rate times exposure) turned out not to be the best scorer here: very short policies claim far more per year than the textbook assumes.
2. **A split check.** About 38% of rows share every feature value with another row (probably the same car renewed). Splitting those twins across train and test inflates the score by 4.4 points of skill, and the study keeps twins together everywhere.
3. **A price-war simulation.** Three insurers (flat price, Poisson model, boosted model) price the same sealed exam customers, customers pick cheaper quotes, and each insurer pays the real claim counts. The claim cost, the load and the price sensitivity are assumptions, and each one is varied.

## Data and splits
The file has 12 columns: driver age, car age and power, bonus-malus level (50 is the best discount, 100 neutral), brand, fuel, area, region, density, insured years and claim count. A 20% sealed exam (135,403 policies, 7,329 claims) is cut off before any chart, keeping identical rows on one side. Claims are capped at 4 and exposure at 1 year (together they move the overall rate by -0.09%).

## Results
Numbers come from the latest full run on the Mac (`reports/results.json`).

- **Claims are rare and the file is noisy.** 0.100 claims per insured year, 94.9% of policies with no claim. Accuracy is useless here ("nobody claims" is right 94.9% of the time), so the study scores with Poisson deviance and Gini.
- **Short policies claim far more per year.** The shortest policies (under 0.05 years) run at 1.06 claims per year against 0.10 overall, and new cars (age 0) claim at 0.315 against about 0.09 for cars aged 1 to 4. New cars on short policies reach 0.89. The file does not say why; one possibility is that a claim often ends the policy.
- **Hypotheses.** Of 8 written before testing, 4 held and 4 failed. Wrong: brand differences are small (highest brand is 1.56 times the lowest), diesel claims more than petrol (it depends on car age), claims per year do not depend on policy length (15.5 times between bands), repeated rows claim at the same rate as one-off rows (0.119 against 0.094). The driver-age curve falls steeply and then stays flat, with no rise for older drivers.
- **Exposure shortcuts (15% sample, 3 folds).** Skill over the constant rate: S0 textbook 5.10%, S1 ignore exposure 6.07%, S3 claim yes or no 6.12%, S5 exposure as a plain column 9.26%, S2 drop short policies -4.83%, S4 plain squared error on rates -86.9%. S5 cannot be used for pricing because nobody knows at quote time how long the customer will stay. Total predicted over actual claims: S0 0.986, S2 0.712, S4 2.46.
- **Careless splitting inflates the score.** The same flexible boosted model scores 2.37% skill with twins kept together and 6.81% with a random split.
- **Exam (opened once).** Deviance skill over the constant rate: boosted trees 7.72% (range 7.17% to 8.23%), Poisson model with two interaction terms 5.24% (4.73% to 5.61%), bonus-malus tiers 1.95%. Gini: 0.325, 0.286, 0.154. Paired gain of the boosted model over the Poisson model: 0.0083 deviance per policy (range 0.0074 to 0.0092). Total predicted claims are 97.7% of actual for both models.
- **Where the models are wrong.** Across groups of age, region, brand, car age, exposure and density, between 1 and 4 groups per split have a range that misses 1 (4 of 5 exposure bands for the boosted model): short policies are the hardest to price.
- **Price war (assumed 1,200 per claim, 10% load, price sensitivity 10).** Expected profit: boosted insurer +330,247 (range 247,777 to 418,004), Poisson insurer -52,659 (range -137,510 to 19,612), flat insurer -1,694,354. The flat insurer keeps 99% of the riskiest tenth of customers and almost none of the safest tenth. The boosted insurer beats the Poisson insurer at all six price sensitivities tested; in a duel of the two it earns +537,087 against -763,094. All of this is a thought experiment in assumed money and says nothing about any real insurer.
- **What the models use.** Shuffling one column ranks bonus-malus, car age and brand on top; the partial-dependence range ranks bonus-malus, car age and driver age. The two methods agree on the top two and have rank correlation 0.87.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | rows, claim counts, exposure, columns, file order, repeated rows |
| `notebooks/01_audit_and_eda` | patterns column by column and in pairs, 8 hypotheses with computed verdicts, caps |
| `notebooks/02_baselines_and_experiments` | yardsticks, split check, baselines, five exposure shortcuts, tuning, experiments, error analysis |
| `notebooks/03_exam_and_price_war` | sealed exam, errors by group, price war and its sensitivity, two importance methods |
| `src/` | `data.py` (load, caps, twin-safe splits), `models.py` (Poisson model, boosted trees, deviance, Gini, calibration), `nbutil.py` |
| `tests/` | 5 tests of the scoring code |
| `reports/` | 68 figures, `captions.json`, `results.json`, `report.html`, `report.pdf`, `environment.json` |

## Run it
```
python get_data.py            # downloads the 7 MB file from OpenML once (on a Mac, set SSL_CERT_FILE=/etc/ssl/cert.pem if certificates fail)
# execute notebooks 00 to 03 in order, then
python build_report.py
```
A smoke run on 40,000 rows: `INS_SAMPLE=1 ./smoke.sh 00_what_we_have` and so on.

## Limits
- The file has claim counts but no claim amounts, so every money number in the price war uses an assumed cost per claim.
- Customers choose among quotes by a simple price-sensitivity rule; real markets have loyalty, brand and cover differences.
- One country, one period, no dates in the file, so no time-ordered test was possible.
- Notebook 2 runs its experiments on a 15% sample, so close models cannot be separated there; the exam uses the full development part.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
