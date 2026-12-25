# Phishing web pages: what does a missed phish cost?

**Data source:** [Kaggle, shashwatwork/web-page-phishing-detection-dataset](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset)

A case study on 11,430 web pages (about half phishing, half legitimate), each described by 87 numbers taken from the address, the page, and outside lookups such as domain age and search-engine index. A filter has to decide for each page: let it through or flag it for a human check. A missed phish costs far more than a false alarm, so the study starts from that cost and builds everything around it.

**Data.** Kaggle `shashwatwork/web-page-phishing-detection-dataset` (file `dataset_phishing.csv`, CC BY 4.0). `python get_data.py` puts it in `data/` (git-ignored). The Kaggle runner copies it from the attached dataset.

## How this study is built
1. **00 The inbox.** Look at raw rows, types, zeros, impossible values and the four feature families (address text, host name, page content, outside lookups).
2. **01 Clones and leaks.** Hunt for repeated websites and near-copy addresses, measure how much a random split lets the model peek, find columns that give the label away or reflect how the data was collected. Guesses are written before each check and the verdict is computed.
3. **02 The cost of being wrong.** Price the dumb answers, compare random and domain-grouped validation, draw cost curves for several miss costs, re-weight to realistic phishing shares, run feature-family ablations, compare a tiny readable model with a boosted one (speed, size, cost).
4. **03 The exam and the attacker.** Open the locked 20% of domains once, bootstrap ranges over whole domains, weak groups and individual mistakes, an attacker test that overwrites the cheapest columns, a hardened model, then permutation importance, SHAP and partial dependence.

## What to open
* `reports/report.html` and `reports/report.pdf`: every figure with its takeaway, built from computed numbers.
* `notebooks/*.py`: jupytext sources of the four notebooks (executed copies are committed as `.ipynb` next to them).
* `NOTES.md`: assumptions and decisions. `HANDOFF.md`: how the run was produced.

## Headline numbers
All values come from `reports/results.json` (full Kaggle run, 11,430 pages, about half phishing). A missed phish is priced at 10 and a false alarm at 1, per 1,000 pages. These prices are assumptions.

| Measure | Value |
|---|---|
| Cost on practice folds: flag nothing / flag everything / best one-line rule (not indexed by the search engine) | 5,005 / 500 / 567 |
| Cost on the sealed exam, flag everything | 502 |
| Cost on the sealed exam, main model | 154 (95% range 110 to 202) |
| Cost on the exam, address text only | 320 |
| Exam AUC | 0.988 |
| Exam recall and false alarm rate at the chosen threshold (0.06) | 98.7% and 18.0% |
| Share of a random test set whose domain is in training | 49% |
| Recall after cheap attacker edits, original model | 98.7% falls to 92.9% (87.4% when four lookups are overwritten) |

## Assumptions to keep in mind
* A missed phish costs 10 and a false alarm costs 1. This is an assumption of the study; part 2 shows other values.
* The file is about half phishing. Realistic feeds have far fewer, and part 3 shows precision re-weighted to 1 in 100 and 1 in 1,000.
* The registered domain is found with a short rule of thumb and the full public suffix list is not used.
* The attacker test overwrites columns with typical safe values and leaves related columns alone, so it approximates a real edit.

## Caveats
* On a realistic feed with 1 phish in 100 pages, the same threshold gives precision of only 5% on the exam. A threshold picked for that mix is about 0.89, and on practice folds it gives precision 40%. The headline cost depends on the mix, so quote it with the 50% share.
* A random split puts the same registered domain on both sides for 49% of test pages. Grouped by domain, the nearest-neighbour check drops from 94.8% to 91.2% accuracy, so I split by domain everywhere.
* Weakest spots on the exam: safe pages that look obscure (page rank 0 to 1) are flagged 56% of the time. The weakest recall group is URLs under 40 characters at 96%.
* The hardened model reaches 100% recall under my attack (clean cost rises from 154 to 188, attacked cost falls from 444 to 80), but the attack writes the same safe median into every edited column, so the model can learn that fingerprint. Treat that figure as a sign it spotted this attack, and say nothing about a cleverer one.
* The exam range is wide (110 to 202) because the exam holds only about 20% of the domains.

## Run it
```
pip install -r ../../requirements.txt lightgbm shap jupytext
python get_data.py
./smoke.sh 00_the_inbox      # tiny run on about 3,000 rows, outputs in /tmp/phish_smoke
python -m pytest -q tests
```
Full run: `kaggle/runner.py` (a private Kaggle script kernel) clones the branch, smoke-runs every notebook, runs them in full and builds the report.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
