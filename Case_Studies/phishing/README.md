# Phishing web pages: what does a missed phish cost?

A case study on 11,430 web pages (about half phishing, half legitimate), each described by 87 numbers taken from the address, the page, and outside lookups such as domain age and search-engine index. A filter has to decide for each page: let it through or flag it for a human check. A missed phish costs far more than a false alarm, so the study starts from that cost and builds everything around it.

**Data.** Kaggle `shashwatwork/web-page-phishing-detection-dataset` (file `dataset_phishing.csv`, CC BY 4.0). `python get_data.py` puts it in `data/` (git-ignored). The Kaggle runner copies it from the attached dataset.

## How this study is built
1. **00 The inbox.** Look at raw rows, types, zeros, impossible values and the four feature families (address text, host name, page content, outside lookups).
2. **01 Clones and leaks.** Hunt for repeated websites and near-copy addresses, measure how much a random split lets the model peek, find columns that give the label away or reflect how the data was collected. Guesses are written before each check and the verdict is computed.
3. **02 The cost of being wrong.** Price the dumb answers, compare random and domain-grouped validation, draw cost curves for several miss costs, re-weight to realistic phishing shares, run feature-family ablations, compare a tiny readable model with a boosted one (speed, size, cost).
4. **03 The exam and the attacker.** Open the locked 20% of domains once, bootstrap ranges over whole domains, weak groups and individual mistakes, an attacker test that overwrites the cheapest columns, a hardened model, then permutation importance, SHAP and partial dependence.

## What to open
* `reports/report.html` and `reports/report.pdf`: every figure with its takeaway, built from computed numbers.
* `notebooks/*.py`: jupytext sources of the four notebooks (executed copies come from the Kaggle run).
* `NOTES.md`: assumptions and decisions. `HANDOFF.md`: how the run was produced.

## Headline numbers
All values come from `reports/results.json` after the Kaggle run. Until then they are placeholders.

| Measure | Value |
|---|---|
| Cost per 1,000 pages, flag everything | TODO-after-run |
| Cost per 1,000 pages, best one-line rule | TODO-after-run |
| Cost per 1,000 pages on the exam (95% range) | TODO-after-run |
| Exam AUC | TODO-after-run |
| Exam recall and false alarm rate at the chosen threshold | TODO-after-run |
| Share of a random test set whose domain is in training | TODO-after-run |
| Recall after cheap attacker edits (original and hardened) | TODO-after-run |
| Address-only model cost on the exam | TODO-after-run |

## Assumptions to keep in mind
* A missed phish costs 10 and a false alarm costs 1. This is an assumption of the study; part 2 shows other values.
* The file is about half phishing. Realistic feeds have far fewer, and part 3 shows precision re-weighted to 1 in 100 and 1 in 1,000.
* The registered domain is found with a short rule of thumb and the full public suffix list is not used.
* The attacker test overwrites columns with typical safe values and leaves related columns alone, so it approximates a real edit.

## Caveats
TODO-after-run: write the final caveats once the numbers are in (collection effect of the safe pages, exam range width, weakest groups).

## Run it
```
pip install -r ../../requirements.txt lightgbm shap jupytext
python get_data.py
./smoke.sh 00_the_inbox      # tiny run on about 3,000 rows, outputs in /tmp/phish_smoke
python -m pytest -q tests
```
Full run: `kaggle/runner.py` (a private Kaggle script kernel) clones the branch, smoke-runs every notebook, runs them in full and builds the report.
