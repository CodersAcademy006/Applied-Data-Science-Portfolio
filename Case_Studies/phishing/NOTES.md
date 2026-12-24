# Notes: phishing case study (issue #25)

## Decisions
* **Grouping key:** registered domain (last two labels, last three for short second labels such as co.uk). All validation and the exam split by this key. A few dozen domains carry both labels (shared hosting), which makes the key a rough one for those.
* **Exam:** 20% of domains, fixed seed, opened once in notebook 03. Notebook 02 never reads those rows.
* **Cost model:** false alarm 1, missed phish 10, per 1,000 pages. The flag threshold is chosen on out-of-fold scores of the tuned model, from practice data only.
* **Negative codes** in `domain_age` and `domain_registration_length` are kept as they are (trees can use them as their own group).
* **Feature families:** URL text 36, host name 18, page content 25, outside lookups 8. Listed in `src/data.py`.
* **Cheap columns for the attacker test:** 23 columns an attacker controls at almost no cost (list `CHEAP` in `src/data.py`).
* **Speed:** 3 folds, 100-tree models for ablations, an 8-setting grid, 200 bootstrap draws, SHAP on 2,000 rows. `PHISH_SAMPLE=1` shrinks everything to about 3,000 rows and writes to /tmp/phish_smoke.

## Open items
- Three runs on Kaggle: version 1 failed on library partial dependence, version 2 failed on a negative error bar in the full data (both fixed, see below), version 3 ran clean, all four notebooks, 79 figures.
- Surprise: the best single column alone (google_index, AUC 0.865) comes from an outside lookup, and removing the four suspect lookup columns raises cost from 135 to 182.
- Surprise: tuning did not matter much (the worst setting costs 145 against 127 for the best, with 373 saved against the dumb answer).
- The depth-3 tree is clearly worse than the boosted model (310 against 168 on the same 8 columns), so a tiny readable model costs real money here.
- Caption fixes after opening 3 of 79 PNGs (59, 60, 70): the hardening caption now warns that the 100% hardened recall comes from one fixed attack pattern, and the calibration caption says the middle bins have few points.

## Kaggle failures and guards
- First Kaggle smoke failed in notebook 03: scikit-learn's partial dependence helper hit "cannot reshape array of size 1 into shape (2)" on the newer version Kaggle ships. It passed on the Mac. Guard: partial dependence and the ICE plot are now computed by hand (set one column to each grid value and average the predictions), so the code does not depend on the library version.
- Second Kaggle run: smoke passed but the full run of notebook 01 failed with "'yerr' must not contain negative values". On the full data a group with every page phishing gives a confidence range whose edge lands a hair below the average (a rounding effect), and the bar chart refuses negative error sizes. It never showed on the small smoke sample. Guard: the three bar charts clip the error sizes at zero.

## Local rerun on the Mac (24 Dec)
Reran all four notebooks locally after merging the label-wrapping fix: no failed cells, 79 figures, and an edge scan finds no figure with cut-off labels (figures 14, 16, 51 and 55 are fixed). Numbers moved a little against the earlier Kaggle run because the Mac has a newer scikit-learn (exam cost 154 against 173, recall 98.7% against 97.9%, false alarm rate 18.0% against 13.7%); the README now quotes the Mac run. Earlier lines in this file that quote Kaggle-run numbers describe that older run.
