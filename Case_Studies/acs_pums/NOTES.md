# NOTES: ACS PUMS

Findings are copied here after the full run. Every item below is a placeholder until then.

## Findings
TODO-after-run: one line per hypothesis H1 to H12 from `reports/results.json` (keys H1 to H12 hold the verdict text).

## Decisions made while writing the code
* One state (Pennsylvania). The US file is 603 MB zipped and adds nothing to the method.
* Exam split is a hash of the household number (20%). Notebooks 0 to 2 only read the other 80%.
* Hourly pay is wages (in 2024 dollars via ADJINC) divided by usual hours times weeks worked; kept between $4 and $400.
* Wage workers are employees aged 25 to 64; the self-employed are left out because their pay sits in other columns.
* Folds keep households together because people in one home share jobs, areas and answers.
* The sex and race columns stay out of the shipped model unless adding them beats the blind model by more than twice the fold spread (notebook 2, section 7).
* No scikit-learn display helpers: partial dependence is hand-made.

## Failures and guards
* Groups with fewer than 30 or 40 rows are skipped with a printed note (`group_stat`, fairness slices).
* Error sizes are clipped at zero before plotting.
* TODO-after-run: add every failure from the Kaggle or local full run here with its guard.
