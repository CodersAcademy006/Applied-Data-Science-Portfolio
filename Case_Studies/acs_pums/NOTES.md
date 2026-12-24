# NOTES: ACS PUMS

Findings below were copied from `reports/results.json` after the full run (local Mac, one thread).

## Findings
* H1: SUPPORTED: 7 of 10 headline numbers differ by more than 1.645 standard errors without weights.
* H2: NOT SUPPORTED: replicate SE 0.469 against textbook 0.506 (ratio 0.93); household bootstrap 0.525.
* H3: SUPPORTED: women's median is 86.6% of men's, 90% range 83.5% to 89.6%.
* H4: SUPPORTED: left-over gap 12.2 points with full controls against 15.2 raw; range 11.2 to 13.2.
* H5: SUPPORTED: 6 of 6 steps go up; top group $48.81 against $18.55 at the bottom.
* H6: SUPPORTED: the peak bin is at age 46.
* H7: SUPPORTED: occupation group 21.2% (range 20.3% to 22.1%) against sex x race 4.2% (range 3.7% to 4.6%).
* H8: NOT SUPPORTED: 76.4% drive (range 75.9% to 76.8%); between-PUMA transit variation is 19.1 times the sampling variance.
* H9: SUPPORTED: top fifth 32.8 min (range 32.0 to 33.5) against bottom fifth 25.3 min (range 24.5 to 26.0).
* H10: SUPPORTED: bachelor 22.7% (range 21.9 to 23.6) against high school 7.7% (range 7.1 to 8.4).
* H11: SUPPORTED: Black raw -27.0, controlled -11.1 (upper end -8.2); Hispanic raw -25.7, controlled -4.4 (upper end -2.0)
* H12: SUPPORTED: 25-34: women 79.8%, men 84.5%, ranges apart; 35-44: women 78.2%, men 85.4%, ranges apart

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
* The full local run had no failed notebook.

## Figure review
Opened 11 of 79 figures (a random sample plus the headline ones). One defect found and fixed: figure 12 printed the label "hourly wage between 4and400" because dollar signs start math text in matplotlib; the signs are escaped now. The other opened figures read correctly against their captions. The remaining figures were not opened.
