# Mexico COVID-19: who gets tested, how long the rows wait, and what a risk score is worth

**Data source:** [OpenML, data id 43428](https://www.openml.org/d/43428)

This study uses 263,007 people who were tested for COVID-19 in Mexico between January and early June 2020 (OpenML 43428, "Mexico COVID-19 clinical data", licence CC0). Each row has age, sex, ten illness flags, pneumonia, whether the person stayed in hospital, the clinic, the test result and a death date if the person had died. The goal is a risk score for dying within 14 days of first symptoms, built and tested the way it would be used: learn from the past, score a later period.

**Read first:** `reports/report.html` (every figure with its takeaway) or `reports/report.pdf`. The story is in four notebooks under `notebooks/`.

## What is different here
Most public notebooks on this file drop the odd codes, balance the classes, split rows at random and report accuracy or AUC for "has a death date". This study asks what that label really is. The file has two filters stacked on top of each other, and the study measures both:
1. **The door.** Only people who were tested are in the file, and who got tested changed week by week and clinic by clinic (share positive went from 11% to 43%, sentinel clinics kept 40% of their people in hospital against 19% elsewhere). A negative-control group (people who tested negative) shows how much of any "COVID risk" score is general frailty.
2. **The clock.** The death date is only filled in if the person had died on the day the row was written. A person who dies a week later stays "alive" in the row. Among people kept in hospital the death share is 3.0% when the row was written within 2 days of first symptoms and 16.4% at 22 or more days. The study treats the file as survival data (rows are cut off at the day they were written) and uses a fixed-window outcome, "died within 14 days of first symptoms", with weights that count each labelled person for the similar people whose rows were written too early to know.

Then it checks what the usual recipe gets wrong in numbers: the score reads fine (AUC barely moves) while the level of the predicted risk is off by a factor of 2.3 on the usual exam. It also tests the model on a **sealed later period** with time-shift checks (frozen model against refits), and shows a decision curve with its assumptions written out.

## Data and splits
The file covers symptom starts from January to early June 2020, which is the first wave only, so "waves" in this study means weeks of that rise. A 38.6% sealed exam (everyone with symptoms from 11 May 2020, 101,477 people) was cut off before any chart. Development is everything earlier (161,530 people, 3,244 deaths seen). Train and test splits inside development follow the first-symptom date (three windows: test 1-15 Apr, 16-30 Apr, 1-10 May).

Because the file ends on 3 June, only people whose symptoms began 11 to 16 May can be followed for 14 days, so the exam score is for that one-week cohort (35,831 people, 4,532 labelled with 532 deaths inside 14 days; the rest could not be labelled yet).

## Results
Numbers come from the latest full run on the Mac (`reports/results.json`).

- **The door shifts.** Share positive rose from 10.6% (first March week) to 42.9% (first May week). Hospital share among the tested fell from 29.2% (6 to 19 April) to 24.0% (from 4 May). For people aged 80 and over it fell from 73.0% to 59.0%.
- **The clock bends every death share.** Naive death share among hospital patients goes from 3.0% (row written within 2 days of onset) to 16.4% (22+ days), 5.5 times. Kaplan-Meier chance of death by day 14: 10.5% for positive people kept in hospital, 6.1% for negative people kept in hospital, 0.68% (positive) and 0.12% (negative) for people sent home.
- **The naive trend and the 14-day trend disagree on timing.** The naive death share peaks in the week of 23 March and falls 43% to the week of 4 May. The weighted 14-day share peaks in the week of 13 April and falls 30%.
- **Negative control.** Test-negative people have a 14-day death share of 1.34% against 3.65% for positives (ratio 0.37; 0.76 at age 80 and over). A model trained only on negatives scores AUC 0.869 on positives, the same as a model trained on positives (0.869). On the exam, a negatives-only model scores 0.898 on positives. Shuffling the test result in the final model costs 0.0014 AUC; dropping it from the columns changes mean AUC by 0.0000.
- **Hypotheses.** Of 10 written before testing, 8 held and 2 failed. Wrong: "age is the strongest single column" (age 0.760, pneumonia 0.766, and staying in hospital 0.825 is stronger but is a result of illness), and "men die more than women at every age from 40" (the ratio is 2.26 at 40-49 and 0.93 at 80 and over). One verdict depends on the window: the fall from end of March to early May is 41% naive against 17% weighted.
- **Baselines and models (3 time folds).** AUC: age-60 flag 0.666, hand points score 0.875, logistic on Door columns 0.887, boosted trees on People columns 0.790, Door 0.896, Queue 0.912. Columns that describe how the person got into the file (sector and state) lift AUC by 0.013; the test result adds nothing; sentinel clinic adds nothing.
- **Random split against time split.** Random 5-fold AUC 0.905 against 0.896 with time folds on the same model (a gap of 0.009). Here the split matters less than the label.
- **The clock inside a model.** Trained on the naive label, the model predicts 93% of the observed 14-day death share on held-out people from the same period; trained on the 14-day label it predicts 102%. AUC changes by 0.017 in favour of the 14-day label.
- **Drift and retraining.** A model frozen at 31 March predicts 0.79 times the observed risk in the week of 4 May (AUC 0.909); refitting every week on everything before it gives 1.03 (AUC 0.914); on the last 3 weeks only 1.16 (0.912). The biggest population shift between early and late crowd is the test-positive share.
- **Exam (opened once; 11-16 May cohort, 4,532 labelled people).** AUC (95% bootstrap range): boosted trees on Queue columns 0.932 (0.919 to 0.943), boosted Door 0.920 (0.907 to 0.931), logistic Door 0.910 (0.896 to 0.922), hand points score 0.894 (0.882 to 0.907), age-60 flag 0.703. Brier skill: 0.132, 0.098, 0.086, 0.067, 0.020. All five paired differences between neighbouring models stay above zero.
- **Calibration.** The boosted model predicts 1.13 times the observed 14-day share (observed 1.97%); logistic 0.97. In 3 of 10 risk tenths the predicted risk misses the range.
- **Usual exam against clock-aware exam.** On all 101,477 exam rows against the naive death label, the same model reads AUC 0.921 (0.916 to 0.925) and appears to over-predict by a factor of 2.30. Against the 14-day label on the labelled cohort it reads AUC 0.932 and over-predicts by 1.13. The clock barely touches ranking and changes the level of risk by a factor of two.
- **Subgroups.** 7 of 20 scored groups have a predicted/observed range that misses 1. The weakest ranking is inside age 80 and over (AUC 0.765) and inside people kept in hospital (the lowest range on the left of figure 48 after age 80+).
- **Use of the score.** The riskiest 5% hold 53% of 14-day deaths, the riskiest 10% hold 75%, the riskiest 20% hold 92%. In a decision curve the boosted model beats the hand score at 98% of cut-offs (net benefit 0.0102 against 0.0075 per person at a 5% cut-off).
- **What the model uses.** Shuffling a column: kept in hospital (0.134 AUC lost), age (0.027), days to clinic (0.024), state (0.022), pneumonia (0.016). Partial-dependence range ranks kept in hospital, state, age. Rank correlation between the two methods is 0.89.
- **Death or ICU among hospital patients.** AUC 0.682 for death within 14 days and 0.627 for death or ICU. ICU is a care decision as much as an outcome, so it is only a side target.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | rows, codes, dates, the clock, who is in the file, sealed exam |
| `notebooks/01_audit_and_eda` | the door, the clock, negative control, usual patterns, 10 hypotheses with computed verdicts |
| `notebooks/02_baselines_and_experiments` | simple rules, models on three feature sets, random against time split, clock effect, queue ablation, negative control and policy switch, drift and retraining, tuning, errors, second target |
| `notebooks/03_final_exam_and_interpretation` | sealed exam with bootstrap ranges, calibration, usual against clock-aware exam, subgroups, decision curve, two importance methods |
| `src/` | `data.py` (cleaning, clock-fix weights, time folds), `models.py` (logistic, boosted trees, points score), `nbutil.py` (scores, bootstrap, helpers) |
| `tests/` | 6 tests of the weights and scoring code |
| `reports/` | 55 figures, `captions.json`, `results.json`, `report.html`, `report.pdf`, `environment.json` |

## Run it
```
python get_data.py            # downloads the file from OpenML once (on a Mac, set SSL_CERT_FILE=/etc/ssl/cert.pem if certificates fail)
# execute notebooks 00 to 03 in order, then
python build_report.py
```
Each notebook runs in under a minute. A smoke run on a 30,000-row sample: `./smoke.sh 00_what_we_have` and so on.

## Limits
- The file holds only tested people. Nothing here says anything about people who were never tested.
- The file covers one rise of one wave (symptoms from January to early June 2020). A "wave to wave" check was not possible; time shift here means week to week inside that rise.
- The clock fix assumes that, among people with the same stay type and week of first symptoms, the day a row was written does not depend on how ill the person was. This cannot be checked from the file. The weights reach 9.9 and the weighting behaves like 33,977 independent people.
- The exam speaks for one week of onsets (11 to 16 May), the only period that can be followed for 14 days.
- The development weights use censoring curves fitted on all development rows, so the early-window backtests carry a little hindsight. The exam weights come from the exam cohort's own record times.
- Tuning picked the smallest tree size in the grid (4 leaves), at the edge of the grid.
- Ranking by "kept in hospital" is partly a care decision; the Queue columns describe the health system as well as the patient.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
