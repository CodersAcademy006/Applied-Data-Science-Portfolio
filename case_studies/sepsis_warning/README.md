# Sepsis early warning: how many hours does a fixed alarm budget buy?

**Data source:** [PhysioNet / Computing in Cardiology Challenge 2019, version 1.0.0](https://physionet.org/content/challenge-2019/1.0.0/) (CC BY 4.0), read through the Kaggle copy [salikhussaini49/prediction-of-sepsis](https://www.kaggle.com/datasets/salikhussaini49/prediction-of-sepsis).

Sepsis is the body's runaway reaction to an infection, and hours matter. This study uses 40,336 intensive care patients from two hospitals (A and B), one row per patient per hour. A ward that is flooded with alarms stops listening, so every model here gets the same allowance: **0.1 false alarms per bed per day** (one a day in a 10 bed unit). The score is **warning hours**: hours between the first useful alarm and the start of sepsis, averaged over every sepsis patient, with 0 for a missed one.

## What is different here
The most upvoted public notebook I opened for this data fills gaps forward, splits single hours at random and reports accuracy and AUC. This study scores a whole alarm policy in warning hours at a fixed false alarm budget. It separates what was **measured** from what the staff chose to **order**, adds a clock-only and a random-alarm baseline, and trains in one hospital and tests in the other. That approach cannot show that a model which only knows how long the patient has been in intensive care matches the full model on this score.

## Results
Sealed exams: new patients of hospital A (340 with sepsis) and all of hospital B (919 with sepsis). Models and thresholds come from hospital A development patients. Warning hours use a threshold re-set to a true 0.1 budget in each exam set, with 95% ranges from resampling patients. The last column is the false alarm rate in B when the hospital A threshold is used unchanged.

| input | A, new patients | B, never seen | B, carried threshold: false alarms per bed per day |
|---|---|---|---|
| random alarms | 0.41 (0.23 to 0.61) | 0.40 (0.29 to 0.51) | 0.098 |
| bedside rule | 0.43 (0.26 to 0.63) | 0.99 (0.84 to 1.16) | 0.053 |
| clock only | 2.26 (1.82 to 2.67) | 2.17 (1.90 to 2.41) | 0.101 |
| values, gaps filled | 1.29 (0.98 to 1.55) | 1.13 (0.94 to 1.32) | 0.066 |
| values, gaps left in | 1.54 (1.20 to 1.86) | 1.51 (1.30 to 1.70) | 0.021 |
| ordering only | 2.14 (1.69 to 2.53) | 1.97 (1.72 to 2.19) | 0.089 |
| ordering, counts only | 1.44 (1.09 to 1.77) | 0.77 (0.61 to 0.93) | 0.005 |
| no clock inputs | 1.78 (1.39 to 2.12) | 1.33 (1.13 to 1.51) | 0.006 |
| everything | 2.39 (1.93 to 2.73) | 2.41 (2.14 to 2.66) | 0.094 |

Warning hours in hospital B by the ICU hour at which sepsis started:

| input | by hour 12 | 13 to 48 | 49 to 120 | after 120 |
|---|---|---|---|---|
| clock only | 0.00 | 0.00 | 3.61 | 6.07 |
| values, gaps filled | 0.34 | 0.65 | 1.42 | 2.30 |
| no clock inputs | 0.41 | 0.81 | 1.78 | 2.33 |
| everything | 0.00 | 0.00 | 3.69 | 7.41 |

In plain words:
* The clock ties the full model. It rings every 8 hours once a patient has stayed long enough, and the useful window is 12 hours, so any onset after that point is sure to get a ring inside its window.
* For onsets in the first 48 hours, the full model and the clock gave no warning at all.
* Hourly AUC hides this. Everything has the best AUC, and the clock still matches it on warning hours.

## Questions, one by one
### 1. How much warning does a fixed alarm budget buy?
- **What was thought:** a model with many columns would buy clearly more hours than anything simple.
- **What was done:** scored every input at 0.1 false alarms per bed per day on sealed patients.
- **What turned out true:** everything gave 2.39 hours on hospital A and 2.41 on B. The clock alone gave 2.26 and 2.17. The gap between them is -0.27 to +0.48 on A and +0.00 to +0.47 on B.
- **Consequence:** warning hours must be reported beside a clock-only baseline.
- **Verdict:** CLOSED

### 2. How much can be had from test ordering alone?
- **What was thought:** ordering alone would reach at least half of everything.
- **What was done:** fitted a model with no measured value, then one with only 24 hour counts.
- **What turned out true:** 1.93 of 2.44 hours (79%). With 24 hour counts alone it was 0.98 hours, the same size as filled values (0.98).
- **Consequence:** much of the ordering-only score is stay length hiding in the hours-since columns.
- **Verdict:** SPLIT

### 3. Do blanks left in the values add warning?
- **What was thought:** they would, because a blank says nobody ordered the test.
- **What was done:** compared blanks left in with blanks filled by random real values.
- **What turned out true:** 1.38 hours with blanks left in, 0.98 with blanks filled. RIGHT needs at least 5% more. Carried to hospital B, the blanks-left-in model used only 0.021 of the 0.1 budget and gave 0.43 hours.
- **Consequence:** leaving blanks in buys hours at home and ties the model to local habits.
- **Verdict:** CLOSED

### 4. Does a threshold keep its budget in the other hospital?
- **What was thought:** it would miss by more than a quarter.
- **What was done:** carried thresholds from A to B and from B to A.
- **What turned out true:** Everything gets 0.094 false alarms per bed per day against a budget of 0.1 (-6%). The largest miss among all the fitted inputs is 95%. From B to A, everything used 0.178 false alarms per bed per day.
- **Consequence:** the threshold has to be checked again at every hospital.
- **Verdict:** SPLIT

### 5. Who gets no warning?
- **What was thought:** late onsets would be easier, early ones harder.
- **What was done:** split hospital B by onset time.
- **What turned out true:** everything and the clock gave 0.00 and 0.00 hours for onsets by hour 12 and from 13 to 48. Inputs without the clock gave a little (0.81 hours in the second group).
- **Consequence:** the headline average is carried by long stays.
- **Verdict:** CLOSED

## Guesses written before testing
| no. | guess | verdict | evidence |
|---|---|---|---|
| 1 | the clock carries information | right | Between ICU hour 13 and 120 the hourly onset risk varies by a factor of 22.2. |
| 2 | staff order more before onset | wrong | In the 12 hours before onset sepsis patients get 1.90 lab results per hour against 1.78 for others at the same ICU hour. |
| 3 | heart and breathing rate drift up before onset | right | HR: median change +1.6, up in 56% of patients; Resp: median change +0.5, up in 56% of patients. RIGHT needs a positive median and more than 55% of patients rising in both. |
| 4 | ordering a lactate test is a signal on its own | right | 12.9% against 5.8%. |
| 5 | ordering alone reaches half of the warning hours of everything | right | 1.93 of 2.44 hours (79%). |
| 6 | blanks left in buy extra warning | right | 1.38 hours with blanks left in, 0.98 with blanks filled. RIGHT needs at least 5% more. |
| 7 | a carried threshold misses the budget by more than a quarter in hospital B | wrong | Everything gets 0.094 false alarms per bed per day against a budget of 0.1 (-6%). The largest miss among all the fitted inputs is 95%. |
| 8 | ordering only travels worse than filled values | wrong | Ordering only keeps 92% of its hours, filled values keep 88%. |

## What this study cannot state
* That the sealed sets were looked at only once. I ran the final notebook more than once and added "ordering, counts only", "no clock inputs" and the random alarm baseline after the first look. Treat those three as follow-up checks.
* That any model sees sepsis before the doctors do. The label is built partly from their own orders (blood cultures and antibiotics).
* How a model would behave on a ward. These are old records, and staff who see alarms would order differently.
* Anything about a third hospital. Only two are public.
* That the filled values are free of ordering habits. They still change only when someone measures.
* That 0.1 false alarms, 8 quiet hours and a 12 hour window are the right choices. They are my assumptions, and notebook 02 shows the answer moves with them.
* Anything about patients whose label is on from their first hour. They are left out.

## How it is built
1. `notebooks/00_what_we_have` raw rows, columns, fill rates, two patient traces.
2. `notebooks/01_audit_and_eda` audit, who stays in, four guesses with computed verdicts (hospital A development patients only).
3. `notebooks/02_baselines_and_experiments` alarm policy, baselines, values against ordering, assumption checks, tuning.
4. `notebooks/03_final_exam_and_interpretation` sealed exams, ranges, reverse direction, calibration, subgroups, shuffling and SHAP, a counterfactual.

78 figures with takeaways are in `reports/`.

## Run it
```
pip install -r ../../requirements.txt lightgbm shap jupytext pyarrow
python get_data.py              # needs the Kaggle command line tool
./smoke.sh /some/scratch/folder # quick run on 1 patient in 10
python -m pytest -q tests
python build_report.py
```

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
