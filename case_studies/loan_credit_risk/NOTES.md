# Loan and credit risk: working notes

Plain notes in the order I found things. The notebooks hold the evidence; this is the short version. All numbers come from `reports/results.json`.

## What the raw file looked like (notebook 00)
- 32,581 rows, 12 columns, 21.9% defaulted (after cleaning). No ids and no dates.
- Empty cells: interest rate 9.6% of rows, employment length 2.7%.
- 165 exact duplicate rows, 5 rows with age above 100 (max 144), 2 rows with more than 60 years in the current job (max 123).
- `loan_percent_income` matches amount / income to within 0.005 in 97.2% of rows, so it adds no new information.
- The look-alike file defaults 14.2% of the time (real: 21.8%), and 212 of its rows match a real row on seven key columns.
- The old notebook's style of score (accuracy of a random forest) is 95.0% on look-alike rows while "always repays" is already 85.8%.

## Cleaning and the exam (notebook 01)
- Three rules removed 172 rows. 6,482 rows were locked as the exam, with the same default rate as the practice rows (21.87% against 21.88%).
- I did not fill gaps in the table. Notebook 02 compares ways of handling them.

## Guesses against data
- 11 of 12 held. **Wrong: H4**, age 20 to 24 versus 40 and over differs by 1.8 points, below the 3 I wrote down.
- H12 (education and venture are the two safest intents) was written after I had seen headline rates by category once while planning, so it is a weaker test than the others. Noted in the notebook.
- Grade explains 90% of the interest rate variance. The rate still adds a little: inside a grade, dearer-priced loans default more in 5 of 7 grades.
- No applicant with a default on file holds grade A or B, so the raw lift of that flag (1.99 times) is carried by the grade.
- Missing interest rate: default 20.7% against 22.0%, close to random. Missing job length: 33.0% against 21.6%, a clear difference.

## The sharp rules in the file (found while exploring; none of my twelve guesses)
- Every renter or "OTHER" applicant with loan percent income above 0.30 defaulted (1,883 practice rows, 33% of all defaults). Just below 0.30 renters default about 28%.
- Applicants under 20,000 a year default 81% (822 rows); inside that group a loan burden above 0.15 pushes default very high.
- Real lending data rarely behaves this way, so these may be rules built into how the file was made. Notebook 02 and 03 report skill with and without the first rule's rows.
- No single decision tree up to 10 yes/no questions in a row comes within 0.01 AUC of the boosted model (depth 10 gets 0.918 against 0.944); depth 4 gets 0.876, about the same as logistic regression.

## Experiments in notebook 02 (5 folds, noise floor 0.0027)
- Best simple rule: grade table plus the renter rule (AUC 0.845). Grade table alone 0.720.
- Boosted trees 0.944 against logistic regression 0.869; tuned boosted 0.947.
- Removing grade and rate costs 0.046 AUC (boosted); the model without the lender's columns still gets 0.898.
- Missing-value handling made almost no difference (0.0006). Log income beat raw income by 0.0043 in logistic regression. Engineered columns changed the boosted model by -0.0025, about the size of the noise.
- Balanced class weights left AUC unchanged and wrecked calibration (ECE 0.010 to 0.103). Monotone constraints cost 0.016 AUC.
- Look-alike rows: a model trained only on them scores 0.934 on real practice rows; adding them to real training changed the average by +0.0017 (inside noise).
- Dirty rows: leaving duplicates and impossible values in moved the AUC by +0.0008 (inside noise). The duplicates are a small share of rows (0.5%), so the inflation is small here. Nine incomes of 1 million or more exist; removing them changes nothing measurable.

## Money (all assumptions)
- 3 years of interest on repaid loans, 60% of the amount lost on default. Cut-off 0.40 chosen on practice out-of-fold scores. Best cut-off over a 5 by 5 grid of the two costs runs from 0.13 to 0.66. A per-loan break-even rule earns about the same as one cut-off.
- Only approved loans are in the file, so profit describes a lender that used the old approval rule.

## Conformal "I do not know" option
- Class-by-class split conformal on practice out-of-fold scores. Coverage held on half-splits of the practice rows (90.0% and 89.9% at alpha 0.10) and on the exam (81.7% and 83.9% at alpha 0.18).
- First attempt: choosing alpha purely on profit gave 0.30, then 0.02, with 28% to 45% of applicants referred. That is a lot of reviewer time and a weak coverage promise, so I capped alpha at 0.2 and the desk at 10% of applications before looking at the exam.
- With the cap the referral option loses money on the exam under the assumed reviewer (80% right, fee 150). It pays from a 20% desk. This depends on two guesses.
- "Refer: neither fits" (empty set) is most of the referrals. These are scores in a middle band (0.12 to 0.20) that look unusual for both outcomes; the plain cut-off approves them.
- Referral is concentrated in renters and mortgage holders (about 11%) and almost absent for owners (0.6%). Inside grade bands the renter-minus-owner gap is about the same as overall, so grade does not explain it.

## Groups (description only)
- Model approval: owners 92.7%, mortgage 92.9%, renters 73.2%. Age bands 81.6% to 84.8%.
- Inside grade bands the owner-renter approval gap is larger (27 points) than overall (19), so the grade does not explain it away.
- Dropping age and home columns cut the largest home gap to 11.4 points and AUC to 0.929, and the other columns still rebuild the group (renter 0.73, under 25 0.92). Hiding credit history length too brings "under 25" down to 0.73.
- A what-if that forces equal approval across home groups costs 15.9% of profit and needs cut-offs from 0.01 to 0.98.
- AUC inside the owner group is 0.9999 on only 42 defaulters, so it is fragile.

## What went wrong along the way
- The `hist` column name clashed with the pandas `.hist` method, so `d.hist` returned a method. Fixed by using `d["hist"]` everywhere.
- A first caption claimed renters beat owners "at every loan burden" on tiny cells (some with 13 rows). I added a minimum group size and made the claim computed.
- A caption said the richest applicants "borrow no more than the rest" when they borrow more. Fixed to computed text.
- Reading captions after the run caught two hard-coded claims (similar AUC across groups, grade explaining the referral gap) that the numbers contradicted. Both are computed now.

## Checks not run
- No test on a second machine or on Kaggle. No independent re-derivation of the conformal guarantee beyond the coverage checks above. No time-based test (no dates in the file).
