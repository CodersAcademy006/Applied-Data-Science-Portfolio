# Notes: Amazon Fine Food Reviews

Plain notes from the full Kaggle run. Numbers come from `reports/results.json` and the figure captions.

## Findings
* 8 of my 9 guesses written before testing were right. The wrong one: all copies of one review carry the same star rating (true for 99.87% of repeated reviews, which is under my 99.9% bar).
* Skew: 63.9% of reviews are 5 stars. Saying "positive" every time is right 84.4% of the time on the cleaned file and 81.4% on the final exam, so every model is judged against that line.
* On the exam (29,145 reviews, last 12 months, new users only) tf-idf logistic regression wins: 93.2% accuracy (92.9 to 93.4) against 90.0% (89.7 to 90.3) for naive Bayes and for character-level logistic regression, which tie for second. It beats every simple rival, including the hand word list (85.2%). The ranges do not overlap.
* A cutoff chosen on dev (0.825) finds more negative reviews (90% against 73%) but wrongly flags 8.0% of positive ones; F1 on negatives does not change (79.89% and 79.88%).
* Isotonic recalibration did not help (error 1.61 points raw, 2.14 after). Scores near 0.47 are right about 37% of the time, so the middle of the curve is too confident.
* Keeping repeat copies in a random split gives 97.9% AUC against 96.5% for the by-user cut, a 1.4 point gap. The strict cut (time plus new users) did not score lowest, so that guess failed on AUC.
* Time: AUC stays between 92.7% and 93.2% from 2008 to 2011 (92.7% first year, 92.8% last). Accuracy falls from 91.3% to 87.9%, but the always-positive line falls faster, so the lead over it grows (+2.5 to +4.3 points).
* Training window (test year 2011, 5,072 reviews per window): oldest years 92.8% AUC, latest year 93.6%. Recent data helps a little at equal size; the gap is bigger than twice the wobble (0.29).
* Dev against exam: the exam scored 0.6 AUC points higher than dev for the word models and 1.5 points higher for boosted trees, so my guess that word models lose more was not confirmed.
* Task B: age plus length explains 5.5% on the exam, hand features plus age plus stars 34.0% (range 32.0 to 35.4). Stars carry part of that gain. The length link stays after removing age (+0.17 to +0.18); other causes are open.
* SHAP and permutation importance agree at +0.61 on the boosted trees; both put `pos_minus_neg` first.

## Claims removed or softened after looking at the figures
* The word "strictest" split. The label meant the lowest-scoring cut, which is the by-user cut; the strict cut scored higher. Captions and results now say "lowest-scoring".
* The helpfulness "confound" wording. Only age was removed; stars and other things are still open.
* The sentence that a random split can share texts across users even after removing copies: only 27 texts are shared across users.
* The training-window caption claimed old and recent data do about as well; that figure had 6 reviews per window (AUC near 50%) and said nothing. After the fix (at least 3,000 reviews per window) recent data scores higher.
* The "AUC drop" caption on dev versus exam used a negative drop without saying the exam scored higher.

## Speed
Kaggle seconds from `status.json` (full run, 1,695 s in all): notebook 00 took 92.5 s, 01 took 74.5 s, 02 took 1,010.2 s, 03 took 267.5 s. None reaches the 60 second target. Notebook 02 is the worst: it holds the seven-model ladder with 3-fold CV, five tuning grids, a learning curve, the drift runs and the Task B folds on a 53,373-row dev sample, and it got slower than the first run (787 s) because of the training-window fits. Notebook 00 and 01 are slow for what they do (text cleaning and the audit over 568,454 rows). I did not time each part. Speed-up candidates: split 02 in two, cut folds and grid sizes, cache the tf-idf matrices between grids, and cache the cleaned table so 00 and 01 do not repeat the cleaning.

## Kaggle failures and guards
* A single-class training slice crashed logistic regression (the earliest years hold only a handful of reviews). It now gets a constant stand-in that predicts the one class it saw (commit d7ee009).
* The training-window figure now requires at least 3,000 reviews per window and is skipped when two separate windows cannot be found. The rerun passed with 5,072 per window.

## Figure review of the rerun
Checked and fixed in the rerun: 26 (split gaps), 38 (whole-year ticks), 39 (training window, real numbers now), 45 (names wrap), 57 (SHAP), 61 (partial dependence), 64 (summary).
Small layout and wording fixes made in the notebook source after the rerun, awaiting the next run (the saved PNGs and captions still show the old version):
* Figure 26: legend sat far below the plot; moved closer.
* Figure 39: bar label read "(2010-2010)"; now "(2010)".
* Figure 45: caption wording was muddled ("a positive number below"); rewritten to say dev minus exam and which way it points.
* Figure 59: labels flip_phrases, neg_words and has_but overlapped; only the top 3 points are labelled now.
* Figure 64: caption grammar ("and the keeping repeat copies"); fixed.
Still open, minor: figure 29 "baseline" text touches the bottom axis; figure 52 cuts a long snippet at the right edge (snippets are cut on purpose).
Captions for the rerun figures come from the code, not from hand edits.
