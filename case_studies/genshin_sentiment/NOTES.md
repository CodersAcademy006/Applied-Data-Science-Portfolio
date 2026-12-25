# Notes: Genshin sentiment case study (issue #57)

## Decisions
* **Target:** the file's `sentiment` column. It is the output of a pretrained classifier (`result` holds the raw output, `score` its confidence). There is no star rating, so "predict the stars" cannot be answered; the study measures agreement with the machine label and uses typed star counts in the text as a small side check.
* **Exam:** the latest 20% of reviews by time (189 reviews, from 13 Mar 2024), opened once in notebook 03. Notebooks 00 to 02 only read earlier rows (755).
* **Validation:** 5-fold grouped by near-copy cluster (cosine 0.5 on TF-IDF), three shuffles, out-of-fold predictions. Only one near-copy pair exists, so grouped and random folds agree (80.5% against 80.1%).
* **Pick rule:** simplest candidate within one standard error of the best, fixed before the exam. It picked words plus 2-word phrases (C=1).
* **Word lists** (praise, complaint, negation, contrast, game-money, sarcasm cues) are in `src/data.py` and were written before modelling.
* **Language check:** English stop-word share against four hand-typed lists for Spanish, Indonesian, Portuguese and Tagalog. All 944 reviews come out English.
* **Embedding:** SVD of TF-IDF (200 dimensions), because no pretrained model can be downloaded.
* **Speed:** every notebook is under 60 seconds (02 about 40).

## What went wrong or surprised me
* The old README says there is a neutral class and about 85% accuracy. The file has two classes, and the old notebook's own output is 84% on 95 reviews (range 76% to 90%).
* The teacher's `score` is above 0.99 for 95% of rows, so it cannot rank which reviews are hard, but the rare doubtful cases (under 99%) are where my model is wrong 47% of the time.
* Style counts added to the words cost 5.3 points on practice data. Likely cause: the scaled counts dominate the sparse word weights at C=1. Not investigated further.
* The chosen model (phrases) won on practice data and lost to plain LR on the exam (-2.6 points, range -6.3 to +1.1). With 189 exam reviews this is inside the noise, but it shows the practice gain was partly luck of the draw.
* My hypothesis that the teacher follows the clause after the last "but" was wrong: scoring the halves, the opening matched the teacher more often (74% against 65%). The model was trained on whole reviews, so fragments are an awkward probe.
* Drift guess was wrong inside practice data (accuracy did not fall with a longer gap). The practice period spans about 70 days, so the largest gap is 29 days. The exam, which is later, is where the drop shows up.
* Only 59% of reviews that say "5 star" are labelled positive and 68% of star-mentioning reviews match the stated side overall. Many mentions are conditional or sit in a longer complaint.
* The 500-character ceiling means long complaints are cut, so the verdict at the end of a review is sometimes missing.

## Checks
* `python -m pytest -q tests`: 7 tests (file shape and label source, exam split is the latest slice, near-copy grouping, language guess, grouped CV beats chance, metric arithmetic, embedding length).
* `reports/environment.json` records the library versions of the last full run.
