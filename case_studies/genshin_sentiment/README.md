# Genshin Impact reviews: how well can words copy a sentiment label, and how fast does that go stale?

**Data source:** Public Google Play reviews, shipped in this repository (original collection page not recorded).

A case study on 944 English Google Play reviews of Genshin Impact (2 Jan to 27 Mar 2024, 147 to 500 characters each). It rebuilds the earlier Genshin notebook (the old Featured Projects folder was removed in the directory restructure). The question was how well review text predicts the star rating or sentiment, and what the errors look like (sarcasm, short reviews, language, game version).

**The first finding changes the question.** The file has no star rating. The column called `score` is the confidence of a pretrained sentiment model, and `sentiment` is that model's positive/negative answer (the `result` column holds its raw output and matches both in 100% of rows). So this study measures how well cheap text models copy a machine's label, and it uses the few reviews where players write their own star count as the only window onto real ratings.

**Data.** The review file already shipped in `source/`. `python get_data.py` copies it into `data/` (git-ignored) and checks its checksum. Nothing is downloaded. The file states no licence; the reviews are public Google Play posts.

## What is different here
Most Genshin notebooks clean the text, run TF-IDF, apply SMOTE, fit Naive Bayes on one random split and report one accuracy. This study builds around two other questions.
1. **How fast does a review model go stale?** Games change every few weeks. The sealed exam is the latest 20% of reviews (13 Mar onward), the practice data is everything earlier, and a separate test trains on windows that end further and further before a fixed test block, tracking accuracy and the share of unseen words. It also lists the words that rise and fade.
2. **What does the label really measure?** I mine the reviews where my word lists and the teacher disagree (praise-heavy but labelled negative, and the reverse), read them, and check the label against the star counts that some players type into the text.

The usual pieces (hand word rule, TF-IDF with Naive Bayes and logistic regression, class-imbalance fixes, calibration) are all here as the comparison.

## How this study is built
1. **00 What we have.** Raw rows, checking whether `score` is a star rating (it is not), class balance, length limits, timeline, versions, missing values, near-copies, the old project's claim with its real uncertainty.
2. **01 Audit and EDA.** Eight written guesses with computed verdicts (length, thumbs-up, trend, "but", style, game-money words, studio replies, sarcasm cues), the words and phrases that carry the label, and mixed praise-and-complaint reviews.
3. **02 Baselines and experiments.** Dumb answer, a 56-word hand rule, TF-IDF models, three validation schemes, a shuffled-label control, 15 one-change vectorizer tests, model families, character grams, a small embedding learned from the reviews (no model download is possible), imbalance fixes, learning curve, tuning grid, the drift-decay test, and a pick by a rule fixed before the exam.
4. **03 The exam and the errors.** The exam opened once, bootstrap ranges, calibration with a one-line fix, error rates by length, game version, time, teacher confidence, hand-list content, sarcasm cue, "but", negation, style and language, an error taxonomy, the worst mistakes, the mismatch sets, the stated-stars check, a clause test around "but", and three ways of asking which words the model reads.

## What to open
* `reports/report.html` and `reports/report.pdf`: all 80 figures with takeaways computed from the numbers.
* `notebooks/*.py` (jupytext sources; executed `.ipynb` copies sit next to them), `NOTES.md` (decisions, surprises, what went wrong), `tests/`.

## Results
All values come from `reports/results.json`. Accuracy means the share of reviews where the model matches the teacher's label. Ranges are 95% bootstrap ranges.

| Measure | Value |
|---|---|
| Practice data (755 reviews), grouped 5-fold, always positive / hand word rule / style counts only / TF-IDF + LR | 53.9% / 66.8% / 68.1% / 80.5% |
| Practice data, chosen model (words plus 2-word phrases) | 82.6% |
| Sealed exam (189 latest reviews), chosen model | 77.2% (range 71.4% to 83.1%) |
| Sealed exam, plain TF-IDF + LR | 79.9% |
| Exam AUC and macro F1 | 0.872 (0.812 to 0.917) and 0.767 |
| Exam recall for positive / negative reviews | 85% / 67% |
| Exam calibration error, as trained / after a one-line Platt fix | 0.164 / 0.055 |
| Train early, test late (60/40) against a random 60/40 split | 75.5% against 79.9% |
| Accuracy over 944 reviews (practice out-of-fold plus exam) | 81.6% |
| Reviews that mix praise and complaint words / with "but" / without "but" | 79.6% / 79.4% / 85.6% |
| Teacher under 90% sure / teacher 99.9%+ sure | model right 44% / 78% |
| Model answering only its most confident half | 91.5% |
| Reviews that type 1, 2, 4 or 5 stars (103) where the label matches the stated side | 68% |
| Praise-heavy reviews labelled negative / complaint-heavy reviews labelled positive | 59 (17%) / 40 (20%) |

## What the errors look like
* **Short reviews are not the hard ones.** The file holds no review under 147 characters; the shortest quarter scores 82.8% and the longest 80.8%.
* **Mixed reviews are somewhat harder** (79.6% against 81.6% overall), and reviews with a "but" more so (79.4% against 85.6% without). The hardest group is the one with no word from either hand list (76.4%).
* **The sarcasm cue list does not mark harder reviews** (83.6% with a cue against 81.4% without). The list is crude, and there are no human sarcasm labels, so this says little about real sarcasm.
* **Language:** all 944 reviews pass an English stop-word check, so no claim about other languages is possible from this file.
* **Game version and time:** the exam (mostly version 4.5.0) is 5.4 points below practice accuracy, and only 3.1% of exam resamples reach the practice figure. Inside the practice data, though, the drift test finds no clean decay (the gap range is only 29 days and the unseen-word share barely moves, 5.7% to 6.0%).
* **The teacher's doubt marks arguable labels:** when it is under 99% sure, the model is wrong 47% of the time against 16% otherwise.
* **Mismatch sets** are almost all reviews with a "but": warm praise followed by a complaint that decides the label, or a complaint inside an otherwise happy review. The model gets 53% of the first set right.

## Assumptions to keep in mind
* The target is the teacher model's label, so every number here measures agreement with a machine, and says nothing about what a player felt.
* The star check uses 116 reviews that mention a star count; they are self-selected, and some mentions are conditional.
* Praise, complaint, negation, game-money and sarcasm word lists are hand-written (`src/data.py`) before any model was fitted.
* The exam holds 189 reviews, so its range is wide (about 12 points). The chosen model beats plain LR on practice data (+2.4 points, range +1.1 to +3.9) and loses to it on the exam (-2.6 points, range -6.3 to +1.1): the practice gain did not carry over.

## Caveats
* The "embedding" is an SVD of the review TF-IDF table (200 dimensions, 80.2% on practice data). No pretrained embedding was used because nothing may be downloaded here.
* The 15 style counts added to the words lowered practice accuracy by 5.3 points; I did not try a gentler weighting.
* The model's probabilities are under-confident (61% sure on average, right 77% on the exam) until recalibrated.

## Run it
```
pip install -r ../../requirements.txt scikit-learn jupytext
python get_data.py
python -m pytest -q tests
# run notebooks/00 to 03 in order (jupytext --to ipynb, then nbconvert --execute), then
python build_report.py
```
Each notebook finishes in under 60 seconds on a laptop CPU (the longest, notebook 02, takes about 40).

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
