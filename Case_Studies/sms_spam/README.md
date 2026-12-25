# SMS spam: how much junk can a filter catch without blocking real messages?

**Data source:** [UCI, SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

A case study on the UCI SMS Spam Collection: 5,574 text messages (747 spam, 4,827 real), reduced to 5,171 after dropping exact repeats. A filter has to decide for each message: deliver it, or block it as spam. Blocking a real message (a bank code, a lift from a friend) is worse than letting one spam through, so the study prices the two mistakes and builds everything around that price.

**Data.** UCI Machine Learning Repository, dataset 228 (Almeida, Gomez Hidalgo and Yamakami, 2011), CC BY 4.0, 0.5 MB. `python get_data.py` puts it in `data/` (git-ignored).

## What is different here
The usual notebook for this file trains a filter once on a random split and reports about 98% accuracy. This study does four things that notebook skips.
1. **A red team versus blue team loop** (notebook 04, the main idea). A scripted attacker rewrites spam with greedy word swaps, spelling tricks, spacing and filler words until the filter lets it through. The filter is retrained on those rewrites and the attacker goes again, for 5 rounds. Attack success, false blocks and clean catch rate are tracked per round, next to a control filter that is retrained on the same number of random edits. This is a loop with feedback, which a one-off "what if the spam changes" test cannot show.
2. **Near copies are grouped before splitting.** Spammers reuse templates; about 40% of spam test messages in a random split have a near copy in training.
3. **The two mistakes carry a price** (a blocked real message costs 10 missed spam, an assumption), and the threshold comes from the cost curve.
4. **An attack set written by hand** from the data's own patterns (48 spam in six styles and 28 hard real messages), never used for training or tuning.

## How this study is built
1. **00 The inbox.** Raw rows, class balance, where the messages came from, lengths, encoding damage, exact repeats.
2. **01 Near copies and tells.** Clusters of near copies, how much a random split lets a model peek, written guesses about spam habits with computed verdicts, one-line rules, first words.
3. **02 The cost of being wrong.** Price the dumb answers, grouped cross-validation, four models (naive Bayes, logistic regression on words, logistic regression on letter groups, small boosted trees), cost curves, other spam shares, ablations, slang reliance, learning curve, small tuning grids, a tiny model, speed and size.
4. **03 The exam and the hand-written attack set.** The sealed 20% of clusters is opened once. Cluster-level bootstrap ranges, calibration, weak spots, attack set, one round of hardening, and two ways of reading what each model leans on (learned weights, and deleting a word and watching the score).
5. **04 Red team against blue team.** The loop described above.

## What to open
* `reports/report.html` and `reports/report.pdf`: every figure with its takeaway, built from computed numbers (80 figures).
* `notebooks/*.py`: jupytext sources of the five notebooks (executed copies are committed as `.ipynb` next to them).
* `NOTES.md`: assumptions, findings and what went wrong.

## Headline numbers
All values come from `reports/results.json` (full local run). A missed spam costs 1 and a blocked real message 10, per 1,000 messages. These prices are assumptions. The main model is logistic regression on letter groups (lowest practice cost).

| Measure | Value |
|---|---|
| Practice cost per 1,000: block nothing / block everything / one rule (has a long number) | 130 / 8,701 / 35 |
| Practice cost of the four models | naive Bayes 17.1, logistic regression 23.6, letter groups 16.9, boosted trees 23.1 |
| Spam caught at 0.5% false blocks (practice, grouped folds), best model | 95.4% |
| Sealed exam (1,022 messages, 114 spam), main model: spam caught / real blocked / cost per 1,000 | 93.0% / 0.0% (0 of 908) / 7.8 |
| Exam cost, block nothing | 111.5 |
| Exam bootstrap 95% range, main model: catch / cost | 87.7% to 97.7% / 2.0 to 13.6 |
| Hand-written attack spam caught at the frozen thresholds (naive Bayes / logistic / letters / boosted) | 52% / 17% / 40% / 0% |
| Red-team loop, letters model, fresh spam that gets through after attack: round 0 to round 5 | 19.8% to 10.4% (random-edit control 12.5%) |
| Red-team loop, hand-written attack spam caught: round 0 to round 5 | 75.0% to 89.6% (random-edit control 77.1%) |
| Red-team loop, real messages blocked on 28 hard hand-written real messages: round 0 to round 5 | 9 to 10 of 28 (control 8 of 28) |

## Assumptions to keep in mind
* A missed spam costs 1 and a blocked real message costs 10. Part 2 shows other prices (1 to 100).
* Near copies are messages with word-count cosine similarity of 0.7 or more. Another link would move a few messages across the exam boundary.
* The attacker may use eight edit kinds and 6 edits per message, and may not delete phone numbers, short codes or links. Whether a human reader still understands every rewrite is an assumption.
* The loop sets the threshold each round so that real practice messages are blocked about 1% of the time; the frozen thresholds in part 3 come from the 10-to-1 cost curve instead, so the two parts quote different false-block levels.

## Caveats
* The random split flatters the models much less than I expected: the grouped catch rate is only 0.2 points lower than the random one, even though about 40% of spam test messages have a near copy in training. Exact repeats were already removed, and the remaining near copies add little.
* The red-team loop helps only a little on fresh attacked spam (19.8% to 10.4%, against 12.5% for random edits), and it raises blocked real messages on the 28 hard hand-written real messages from 9 to 10, while the control filter falls to 8. Where it helps clearly is on wording the attacker never tried: hand-written attack spam caught rises from 75.0% to 89.6%, against 77.1% for the control. With 48 messages one message is 2 points, so read the gap of 12.5 points as a direction.
* Three of the ten words that gained most weight in the word-based filter contain a filler word that the attacker added to spam. The filter learned to read some ordinary words as spam words, so heavy adversarial training has a side effect on real chat.
* Every filter loses badly on the hand-written set (logistic regression 17%, letter groups 40%, boosted trees 0%, naive Bayes 52% caught). The data is from about 2004 to 2012; modern parcel and bank texts ('new topics') were caught 0% to 25% of the time.
* The exam is small (114 spam), so ranges are wide; the paired bootstrap ranks the letters model above logistic regression and boosted trees but not above naive Bayes.
* Slang is not a shortcut here: removing 20 slang words changes the catch rate by at most 1.5 points.

## Run it
```
pip install -r ../../requirements.txt lightgbm jupytext
python get_data.py
SMS_SAMPLE=1 python -m pytest -q tests     # small checks on a 30% sample
```
Each notebook is a jupytext percent file; `SMS_SAMPLE=1` shrinks everything to about 30% of the clusters and writes outputs to /tmp/sms_smoke. `python build_report.py` builds the HTML and PDF.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
