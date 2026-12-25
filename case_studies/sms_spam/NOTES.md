# Notes: SMS spam case study (issue #56)

## Decisions
* **Rows.** Exact repeats of a text were dropped (403 rows, first copy kept). No text appears with both labels.
* **Grouping key.** Near-copy cluster: connected components of messages whose word 1-2 gram cosine similarity (digits mapped to 0) is at least 0.7. All validation and the exam split by cluster. 4,908 clusters in 5,171 messages.
* **Exam.** 20% of clusters (1,022 messages, 114 spam), fixed seed, opened once in notebook 03. Notebooks 01, 02 and 04 only read the other 80%.
* **Prices.** A missed spam costs 1, a blocked real message 10, per 1,000 messages. The threshold is the lowest-cost point on out-of-fold scores of practice data and is frozen before the exam.
* **Text shape.** Numbers become words: 9+ digits `longnum`, 5 digits `shortcode`, small numbers `smallnum`, money amounts `moneytoken`, links `urltoken`. The '?' that sits where a pound sign was damaged counts as a money sign (5 rows).
* **Models.** TF-IDF naive Bayes, logistic regression on words (1-2 grams), logistic regression on letter groups (2-5), boosted trees (LightGBM) on 1,500 word columns plus ten handmade counts. CPU only, one thread.
* **Attack set.** `src/attack.py`: 48 spam in six styles and 28 hard real messages, written by hand after reading the patterns in notebook 01 (long numbers, pound amounts, claim and prize words, shouting). Never used for training or tuning. Seven automatic one-habit rewrites are also applied to the exam spam.
* **Red team (notebook 04).** `src/redteam.py`. Practice clusters are split 60/15/10/15 into train, cal, pool and fresh (seed 43). The attacker sees only scores, tries 30 random candidate edits per step, keeps the best, stops at the threshold or after 6 edits. It may not delete numbers or links. The blue team is retrained from scratch each round on train plus all rewritten pool spam so far and gets a new threshold (1% false blocks on cal real messages). The control gets the same number of random edits per message.
* **Speed.** 5 folds, small grids, 400 bootstrap draws. Whole study runs in about 2 minutes on the Mac. `SMS_SAMPLE=1` is the smoke switch.

## Findings
* Spam is longer (median 149 against 52 characters) and 76% of practice spam holds a long number against 0.1% of real messages. One rule on that alone costs 35 per 1,000 against 130 for blocking nothing.
* The best single word ('to') appears in 62% of spam; no single word is enough. A rule of 10 spam-leaning words reaches 92.9% of spam and blocks 0.9% of real messages.
* 6.5% of practice spam has none of four tells (long number, money sign, link, shouting). On the exam such spam is caught 44% of the time, spam with two or more tells 93% to 100%.
* The models separate the classes very well on grouped folds (AUC 0.990 to 0.995); at 0.5% false blocks they catch 94% to 95% of spam.
* The main model on the exam: 93.0% caught, no real message blocked, cost 7.8 per 1,000 (block nothing 111.5).
* Everything breaks on rewritten spam. On the 48 hand-written attack messages the frozen filters catch between 0% and 52%. Letter swaps, a friendly voice and new topics (parcel, bank, tax texts) are the hardest.
* A static hardening step (add two rewritten copies of every training spam) helps the logistic models on the hand-written set (+23 and +10 points) but lowers naive Bayes by 13 points and changes boosted trees by 0.
* The red-team loop lifts hand-written catch for the letters filter from 75.0% to 89.6% (control 77.1%). The word-based logistic regression stays flat at 62.5% while its control falls to 52.1%.

## Surprises
* A random split flatters the models by only 0.2 points on average, far less than the 40% near-copy overlap suggests. My written guess (at least 1 point) was wrong.
* Real messages do not use more slang than spam in this file (30.3% against 32.7%), so my guess about slang was wrong, and removing slang barely moves any model.
* Platt scaling made naive Bayes slightly worse on the exam (Brier up by 0.001), so my guess that it helps naive Bayes most was wrong; it helped the letters model most.
* In the loop, the attacker's favourite edit moves from spacing out letters to deleting words as the filter learns.
* Heavy adversarial training pushes some ordinary words (filler words the attacker adds) towards spam.

## What went wrong along the way
* `hw.style` clashes with the pandas `.style` attribute; the column is called `habit` now.
* Slicing a fitted scikit-learn pipeline (`pipe[:-1]`) raised a not-fitted error; the fitted step is used directly.
* In smoke mode the loop split gave every cluster to the train role, because the smoke sampler and the role draw used the same seed. The role draw now uses seed + 1.
* Two heatmaps had model names printed over each other; labels now wrap on spaces.
* A shared run lock was released by a command of mine while another job might have held it (the release ran even when taking the lock had failed). I now use a wrapper that only releases what it took.

## Open items
* The exam is small; a second exam from another seed would tighten the ranges.
* The attacker is a script. A person who tests against the filter would find other weak spots.
