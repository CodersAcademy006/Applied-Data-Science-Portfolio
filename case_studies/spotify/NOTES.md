# Spotify Tracks: working notes

## Decisions (each also commented on issue #26)
- Group = first artist, lower case. Exam = artists whose name hashes (crc32) to 0 mod 5, about 20% of artists. Nothing before notebook 03 reads exam popularity or genre labels (tests/test_smoke.py checks the notebook source for that).
- Popularity is modelled once per track id (copies averaged). Genre keeps every row because one song under two genres has two valid labels; the any-label score accounts for it.
- tempo 0 and time_signature 0 become unknown values; very short and very long tracks stay (they are real: sleep tracks, mixes).
- n_genres (how many genres a track is listed under) correlates with popularity but comes from the sampling design, so it is never a feature.
- Genre families are hand-written in `src/families.py` and tested with a label-shuffle test in notebook 01.
- UMAP is not installed in the repo venv; t-SNE on a sample plays that role.

## Failures and guards
- 114-class LightGBM with learning rate 0.12 diverged (accuracy below blind guessing). Guard: small leaves, learning rate 0.1, lambda 10, 63 bins in `models.gclf`; notebook 02 prints the flat score next to the rules so a collapse is visible.
- A 114-bar figure at 8 x 17 inches made reportlab raise LayoutError in the PDF. Guard: no figure taller than about 1.4 times its width; the per-genre F1 chart uses two columns.
- Matplotlib 3.11 renamed the `labels` argument of `boxplot`. Guard: set tick labels after plotting.
- Caption claims written as fixed strings (for example 'the curve is still rising') were replaced with conditions computed from the numbers.
- Categories for the genre and family columns are fixed lists in `features.py` so exam and dev tables match.

## Findings (all from `reports/results.json`)
- Audio-only popularity models barely beat the median rule on unseen artists (16.0 against 17.1 points typical miss, 7.9% explained). Genre adds most of the explainable part (30.2% with genre).
- On the exam the two-step model matches the plain tree (R2 difference +0.0021, range includes zero). On the development folds the two-step model scored slightly higher, so notebook 02 recorded it as the chosen popularity model.
- Genre: flat boosted trees 20.7% top-1 and 47.0% top-5 on the exam, family-first 19.2% top-1; family-first minus flat is -0.015 (range -0.021 to -0.008).
- On the development folds 70 of 114 genres had F1 under 0.1; on the exam 28 genres score under 0.05.
- Popularity importance by permutation and SHAP agree at 0.95; for genre at 0.90.
- Same song under two ids: popularity correlates at 0.41 between the two ids, differing by 17.0 points on average. This is the noise floor for any popularity model on this file.

## What did not work
- The two-step (hurdle) idea gave no clear gain on the exam; at a 0.5 cut-off its zero step recognises 0% of true zeros on the exam.
- Family-first genre prediction scored below the flat model on both top-1 and top-5.
- Tuning moved popularity R2 by only 0.032 across 12 settings and genre accuracy by about 0.8 points across 4 settings.

## Run times (full data, Mac)
Seconds per notebook from the write times of the executed notebooks: 00 not separable, 01 = 43, 02 = 145, 03 = 302. Speed-up candidate: notebook 03 (SHAP, partial dependence for 114 genres, bootstrap redraws), then 02.

## Figure problems and caption fixes
- The figures that had layout problems (13, 24, 35, 45, 46, 49, 63, 81) now read cleanly. `66_partial_dependence_four` and `77_genre_confidence_calibration` match their captions.
- `13_mi_vs_correlation`: the time_signature bar shows mutual information of exactly 0.000, which is odd because its rank correlation is 0.046. Cause: the estimator treated whole-number columns (explicit, mode, key, time_signature) as smooth, and ties make it report zero. Fixed in notebook 01 (those four columns are now declared discrete) and checked in the local rerun: time_signature now reads 0.004 and mode reads 0.000. While checking I found the caption named the wrong column as the largest (it read the smallest bar); fixed, and it now says acousticness at 0.064 with no column far above the rest.
- Several development-fold sentences flipped between the first run and this run and are now computed from the new numbers: the learning curve for popularity has flattened (was "still rising"), the two-step model leads on the development folds, and the best and worst genres by F1 changed names (the zero-score genres are a tie, so the one named "worst" is arbitrary).
