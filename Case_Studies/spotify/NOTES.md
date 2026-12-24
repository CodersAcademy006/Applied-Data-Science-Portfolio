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
- The two-step model matches the plain tree (R2 difference +0.0021, range includes zero). The notebook picked the plain tree for the exam.
- Genre: flat boosted trees 20.7% top-1 and 47.0% top-5 on the exam, family-first 19.2% top-1; family-first minus flat is -0.015 (range -0.021 to -0.008).
- On the development folds 69 of 114 genres had F1 under 0.1; on the exam 28 genres score under 0.05.
- Popularity importance by permutation and SHAP agree at 0.95; for genre at 0.90.
- Same song under two ids: popularity correlates at 0.41 between the two ids, differing by 17.0 points on average. This is the noise floor for any popularity model on this file.

## What did not work
- The two-step (hurdle) idea gave no gain; at a 0.5 cut-off its zero step recognises 0% of true zeros on the exam.
- Family-first genre prediction scored below the flat model on both top-1 and top-5.
- Tuning moved popularity R2 by only 0.026 across 12 settings and genre accuracy by about 1 point across 4 settings.

## Figure problems and caption fixes
- Caption 13 (`mi_vs_correlation`) said the two scores rank columns "almost alike" while the rank agreement was 0.22. Fixed in the source: the wording is now computed from the agreement.
- Caption 58 (`error_zero_vs_nonzero`) said the two-step model "gives a different trade-off" while the errors were identical to one decimal. Fixed the same way.
- Code fixed, awaiting Kaggle rerun. In `13_mi_vs_correlation` the time_signature bar had no mutual information bar. Mutual information was computed for that column and came out as zero, which draws no bar. Each bar now has its number printed (0.000 for a zero), each panel is sorted by its own score, and the caption names any column with exactly zero. The same pass fixed legends sitting on bars in figures 35, 45, 49 and 63, a clipped axis label in figure 46, the missing label on the zero-distance pair in figure 24, and the legend over the curves in figure 81.
- `66_partial_dependence_four` and `77_genre_confidence_calibration` match their captions.
