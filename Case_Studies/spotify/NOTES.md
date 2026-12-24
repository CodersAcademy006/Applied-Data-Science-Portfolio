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
