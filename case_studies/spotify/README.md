# Spotify Tracks: how popular will a track be, and which genre is it?

**Data source:** [Kaggle, maharshipandya/-spotify-tracks-dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

About 114,000 track rows from 114 genres (Spotify Tracks Dataset, one row per track and genre), each described by audio columns such as danceability, energy, loudness and speechiness. Two linked questions are answered from the same columns: **popularity** (a 0 to 100 score with a big spike at zero) and **genre** (114 classes that overlap a lot).

**Read first:** `reports/report.html` (every figure with its takeaway, click to zoom) or `reports/report.pdf`. The story is in four notebooks under `notebooks/` (run top to bottom).

## What is different about this study
1. **Duplicates and leakage come first.** The same song is listed under several genres and sometimes under several track ids, and one artist owns many tracks. A random split lets a model meet a song it has already seen. Every score here comes from holding out whole artists, and notebook 02 shows how far a random split overstates both tasks.
2. **Popularity is treated as a two-part problem.** The score is zero for a large group of tracks. A two-step model (is it above zero? then how high?) is compared with one plain regressor, with a bootstrap range on the difference.
3. **A map of how genres sound.** PCA and t-SNE maps, genre-to-genre distances, and hand-built genre families that are tested against the audio (shuffle test).
4. **A 114-class problem scored fairly.** Top-1, top-3, top-5, an any-label score (a song can truly belong to several genres), per-genre F1, and a family-first model against one flat model.
5. **An honest ceiling for popularity.** One figure splits the spread into what audio explains, what genre adds, and what stays unexplained.
6. **A feature-effect story** (danceability, energy, loudness, speechiness) told with partial dependence, ICE lines, SHAP and permutation importance, with the two ranking methods compared.

## Results in plain words
Exam = about 19% of rows, chosen by artist (3,504 artists the models never saw). Numbers come from `reports/results.json`. The typical miss is the average size of the mistake in popularity points; "share explained" is how much of the ups and downs of popularity the model captures (0 is no better than guessing the middle, 1 is perfect).

* **Popularity from audio alone is weak.** The audio-only tree misses by 16.0 points (95% range 15.4 to 16.7) against 17.1 for always guessing the median. It explains 7.9% of the spread (range 5.9% to 10.1%). The win over the median rule is real but small, and the two ranges nearly touch.
* **A simple rival beats the audio model, using a label.** Guessing each track's genre average misses by 12.6 points and explains 28.1%. It uses the genre label, which the audio model never sees, so it is only a reference point and could not run on new tracks. Adding genre to the tree gives 12.4 points and 30.2%, so genre carries most of what can be explained here.
* **The two-step model (zero or not, then how high) does not beat one plain tree.** Share explained differs by +0.0021 (range -0.0014 to +0.0056), which includes zero. The zero-or-not step alone has AUC 0.688 (0.5 is a coin flip). Its errors on true zeros (32.5 points) and non-zeros (13.8) match the plain tree. On the development folds the two-step model edged ahead, so notebook 02 chose it; the exam shows no clear difference between the two.
* **About 70% of popularity stays unexplained** even with audio and genre (69.8%). Artist fame, playlists and release timing are candidates and none of them is in the file.
* **The leakage check matters.** On random rows popularity share explained is 0.26 and genre accuracy 25.0%; with whole artists held out they fall to 0.06 and 13.3%.
* **Genre from audio is hard.** Over 114 genres the best model (flat boosted trees) gets the exact genre right for 20.7% of exam tracks (range 19.0% to 22.2%), the right genre is among its top 5 for 47.0%, and a blind guess scores 0.9% at top-1 and 4.4% at top-5. The nearest-average-sound rule gets 13.4%. Counting any listed genre as right lifts top-1 to 26.7%.
* **Family-first loses to flat.** The two-stage model (family, then genre) is 1.5 points worse on top-1 (range -2.1 to -0.8), so the extra structure did not help. It does train faster (4 s against 25 s).
* **Mix-ups follow sound.** Genres that sound alike get confused more often (rank correlation -0.31 between distance and mix-up rate). The most common single mix-up is techno called minimal-techno (38%). Best genre by F1 is sleep (0.63); several genres, blues among them, score 0.00.
* **What the models use.** For popularity, instrumentalness and then valence and acousticness lead, and permutation and SHAP agree (rank correlation 0.95). Over the 2nd to 98th percentile, danceability moves the average prediction +3.3 points, energy -2.5, loudness +1.9 and speechiness -1.7; loudness and energy overlap (Spearman 0.75), so credit is shared between them.
* **Hypotheses.** All 12 written before testing came out supported by their computed tests. Two verdicts deserve care: H3 rests on a weak rank correlation of 0.09 and the means are not steady (tracks listed under 5 or more genres average 19.2, those listed once 32.4), and H4 only says no audio column passes 0.2 (strongest is instrumentalness at -0.12).

## Run time
Full-data run on the Mac, seconds per notebook, read from the write times of the executed notebooks: 00 not separable (it includes the data load), 01 = 43, 02 = 145, 03 = 302. Notebooks 01, 02 and 03 run above the 60 second target; 03 is the slowest (SHAP, partial dependence for 114 genres and bootstrap redraws) and is the main speed-up candidate.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | read raw rows: balance by genre, repeated songs, artist concentration, placeholder zeros, the popularity spike |
| `notebooks/01_audit_and_eda` | logged cleaning, exam split and fairness check, 12 hypotheses with computed verdicts, genre geography |
| `notebooks/02_models_popularity_and_genre` | leakage gap, dumb rules, two-step against plain, ceiling ladder, ablations, tuning, learning curves, genre models |
| `notebooks/03_final_exam_and_interpretation` | exam, bootstrap ranges, residuals, calibration, ceiling, confusion neighbours, SHAP, permutation, partial dependence |
| `src/` | data cleaning and splits, genre families, features, models |
| `tests/test_smoke.py` | pipeline check on a small sample |
| `get_data.py` | gets the file (Kaggle input first, then a public parquet copy through curl) |
| `kaggle/` | runner for the full run (private Kaggle kernel) |
| `NOTES.md` | decisions, failures and their guards |

## Run it
`python get_data.py` then run the notebooks in order (`SPOTIFY_JOBS=4` uses 4 cores). A quick check on a 1-in-8 artist sample: `python get_data.py --sample` and `SPOTIFY_SAMPLE=1 python -m pytest -q tests`; with that variable set, notebooks write to `/tmp/spotify_smoke` and never touch `reports/`.

## Data and licence
Kaggle `maharshipandya/-spotify-tracks-dataset` (also on Hugging Face). The licence is ambiguous (Kaggle: ODbL for the database; Hugging Face: BSD), so the data is not committed here and only charts and numbers are published.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
