# Spotify Tracks: how popular will a track be, and which genre is it?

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
TODO after the full Kaggle run: fill from `reports/results.json` (keys starting with `EXAM`). No number is quoted here until it has been computed.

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
