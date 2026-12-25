# %% [markdown]
# # Spotify Tracks, part 0: what is actually in this file?
#
# **Two linked questions.**
# 1. *How popular will a track be?* Popularity is a score from 0 to 100 that Spotify gives each track.
# 2. *Which genre does a track belong to?* There are more than a hundred genres, so a model has to choose between many close neighbours.
#
# Both are answered from the same thing: numbers that describe how a track sounds (danceability, energy, loudness and so on).
#
# **Why start by just reading rows.** Charts and models hide odd rows. Reading real rows first means every later rule has a reason I can point to. I write what I notice as **Note** lines.
#
# **Words used here**
# * **Track**: one song. The same song can show up several times in the file (see section 3).
# * **Artist group**: the first artist named on a track. A big part of this study is about keeping an artist's tracks on one side of every split.
# * **Popularity**: a 0 to 100 score Spotify computes from recent plays. It is a snapshot, so it changes with time.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import load_raw, audit, SMOKE, RAW, REPORT_DIR
pd.set_option("display.width", 170, "display.max_columns", 40, "display.max_colwidth", 38)
rep = Report(REPORT_DIR)
print("smoke sample" if SMOKE else "full data", "| reading", RAW.name)
raw = load_raw()
print(raw.shape)
raw.drop(columns=["group", "track_key", "duration_min"]).head(8)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows tell me what one row means and whether anything is already strange.

# %%
raw.dtypes.to_frame("type").join(raw.isna().sum().rename("empty cells")).T

# %%
raw.drop(columns=["group", "track_key", "duration_min"]).sample(10, random_state=3)

# %% [markdown]
# **Note 1.** One row is one track listed under one genre. Text columns: artists (several names joined by `;`), album, title, genre. Number columns: popularity, duration in milliseconds, and the audio descriptors. I drop the unnamed counter column that came with the file.
#
# **Note 2.** I add three helper columns: `group` (first artist, lower case), `track_key` (title plus first artist, used to spot the same song under different ids) and `duration_min`.
#
# **Note 3.** The audio descriptors are scaled 0 to 1, except loudness (decibels, always negative), tempo (beats per minute) and key (0 to 11).

# %% [markdown]
# ## 2. Is the file balanced by genre?
# **Why check:** if every genre has the same number of rows, the file was sampled per genre. Then the share of a genre in the file says nothing about how common it is on Spotify, and the plain "always guess the biggest genre" rule would be a pure coin toss.

# %%
per_genre = raw.groupby("track_genre").size()
equal = per_genre.min() == per_genre.max()
print(f"{raw.track_genre.nunique()} genres, rows per genre: min {per_genre.min()}, max {per_genre.max()}")
fig, ax = plt.subplots(figsize=(11, 3.4))
per_genre.sort_values().plot.bar(ax=ax, width=.9, color="#4c78a8")
ax.set_xticks([]); ax.set_ylabel("rows"); ax.set_title("Rows per genre"); ax.set_ylim(0, per_genre.max() * 1.15)
chance = 1 / raw.track_genre.nunique()
msg = (f"Every one of the {raw.track_genre.nunique()} genres has exactly {per_genre.min():,} rows, so the file was sampled genre by genre. Guessing blindly scores {chance:.1%}; that is the floor every genre model has to beat."
       if equal else f"The {raw.track_genre.nunique()} genres have between {per_genre.min():,} and {per_genre.max():,} rows (a small test sample, the full file is balanced). Guessing blindly scores about {chance:.1%}.")
rep.fig(fig, "rows_per_genre", msg, "1. What is in the file")
rep.result("genres", int(raw.track_genre.nunique())); rep.result("blind guess accuracy for genre", chance)

# %% [markdown]
# **Note 4.** Equal sizes mean the sample is built per genre. Genre results measure how well genres are told apart; they say nothing about how many songs each genre has.

# %% [markdown]
# ## 3. The same song, many rows
# **Why check:** a song can be listed under several genres, and a re-release can have a new track id with the same title. If copies of one song end up on both sides of a train/test split, the model is graded on songs it has already seen.

# %%
n_gen = raw.groupby("track_id").track_genre.nunique()
copies = raw.groupby("track_key").track_id.nunique()
share_multi = (n_gen > 1).mean()
share_rows_dup = 1 - raw.track_id.nunique() / len(raw)
print(f"distinct track ids: {raw.track_id.nunique():,} of {len(raw):,} rows")
print(f"track ids listed under 2+ genres: {(n_gen>1).mean():.1%}; titles that exist under 2+ different track ids: {(copies>1).mean():.1%}")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
n_gen.clip(upper=8).value_counts().sort_index().plot.bar(ax=axes[0], color="#4c78a8")
axes[0].set_xlabel("genres a track id is listed under (8 = 8 or more)"); axes[0].set_ylabel("track ids"); axes[0].set_title("One song, several genres")
copies.clip(upper=6).value_counts().sort_index().plot.bar(ax=axes[1], color="#f58518")
axes[1].set_xlabel("track ids sharing one title and main artist (6 = 6 or more)"); axes[1].set_ylabel("title + artist pairs"); axes[1].set_title("One title, several ids")
rep.fig(fig, "same_song_many_rows", f"{share_multi:.1%} of track ids appear under 2 or more genres and {(copies>1).mean():.1%} of title-plus-artist pairs exist under 2 or more ids. "
        f"The {len(raw):,} rows hold only {raw.track_id.nunique():,} distinct track ids, so {share_rows_dup:.1%} of rows repeat an earlier row's track id.", "1. What is in the file")
rep.result("rows", len(raw)); rep.result("distinct track ids", int(raw.track_id.nunique())); rep.result("share of track ids in 2+ genres", float(share_multi))

# %% [markdown]
# **Note 5.** This is the single biggest trap in the file. A random split puts one copy of a song in training and another in the test set. Notebook 02 measures how much that flatters a model.

# %% [markdown]
# ## 4. A few artists own many rows
# **Why check:** if one artist has hundreds of tracks, their sound and their fame travel together. A model can learn "this sound is artist X, who is famous" and look clever on the same artist's other tracks.

# %%
per_artist = raw.groupby("group").size().sort_values(ascending=False)
top = per_artist.head(25)
cum = per_artist.cumsum() / per_artist.sum()
n_art = len(per_artist)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
top[::-1].plot.barh(ax=axes[0], color="#4c78a8"); axes[0].set_xlabel("rows"); axes[0].set_title("The 25 artists with most rows"); axes[0].set_ylabel("")
axes[1].plot(np.arange(1, n_art + 1), cum.values, color="#e45756")
axes[1].set_xscale("log"); axes[1].set_xlabel("artists, biggest first (log scale)"); axes[1].set_ylabel("share of all rows"); axes[1].set_title("How concentrated are the rows?")
top100 = float(cum.iloc[min(99, n_art - 1)])
rep.fig(fig, "rows_per_artist", f"There are {n_art:,} different main artists. The biggest, {per_artist.index[0]}, has {per_artist.iloc[0]} rows; the 100 biggest artists hold {top100:.1%} of all rows. "
        f"The median artist has {int(per_artist.median())} row{'s' if per_artist.median() != 1 else ''}, so most artists are tiny and a few are large.", "1. What is in the file")
rep.result("distinct main artists", int(n_art)); rep.result("rows share of 100 biggest artists", top100)

# %% [markdown]
# ## 5. Junk codes and impossible values
# **Why check:** audio analysis sometimes fails and writes a placeholder (0) where the number should be. No real song has a tempo of zero.

# %%
a = audit(raw)
pd.Series(a).to_frame("count")

# %%
num = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_min"]
fig, axes = plt.subplots(2, 5, figsize=(14, 5))
for ax, c in zip(axes.ravel(), num):
    ax.hist(raw[c].clip(upper=raw[c].quantile(.999)), bins=50, color="#4c78a8"); ax.set_title(c); ax.set_yticks([])
zero_tempo = int((raw.tempo == 0).sum())
lo, hi = raw.loudness.min(), raw.loudness.max()
rep.fig(fig, "feature_histograms", f"Ten audio columns at a glance. Tempo has {zero_tempo} rows at exactly 0 (a failed analysis), loudness runs from {lo:.1f} to {hi:.1f} decibels, "
        f"and {(raw.instrumentalness < .01).mean():.0%} of tracks have instrumentalness under 0.01, so that column is mostly 'has vocals'.", "1. What is in the file")
rep.result("tempo exactly 0", zero_tempo)

# %% [markdown]
# **Note 6.** `tempo == 0` and `time_signature == 0` are placeholders. I treat them as unknown values (empty).
#
# **Note 7.** Some tracks are under 30 seconds and some over 20 minutes (white noise, sleep tracks, DJ mixes). They are real, so I keep them. Duration is skewed, which does not bother tree models.

# %% [markdown]
# ## 6. The target: popularity
# **Why look now:** the shape of the target decides which model is fair. A score squeezed against 0 behaves differently from a bell curve.

# %%
pop = raw.popularity
zero_share = float((pop == 0).mean())
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].hist(pop, bins=np.arange(-.5, 101.5, 1), color="#4c78a8"); axes[0].set_xlabel("popularity"); axes[0].set_ylabel("rows"); axes[0].set_title("Popularity, every value")
axes[1].hist(pop[pop > 0], bins=np.arange(.5, 101.5, 1), color="#72b7b2"); axes[1].set_xlabel("popularity (zeros left out)"); axes[1].set_title("Without the zeros")
ratio = (pop == 0).sum() / max(1, (pop == 1).sum())
verdict = f"The zero bar is {ratio:.1f} times as tall as the bar at 1, so zero is a separate group that sits apart from the smooth curve." if ratio > 3 else f"The zero bar is only {ratio:.1f} times the bar at 1, so zero looks like part of the curve."
rep.fig(fig, "popularity_distribution", f"{zero_share:.1%} of rows have popularity exactly 0 and the middle half of the other rows sits between {pop[pop>0].quantile(.25):.0f} and {pop[pop>0].quantile(.75):.0f}. " + verdict, "1. What is in the file")
rep.result("share of rows with popularity 0", zero_share)

# %% [markdown]
# **Note 8.** Popularity has a spike at zero. That is why notebook 02 compares one plain model against a two-step model (first "is it zero?", then "how high?").
#
# **Notes in one place.** Same song under many rows; a few artists with many rows; tempo and time signature placeholders; popularity zero spike; genre-balanced sampling. Notebook 01 turns each into a written guess and tests it.
