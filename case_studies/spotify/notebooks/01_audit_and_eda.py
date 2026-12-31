# %% [markdown]
# # Spotify Tracks, part 1: audit, written-down guesses, and a map of the genres
#
# **What this notebook does.** It cleans the file with logged rules, sets aside the final exam, writes down guesses (hypotheses) *before* testing them, then tests each one and prints a verdict that follows the numbers. The second half draws a map of genres by how they sound.
#
# **The exam is set aside first.** About one artist in five (picked by a fixed hash of the artist name) goes into a final exam. This notebook never looks at its popularity values; its genre labels and audio columns are read once, to check that the exam resembles the rest. Whole artists are held out because the same artist, and often the same song, appears many times in the file.
#
# **Words used here**
# * **Spearman correlation**: how well two columns move together in rank order, from -1 to 1. 0 means no relationship.
# * **Eta squared**: the share of a column's spread that is explained by which group (genre) a row is in. 0 = none, 1 = everything.
# * **Centroid**: the average sound of a genre, one number per audio column.
# * **PCA / t-SNE**: two ways of squashing 10 audio columns onto a flat picture so that similar tracks land near each other.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from data import prepare, tracks_table, audit, load_raw, SMOKE, REPORT_DIR, AUDIO, GEO, JOBS, crc
from families import FAMILIES, FAMILY_OF, COLORS
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report(REPORT_DIR)
rows, log, dev, exam = prepare()
tr = tracks_table(dev)
SEC = {"a": "2. Audit and the exam split", "p": "3. Popularity: guesses and tests", "g": "4. Genres and the map of sound", "d": "5. Duplicates and odd rows"}
VERDICTS = []
pf = lambda p: "below 0.0001" if p < 1e-4 else f"{p:.4f}"
def verdict(h, supported, evidence):
    s = f"{h}: {'SUPPORTED' if supported else 'REJECTED'}. {evidence}"
    VERDICTS.append(s); rep.result("hypothesis " + h.split(" ")[0], s); print(s)
print(len(rows), "rows,", len(dev), "dev rows,", len(exam), "exam rows (not looked at), dev tracks:", len(tr))

# %% [markdown]
# ## 1. Hypotheses, written before any test
# Each guess names what would prove it wrong. Verdicts are computed further down; the text of each verdict is built from the numbers, so it cannot disagree with them.
#
# * **H1** Popularity zero is a separate group, and how often it happens differs a lot between genres.
# * **H2** A zero is a property of the artist: an artist with several tracks has all-zero tracks far more often than independent coin flips would give.
# * **H3** A track listed under more genres is more popular.
# * **H4** No single audio column has a rank correlation above 0.2 (in size) with popularity. (Audio alone is a weak signal.)
# * **H5** Which genre a track is in explains more of the popularity spread than the best single audio column does.
# * **H6** Explicit tracks are more popular than clean ones inside the same genre, in most genres.
# * **H7** Genres of the same family sound closer to each other than genres of different families (this checks my hand-made families).
# * **H8** Copies of one song under different track ids have almost the same audio.
# * **H9** The same track id keeps about the same popularity under different genres (within 5 points for most).
# * **H10** Loudness and energy are close to redundant (rank correlation above 0.7).
# * **H11** Some audio column splits genres strongly (eta squared above 0.3 for at least one column).
# * **H12** Four beats per bar dominates (above 85% of tracks), so time signature carries little.

# %% [markdown]
# ## 2. Audit and cleaning
# **Why:** write every rule with its row count, so anybody can see what was removed or changed and why.

# %%
raw = load_raw()
a = audit(raw)
print(pd.Series(a).to_frame("count"))
for name, n in log:
    print(f"rule: {name}: {n} rows")
    rep.result("cleaning rule: " + name, n)

# %%
issues = {k: v for k, v in a.items() if k not in ("rows", "distinct track_id", "distinct track_key (title + main artist)")}
s = pd.Series(issues).sort_values()
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.barh(s.index, s.values, color="#4c78a8"); ax.set_xscale("symlog"); ax.set_xlabel("rows (log-like scale)"); ax.set_title("Audit scoreboard: how many rows each check flags")
for i, v in enumerate(s.values): ax.text(v, i, f" {v:,}", va="center", fontsize=8)
big = s.index[-1]
rep.fig(fig, "audit_scoreboard", f"The check that flags most rows is '{big}' ({s.iloc[-1]:,} of {a['rows']:,}, {s.iloc[-1]/a['rows']:.1%}). "
        f"Placeholder zeros are rare: tempo {a['tempo exactly 0']}, time signature {a['time_signature exactly 0']}; both are set to unknown (empty).", SEC["a"])

# %% [markdown]
# ## 3. Is the exam a fair sample?
# **Why:** if the held-out artists were very different from the rest, the exam would answer a different question. I compare the genre mix and the audio columns of dev and exam. I do not look at the exam's popularity values at all.

# %%
share_exam = len(exam) / len(rows)
g_dev = dev.track_genre.value_counts(normalize=True); g_ex = exam.track_genre.value_counts(normalize=True).reindex(g_dev.index).fillna(0)
ks = {c: stats.ks_2samp(dev[c].dropna(), exam[c].dropna()).statistic for c in GEO}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].scatter(g_dev, g_ex, s=14, color="#4c78a8"); lim = max(g_dev.max(), g_ex.max()) * 1.05
axes[0].plot([0, lim], [0, lim], color="gray", lw=1); axes[0].set_xlabel("genre share among dev rows"); axes[0].set_ylabel("genre share among exam rows"); axes[0].set_title("Genre mix: exam vs dev")
pd.Series(ks).sort_values().plot.barh(ax=axes[1], color="#f58518"); axes[1].set_xlabel("largest gap between the two distributions (0 = identical)"); axes[1].set_title("Audio columns: exam vs dev")
rep.fig(fig, "exam_vs_dev", f"The exam holds {share_exam:.1%} of rows, taken by artist. Every genre's share in the exam differs from its dev share by at most {np.abs(g_dev-g_ex).max():.2%} of all rows and the biggest audio gap is {max(ks.values()):.3f} ({max(ks, key=ks.get)}). "
        f"{'The exam looks like a fair sample.' if max(ks.values()) < .08 else 'Some audio columns differ between exam and dev, so exam results carry that caveat.'}", SEC["a"])
rep.result("exam share of rows", share_exam); rep.result("exam artists", int(exam.group.nunique())); rep.result("dev artists", int(dev.group.nunique()))

# %% [markdown]
# ## 4. Popularity: tests
# From here every test uses dev rows only.
# ### H1 and H2: zeros

# %%
zr = dev.assign(z=dev.popularity == 0).groupby("track_genre").z.mean().sort_values()
show = pd.concat([zr.head(12), zr.tail(12)])
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(show.index, show.values * 100, color=["#4c78a8"] * 12 + ["#e45756"] * 12); ax.set_xlabel("share of rows with popularity 0 (%)"); ax.set_title("Zero popularity by genre: 12 lowest and 12 highest")
chi_p = stats.chi2_contingency(pd.crosstab(dev.track_genre, dev.popularity == 0))[1]
zero_share = (dev.popularity == 0).mean()
h1 = (zero_share / max(1e-9, (dev.popularity == 1).mean()) > 3) and zr.max() > 3 * max(zr.min(), .005)
rep.fig(fig, "zero_by_genre", f"Zero popularity ranges from {zr.min():.1%} in {zr.index[0]} to {zr.max():.1%} in {zr.index[-1]} (overall {zero_share:.1%}). A test of 'same zero rate in every genre' gives p {pf(chi_p)}.", SEC["p"])
verdict("H1 zero is its own group that differs by genre", h1, f"zero rate overall {zero_share:.1%}, lowest genre {zr.min():.1%}, highest {zr.max():.1%}, chi-square p {pf(chi_p)}.")

# %%
t3 = tr.assign(z=(tr.popularity == 0)).groupby("group").agg(n=("z", "size"), k=("z", "sum"))
t3 = t3[t3.n >= 3]
p0 = (tr.popularity == 0).mean()
obs = float((t3.k == t3.n).mean()); exp_ = float((p0 ** t3.n).mean())
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(["if zeros were independent", "observed"], [exp_ * 100, obs * 100], color=["#bab0ac", "#e45756"]); ax.set_ylabel("artists whose tracks are all zero (%)"); ax.set_title(f"Artists with 3+ tracks (n = {len(t3):,})")
rep.fig(fig, "zero_is_artist_level", f"Among {len(t3):,} artists with 3 or more tracks, {obs:.1%} have every track at zero; independent coin flips at the overall zero rate would give {exp_:.2%}. That is {obs/max(exp_,1e-9):.0f} times more, so zero follows the artist.", SEC["p"])
verdict("H2 zero is an artist property", obs > 3 * exp_, f"{obs:.1%} of artists with 3+ tracks are all-zero against {exp_:.2%} expected from independence.")

# %% [markdown]
# **Why this matters.** If zeros follow the artist, a model that sees an artist's other tracks would find zeros easy, but a new artist's zero is hard to foresee. That is the reason for splitting by artist.
# ### H3: listed under more genres

# %%
tr["n_genres_c"] = tr.n_genres.clip(upper=5)
g3 = tr.groupby("n_genres_c").popularity.agg(["mean", "size"])
rho3 = stats.spearmanr(tr.n_genres, tr.popularity)[0]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.bar(g3.index.astype(str), g3["mean"], color="#4c78a8"); ax.set_xlabel("number of genres the track id is listed under (5 = 5 or more)"); ax.set_ylabel("mean popularity")
for i, (m, n) in enumerate(zip(g3["mean"], g3["size"])): ax.text(i, m, f"n={n:,}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "popularity_by_n_genres", f"Mean popularity is {g3['mean'].iloc[0]:.1f} for tracks listed once, {g3['mean'].iloc[-1]:.1f} for 5 or more genres, and highest ({g3['mean'].max():.1f}) at {g3['mean'].idxmax()} genre(s); rank correlation over all tracks {rho3:+.2f}.", SEC["p"])
verdict("H3 more genres means more popular", rho3 > .05, f"Spearman {rho3:.2f} between genre count and popularity over {len(tr):,} tracks. The count comes from how the file was sampled, so it is a side clue and is not used as a model feature.")

# %% [markdown]
# ### H4 and H5: audio against popularity

# %%
rho = {c: stats.spearmanr(tr[c], tr.popularity, nan_policy="omit")[0] for c in AUDIO}
rs = pd.Series(rho).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(rs.index, rs.values, color=["#e45756" if v < 0 else "#4c78a8" for v in rs.values]); ax.axvline(0, color="k", lw=.8); ax.axvline(.2, color="gray", ls=":"); ax.axvline(-.2, color="gray", ls=":")
ax.set_xlabel("rank correlation with popularity (dotted = plus or minus 0.2)"); ax.set_title("Each audio column against popularity")
best_c = rs.abs().idxmax()
rep.fig(fig, "spearman_vs_popularity", f"The strongest single link is {best_c} at {rho[best_c]:+.2f}; the weakest is {rs.abs().idxmin()} at {rho[rs.abs().idxmin()]:+.2f}. {'Every column sits inside the plus or minus 0.2 band' if rs.abs().max() <= .2 else 'At least one column leaves the plus or minus 0.2 band'}.", SEC["p"])
verdict("H4 no audio column above 0.2", rs.abs().max() <= .2, f"strongest is {best_c} with Spearman {rho[best_c]:+.2f}.")

# %%
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for ax, c in zip(axes, ["energy", "danceability", "loudness", "acousticness"]):
    d = tr[[c, "popularity"]].dropna()
    hb = ax.hexbin(d[c], d.popularity, gridsize=40, bins="log", cmap="Blues", mincnt=1)
    q = d.groupby(pd.qcut(d[c], 12, duplicates="drop"), observed=True).agg(x=(c, "mean"), y=("popularity", "mean"))
    ax.plot(q.x, q.y, color="#e45756", lw=2); ax.set_xlabel(c)
axes[0].set_ylabel("popularity")
fig.suptitle("Popularity against four audio columns (red = average per slice)", y=1.0)
spans = float(tr.groupby(pd.qcut(tr.energy, 12, duplicates="drop"), observed=True).popularity.apply(lambda x: x.quantile(.95) - x.quantile(.05)).median())
slopes = {c: float(np.polyfit(tr[c].dropna(), tr.loc[tr[c].notna(), "popularity"], 1)[0]) for c in ["energy", "danceability", "loudness", "acousticness"]}
rep.fig(fig, "hexbin_popularity_vs_audio", f"The red averages stay within a narrow band as each column moves: the fitted line changes popularity by {slopes['energy']:+.1f} per full energy step, {slopes['danceability']:+.1f} for danceability, {slopes['loudness']:+.2f} per decibel of loudness, {slopes['acousticness']:+.1f} for acousticness. Inside a typical energy slice the middle 90% of tracks span {spans:.0f} popularity points.", SEC["p"])

# %%
from sklearn.feature_selection import mutual_info_regression
d = tr[AUDIO].fillna(tr[AUDIO].median()).sample(min(15000, len(tr)), random_state=0)
mi = pd.Series(mutual_info_regression(d, tr.loc[d.index, "popularity"], random_state=0, n_neighbors=5, discrete_features=[c in ("explicit", "mode", "key", "time_signature") for c in AUDIO]), index=AUDIO)   # whole-number columns are told apart from smooth ones, otherwise the estimator reports exactly zero for ties.sort_values()
cmp_ = pd.DataFrame({"rank correlation (size)": rs.abs(), "mutual information": mi}).loc[mi.index]
# each panel is sorted by its own score (largest at the top) so the two orders can be compared by eye
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
colors = ["#4c78a8", "#72b7b2"]; titles = ["Straight-line strength\n(rank correlation, size only)", "Any-shape strength\n(mutual information)"]
for ax, col, color, ttl in zip(axes, cmp_.columns, colors, titles):
    v = cmp_[col].sort_values()
    ax.barh(v.index, v.values, color=color); ax.set_title(ttl, fontsize=10)
    # a column with zero mutual information has no bar, so write every value next to its bar (0.000 means measured, nothing found)
    for i, x in enumerate(v.values):
        ax.text(x + .01 * v.max(), i, f"{x:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, v.max() * 1.18)
fig.tight_layout()
disagree = (cmp_["mutual information"].rank(ascending=False) - cmp_["rank correlation (size)"].rank(ascending=False)).abs().idxmax()
rep.fig(fig, "mi_vs_correlation", f"The two scores rank the columns {'almost alike' if stats.spearmanr(cmp_.iloc[:,0], cmp_.iloc[:,1])[0] > 0.7 else 'quite differently'} (rank agreement {stats.spearmanr(cmp_.iloc[:,0], cmp_.iloc[:,1])[0]:.2f}, where 1 means the same order); the biggest disagreement is {disagree}. The largest mutual information is {mi.max():.3f} ({mi.idxmax()}); {'it is far above the rest, so a curved link exists there' if mi.max() > 3 * mi.sort_values().iloc[-2] else 'no column stands far above the rest'}.{'' if not (mi <= 0).any() else ' Mutual information is exactly zero for ' + ', '.join(mi.index[mi <= 0]) + ', so no bar is drawn there (the printed 0.000 marks it).'}", SEC["p"])

# %%
eta = lambda df, col, grp: float(((df.groupby(grp)[col].transform("mean") - df[col].mean()) ** 2).sum() / ((df[col] - df[col].mean()) ** 2).sum())
eta_genre = eta(dev, "popularity", "track_genre"); eta_fam = eta(dev, "popularity", "family")
best_audio = max(rho.values(), key=abs) ** 2
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.bar(["best single\naudio column", "genre family", "genre"], [best_audio, eta_fam, eta_genre], color=["#4c78a8", "#f58518", "#e45756"]); ax.set_ylabel("share of popularity spread explained")
for i, v in enumerate([best_audio, eta_fam, eta_genre]): ax.text(i, v, f"{v:.1%}", ha="center", va="bottom")
rep.fig(fig, "genre_vs_audio_explained", f"Genre alone explains {eta_genre:.1%} of the popularity spread and genre family {eta_fam:.1%}; the best single audio column ({best_c}) explains about {best_audio:.1%}.", SEC["p"])
verdict("H5 genre beats any single audio column", eta_genre > best_audio, f"genre {eta_genre:.1%}, family {eta_fam:.1%}, best audio column {best_audio:.1%}.")

# %%
gm = dev.groupby("track_genre").popularity.mean().sort_values()
show = pd.concat([gm.head(12), gm.tail(12)])
fig, ax = plt.subplots(figsize=(9, 6)); ax.barh(show.index, show.values, color=["#4c78a8"] * 12 + ["#e45756"] * 12); ax.set_xlabel("mean popularity"); ax.set_title("Average popularity: 12 lowest and 12 highest genres")
rep.fig(fig, "popularity_by_genre", f"Genre averages run from {gm.min():.1f} ({gm.index[0]}) to {gm.max():.1f} ({gm.index[-1]}), a spread of {gm.max()-gm.min():.1f} points, which is {(gm.max()-gm.min())/dev.popularity.std():.1f} standard deviations of popularity.", SEC["p"])

fig, ax = plt.subplots(figsize=(11, 4)); order = dev.groupby("family").popularity.median().sort_values().index
ax.boxplot([dev.loc[dev.family == f, "popularity"] for f in order], showfliers=False, patch_artist=True, boxprops=dict(facecolor="#d9e6f2")); ax.set_xticklabels(order, rotation=30, ha="right"); ax.set_ylabel("popularity")
rep.fig(fig, "popularity_by_family", f"By family, median popularity is lowest in {order[0]} ({dev.loc[dev.family==order[0],'popularity'].median():.0f}) and highest in {order[-1]} ({dev.loc[dev.family==order[-1],'popularity'].median():.0f}). The boxes overlap heavily, so a family says something about popularity but never settles it.", SEC["p"])

# %% [markdown]
# ### H6: explicit tracks

# %%
ex = dev.groupby(["track_genre", "explicit"]).popularity.agg(["mean", "size"]).unstack()
ok = (ex["size"] >= 20).all(axis=1)
diff = (ex["mean"][1] - ex["mean"][0])[ok]
share_pos = float((diff > 0).mean()); n_ok = int(ok.sum())
sign_p = stats.binomtest(int((diff > 0).sum()), n_ok, .5).pvalue if n_ok else np.nan
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(diff, bins=25, color="#4c78a8"); ax.axvline(0, color="k"); ax.set_xlabel("mean popularity: explicit minus clean, within one genre"); ax.set_ylabel("genres")
rep.fig(fig, "explicit_effect_per_genre", f"In {share_pos:.0%} of the {n_ok} genres with 20+ explicit and 20+ clean tracks the explicit ones are more popular; the typical gap is {diff.median():+.1f} points (sign test p {pf(sign_p)}).", SEC["p"])
verdict("H6 explicit tracks more popular in most genres", share_pos > .5 and sign_p < .05, f"explicit higher in {share_pos:.0%} of {n_ok} genres, median gap {diff.median():+.1f}, sign test p {pf(sign_p)}.")

# %% [markdown]
# ### H10 and H12: redundancy and plain columns

# %%
corr = dev[AUDIO + ["popularity"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right"); ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        if abs(corr.iat[i, j]) > .3 and i != j: ax.text(j, i, f"{corr.iat[i,j]:.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, shrink=.8); ax.grid(False)
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().drop(index=[(a_, "popularity") for a_ in AUDIO], errors="ignore")
top_pair = pairs.abs().idxmax()
le = float(corr.loc["loudness", "energy"])
rep.fig(fig, "correlation_heatmap", f"The strongest link among the audio columns is {top_pair[0]} with {top_pair[1]} at {pairs[top_pair]:+.2f}. Popularity's own row never goes beyond {corr.loc[AUDIO,'popularity'].abs().max():.2f} in size. Loudness and energy: {le:+.2f}.", SEC["p"])
verdict("H10 loudness and energy are near-redundant", le > .7, f"Spearman {le:.2f}. Interpretation methods must be read with that in mind: credit is shared between them.")
ts = dev.time_signature.value_counts(normalize=True)
verdict("H12 four beats per bar dominates", ts.get(4.0, 0) > .85, f"time signature 4 is {ts.get(4.0,0):.1%} of rows with a known value.")

# %%
fig, ax = plt.subplots(figsize=(11, 3.6))
k = tr.groupby("key").popularity.mean()
ax.bar(k.index, k.values, color="#72b7b2"); ax.set_xlabel("musical key (0 = C, 1 = C sharp, ...)"); ax.set_ylabel("mean popularity"); ax.set_ylim(k.min() - 3, k.max() + 3)
mode_gap = tr.groupby("mode").popularity.mean()
rep.fig(fig, "popularity_by_key", f"Mean popularity by key spans {k.min():.1f} to {k.max():.1f} (a {k.max()-k.min():.1f} point range); major mode averages {mode_gap.get(1, np.nan):.1f} and minor {mode_gap.get(0, np.nan):.1f}. Key and mode alone move popularity {'very little' if k.max()-k.min() < 5 else 'noticeably'}.", SEC["p"])

# %%
dur = tr.assign(b=pd.qcut(tr.duration_min, 10, duplicates="drop")).groupby("b", observed=True).agg(m=("popularity", "mean"), z=("popularity", lambda s: (s == 0).mean()), x=("duration_min", "median"))
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.plot(dur.x, dur.m, "o-", color="#4c78a8", label="mean popularity"); ax.set_xlabel("track length in minutes (median of each tenth)"); ax.set_ylabel("mean popularity")
ax2 = ax.twinx(); ax2.plot(dur.x, dur.z * 100, "s--", color="#e45756", label="zero rate"); ax2.set_ylabel("share with popularity 0 (%)"); ax2.grid(False)
rep.fig(fig, "duration_vs_popularity", f"Average popularity peaks at {dur.m.max():.1f} for tracks around {dur.x[dur.m.idxmax()]:.1f} minutes; the shortest tenth has {dur.z.iloc[0]:.0%} zeros and the longest {dur.z.iloc[-1]:.0%}.", SEC["p"])

# %% [markdown]
# ## 5. Genres: how do they sound?
# **Why:** the genre task is a map-reading task. If the map shows overlapping clouds, no model can be near perfect, and I should know that before I fit one.
# ### H11: which columns separate genres?

# %%
tmp = dev[GEO + ["track_genre", "family"]].copy()
eg = pd.Series({c: eta(tmp.dropna(subset=[c]), c, "track_genre") for c in GEO}).sort_values()
ef = pd.Series({c: eta(tmp.dropna(subset=[c]), c, "family") for c in GEO}).reindex(eg.index)
fig, ax = plt.subplots(figsize=(8, 4.5)); yy = np.arange(len(eg))
ax.barh(yy - .2, eg.values, .4, label="genre (114 groups)", color="#4c78a8"); ax.barh(yy + .2, ef.values, .4, label="family (12 groups)", color="#f58518"); ax.set_yticks(yy); ax.set_yticklabels(eg.index); ax.set_xlabel("share of the column's spread explained by the group"); ax.legend()
rep.fig(fig, "eta_squared_by_feature", f"{eg.index[-1]} separates genres most (eta squared {eg.iloc[-1]:.2f} for genre, {ef[eg.index[-1]]:.2f} for family); {eg.index[0]} separates least ({eg.iloc[0]:.2f}). The numbers are the share explained, so anything far below 1 means that column alone cannot name the genre.", SEC["g"])
verdict("H11 some column splits genres strongly", eg.max() > .3, f"best column {eg.index[-1]} reaches eta squared {eg.iloc[-1]:.2f} (family {ef[eg.index[-1]]:.2f}).")

# %% [markdown]
# ### The family question (H7)
# Centroids are averages of z-scored columns, so every column counts equally.

# %%
Z = dev[GEO].copy(); Z = (Z - Z.mean()) / Z.std(); Z = Z.fillna(0)
cent = Z.groupby(dev.track_genre).mean()
order = sorted(cent.index, key=lambda g: (FAMILY_OF[g], g))
cent = cent.loc[order]
D = np.sqrt(((cent.values[:, None, :] - cent.values[None, :, :]) ** 2).sum(-1))
fam_arr = np.array([FAMILY_OF[g] for g in cent.index]); same = fam_arr[:, None] == fam_arr[None, :]; off = ~np.eye(len(cent), dtype=bool)
within, between = D[same & off].mean(), D[~same].mean()
rng = np.random.default_rng(0); null = []
for _ in range(500):
    p = rng.permutation(fam_arr); null.append(D[(p[:, None] == p[None, :]) & off].mean())
pval = (np.sum(np.array(null) <= within) + 1) / 501
fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(D, cmap="viridis_r"); ax.grid(False)
ax.set_xticks(range(len(cent))); ax.set_xticklabels(cent.index, rotation=90, fontsize=4.5); ax.set_yticks(range(len(cent))); ax.set_yticklabels(cent.index, fontsize=4.5); fig.colorbar(im, shrink=.7, label="distance between genre averages")
edges = np.cumsum([sum(fam_arr == f) for f in FAMILIES if (fam_arr == f).any()])
for e in edges[:-1]: ax.axhline(e - .5, color="w", lw=.8); ax.axvline(e - .5, color="w", lw=.8)
rep.fig(fig, "genre_distance_heatmap", f"Genres sorted by family: dark blocks along the diagonal mean family members sound alike. Average distance inside a family is {within:.2f} against {between:.2f} across families; shuffling the family labels 500 times reaches the inside value only {pval:.1%} of the time.", SEC["g"])
verdict("H7 same-family genres sound closer", within < between and pval < .05, f"inside {within:.2f}, across {between:.2f}, shuffled-label p {pf(pval)}.")

# %%
fam_in = pd.Series({f: D[np.ix_(fam_arr == f, fam_arr == f)][~np.eye((fam_arr == f).sum(), dtype=bool)].mean() for f in FAMILIES if (fam_arr == f).sum() > 1}).sort_values()
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(fam_in.index, fam_in.values, color=[COLORS[f] for f in fam_in.index]); ax.axvline(between, color="k", ls="--", lw=1); ax.set_xlabel("average distance between genres inside the family (dashed = across families)")
loose = fam_in.index[-1]; tight = fam_in.index[0]
rep.fig(fig, "family_tightness", f"The tightest family is {tight} ({fam_in.iloc[0]:.2f}) and the loosest is {loose} ({fam_in.iloc[-1]:.2f}); {(fam_in > between).sum()} of {len(fam_in)} families are looser than the cross-family average{' (their members sound no closer than outsiders)' if (fam_in > between).sum() else ''}.", SEC["g"])

# %%
iu = np.triu_indices(len(cent), 1)
pr = pd.DataFrame({"a": cent.index[iu[0]], "b": cent.index[iu[1]], "d": D[iu]}).sort_values("d").head(20)
pr["cross"] = [FAMILY_OF[x] != FAMILY_OF[y] for x, y in zip(pr.a, pr.b)]
fig, ax = plt.subplots(figsize=(8.5, 5.5)); lab = (pr.a + "  /  " + pr.b)[::-1]
ax.barh(lab, pr.d[::-1], color=["#e45756" if c else "#4c78a8" for c in pr.cross[::-1]]); ax.set_xlabel("distance between genre averages (red = crosses family lines)")
for i, x in enumerate(pr.d[::-1]): ax.text(x + .003, i, f"{x:.2f}", va="center", fontsize=8)  # a zero distance has no bar, so print the number
rep.fig(fig, "closest_genre_pairs", f"The two genres with nearly the same sound are {pr.iloc[0].a} and {pr.iloc[0].b} (distance {pr.iloc[0].d:.2f}). {int(pr.cross.sum())} of the 20 closest pairs cross a family line, so my families do not capture every neighbour.", SEC["g"])
rep.result("closest genre pair", f"{pr.iloc[0].a} / {pr.iloc[0].b}"); rep.result("20 closest pairs crossing families", int(pr.cross.sum()))

# %% [markdown]
# ### The map
# PCA first (straight-line squash), then t-SNE (keeps local neighbours; slower, so run on a sample). UMAP is not installed here, t-SNE plays that role.

# %%
from sklearn.decomposition import PCA
pca = PCA(n_components=len(GEO), random_state=0).fit(Z)
ev = pca.explained_variance_ratio_
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].bar(range(1, len(ev) + 1), ev, color="#4c78a8"); axes[0].plot(range(1, len(ev) + 1), np.cumsum(ev), "o-", color="#e45756"); axes[0].set_xlabel("component"); axes[0].set_ylabel("share of spread"); axes[0].set_title("Scree: bars = each, line = running total")
ld = pd.DataFrame(pca.components_[:2].T, index=GEO, columns=["PC1", "PC2"]); ld.plot.barh(ax=axes[1]); axes[1].set_title("What the first two axes are made of")
rep.fig(fig, "pca_scree_loadings", f"Two axes keep {ev[:2].sum():.0%} of the spread and three keep {ev[:3].sum():.0%}; (ten columns, so {'a few axes carry most of it' if ev[:3].sum() > .7 else 'the sound needs many axes'}). Axis 1 is driven by {ld.PC1.abs().idxmax()} ({ld.PC1[ld.PC1.abs().idxmax()]:+.2f}) and axis 2 by {ld.PC2.abs().idxmax()} ({ld.PC2[ld.PC2.abs().idxmax()]:+.2f}).", SEC["g"])

# %%
samp = dev.sample(min(8000, len(dev)), random_state=0); Zs = Z.loc[samp.index]; P2 = pca.transform(Zs)[:, :2]
fig, ax = plt.subplots(figsize=(8.5, 6.5))
for f in FAMILIES:
    m = (samp.family == f).values; ax.scatter(P2[m, 0], P2[m, 1], s=4, alpha=.45, color=COLORS[f], label=f)
ax.legend(markerscale=4, fontsize=7, ncol=2); ax.set_xlabel("axis 1"); ax.set_ylabel("axis 2")
cen2 = pd.DataFrame(P2).groupby(samp.family.values).mean()
fam_spread = np.mean([np.sqrt(((P2[(samp.family == f).values] - cen2.loc[f].values) ** 2).sum(1)).mean() for f in cen2.index]); tot_spread = np.sqrt(((P2 - P2.mean(0)) ** 2).sum(1)).mean()
rep.fig(fig, "pca_map_families", f"{len(samp):,} tracks on the first two axes, coloured by family. A typical track sits {fam_spread:.2f} from its own family's centre and {tot_spread:.2f} from the overall centre, (ratio {fam_spread/tot_spread:.2f}; 1.00 would mean the family tells nothing about position).", SEC["g"])

# %%
from sklearn.manifold import TSNE
ns = 2500 if SMOKE else 6000
s2 = dev.sample(min(ns, len(dev)), random_state=1)
with stage("tsne", 400):
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, n_jobs=JOBS).fit_transform(PCA(8, random_state=0).fit_transform(Z.loc[s2.index]))
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=11).fit(emb); idx = nn.kneighbors(emb, return_distance=False)[:, 1:]
fam_codes = s2.family.astype("category").cat.codes.values
nbr_same = float((fam_codes[idx] == fam_codes[:, None]).mean())
chance_same = float(((s2.family.value_counts(normalize=True)) ** 2).sum())
fig, ax = plt.subplots(figsize=(8.5, 6.5))
for f in FAMILIES:
    m = (s2.family == f).values; ax.scatter(emb[m, 0], emb[m, 1], s=4, alpha=.6, color=COLORS[f], label=f)
ax.legend(markerscale=4, fontsize=7, ncol=2); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("t-SNE map of tracks (neighbours stay neighbours)")
rep.fig(fig, "tsne_map_families", f"Among the 10 nearest tracks on this map, {nbr_same:.1%} are from the same family; picking neighbours at random would give {chance_same:.1%}. {'Local structure exists' if nbr_same > 1.5 * chance_same else 'Local structure is weak'}.", SEC["g"])
rep.result("t-SNE same-family neighbour share", nbr_same); rep.result("same-family neighbour share by chance", chance_same)

# %%
cp = PCA(2, random_state=0).fit_transform(cent.values)
def place_labels(ax, xy, names, size=6.5):
    """Put every name near its dot without covering another name or dot; a thin line ties moved names back."""
    fig_ = ax.figure; fig_.canvas.draw(); rd = fig_.canvas.get_renderer(); px = fig_.dpi / 72
    frame = ax.get_window_extent(rd)
    used = [plt.matplotlib.transforms.Bbox.from_bounds(u - 4 * px, v - 4 * px, 8 * px, 8 * px) for u, v in ax.transData.transform(xy)]
    crowd = np.argsort([-np.sum(np.linalg.norm(xy - q, axis=1) < 0.25) for q in xy])
    spots = [(r * np.cos(a), r * np.sin(a)) for r in (5, 10, 16, 23, 31, 40, 50, 62, 76, 92) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    for k in crowd:
        t_ = ax.annotate(names[k], xy[k], xytext=(0, 0), textcoords="offset points", fontsize=size, va="center")
        for dx, dy in spots:
            t_.set_position((dx, dy)); t_.set_ha("left" if dx >= -1e-6 else "right")
            bb = t_.get_window_extent(rd)
            if bb.x0 >= frame.x0 and bb.x1 <= frame.x1 and bb.y0 >= frame.y0 and bb.y1 <= frame.y1 and not any(bb.overlaps(u) for u in used):
                break
        else:
            raise ValueError(f"no free spot for label {names[k]}")
        used.append(bb)
        if np.hypot(dx, dy) > 8:
            ax.annotate("", xy[k], xytext=(dx, dy), textcoords="offset points", arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.5, shrinkA=0, shrinkB=3))

fig, ax = plt.subplots(figsize=(13, 10))
for g, (x, y) in zip(cent.index, cp):
    ax.scatter(x, y, s=30, color=COLORS[FAMILY_OF[g]])
ax.margins(0.08)
place_labels(ax, np.asarray(cp, dtype=float), list(cent.index))
ax.set_xlabel("axis 1 of genre averages"); ax.set_ylabel("axis 2"); ax.set_title("114 genres placed by average sound (colour = family)")
dd = pd.Series(cp[:, 0], index=cent.index)
Dn = D + np.eye(len(D)) * 1e9; n_odd = int((fam_arr[Dn.argmin(1)] != fam_arr).sum())
rep.fig(fig, "genre_centroid_map", f"Each dot is one genre's average sound. {dd.idxmin()} sits furthest left and {dd.idxmax()} furthest right on axis 1. {n_odd} of {len(cent)} genres have their closest neighbour in a different family, which the confusion tables in notebook 03 revisit.", SEC["g"])

# %%
prof = dev.groupby("family")[GEO].mean(); zp = (prof - dev[GEO].mean()) / dev[GEO].std()
fig, ax = plt.subplots(figsize=(9, 5)); im = ax.imshow(zp.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(GEO))); ax.set_xticklabels(GEO, rotation=45, ha="right"); ax.set_yticks(range(len(zp))); ax.set_yticklabels(zp.index); fig.colorbar(im, label="family average, in standard deviations from the overall average")
rr, cc = np.unravel_index(np.abs(zp.values).argmax(), zp.shape)
rep.fig(fig, "family_sound_profile", f"What each family sounds like. The most extreme cell is {zp.index[rr]} on {GEO[cc]} ({zp.values[rr, cc]:+.1f} standard deviations from the overall average).", SEC["g"])

# %%
tz = dev.assign(z=dev.tempo.isna()).groupby("track_genre").z.mean().sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh(tz.index[::-1], tz.values[::-1] * 100, color="#bab0ac"); ax.set_xlabel("share of rows with an unknown tempo (%)")
rep.fig(fig, "unknown_tempo_by_genre", f"Unknown tempo concentrates in a few genres: {tz.index[0]} has {tz.iloc[0]:.1%} of its rows affected, the top 15 together cover {int(dev.loc[dev.track_genre.isin(tz.index), 'tempo'].isna().sum())} of the {int(dev.tempo.isna().sum())} unknown values.", SEC["d"])

# %% [markdown]
# ## 6. Duplicates: how alike are copies?
# ### H8 and H9

# %%
multi = dev[dev.track_key.map(dev.track_key.value_counts()) > 1].sort_values("track_key")
cp_ = multi.drop_duplicates(["track_key", "track_id"])
cp_ = cp_[cp_.track_key.map(cp_.track_key.value_counts()) > 1]
first = cp_.groupby("track_key").nth(0).set_index("track_key"); second = cp_.groupby("track_key").nth(1).set_index("track_key")
cols = ["danceability", "energy", "valence", "acousticness"]
dcopy = (first[cols] - second[cols.copy()].reindex(first.index)).abs().mean(axis=1)
rr_ = dev.sample(len(dcopy), random_state=0).reset_index(drop=True); rr2 = dev.sample(len(dcopy), random_state=5).reset_index(drop=True)
drand = (rr_[cols] - rr2[cols]).abs().mean(axis=1)
fig, ax = plt.subplots(figsize=(8, 3.8)); bins = np.linspace(0, .5, 50)
ax.hist(drand, bins=bins, alpha=.6, label="two random tracks", color="#bab0ac"); ax.hist(dcopy, bins=bins, alpha=.7, label="two ids of the same song", color="#e45756"); ax.legend(); ax.set_xlabel("average gap over four audio columns")
h8 = dcopy.median() < .25 * drand.median()
rep.fig(fig, "copies_are_twins", f"{len(dcopy):,} songs exist under two or more track ids. Their audio gap has median {dcopy.median():.3f}; two random tracks differ by {drand.median():.3f}. A model that has seen one copy has nearly seen the other.", SEC["d"])
verdict("H8 copies have almost identical audio", h8, f"median gap {dcopy.median():.3f} for copies against {drand.median():.3f} for random pairs.")

# %%
rg = dev.groupby("track_id").popularity.agg(lambda s: s.max() - s.min()); rg = rg[dev.groupby("track_id").size() > 1]
share_close = float((rg <= 5).mean())
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(rg.clip(upper=40), bins=40, color="#4c78a8"); ax.set_xlabel("largest popularity gap between copies of one track id (40 = 40 or more)"); ax.set_ylabel("track ids")
rep.fig(fig, "popularity_gap_between_copies", f"For {len(rg):,} track ids with several rows, {share_close:.1%} have copies within 5 popularity points of each other; the largest gap is {rg.max():.0f}.", SEC["d"])
verdict("H9 same id keeps its popularity", share_close > .5, f"{share_close:.1%} of repeated ids have copies within 5 points (median gap {rg.median():.1f}). Popularity is therefore averaged per track id for the popularity task.")

# %%
fig, ax = plt.subplots(figsize=(6.5, 5.2)); hb = ax.hexbin(dev.energy, dev.loudness, gridsize=45, bins="log", cmap="Blues", mincnt=1); ax.set_xlabel("energy"); ax.set_ylabel("loudness (dB)"); fig.colorbar(hb, label="rows (log)")
rep.fig(fig, "energy_vs_loudness", f"Louder tracks are more energetic (rank correlation {le:+.2f}); the two columns overlap in what they tell a model, which affects how credit is split in notebook 03.", SEC["d"])

# %% [markdown]
# ## 7. Verdicts together and what they change

# %%
print("\n".join(VERDICTS))
sup = sum("SUPPORTED" in v for v in VERDICTS)
rep.result("hypotheses supported", f"{sup} of {len(VERDICTS)}")
print(f"\n{rep.count()} figures so far")

# %% [markdown]
# **What changes in the modelling.**
# * Popularity is modelled once per track id (copies averaged) and all splits are by artist (H2, H8, H9).
# * Because zero looks like its own group (H1, H2), notebook 02 tries a two-step model next to a plain one.
# * Audio alone is weak for popularity (H4, H5), so notebook 02 shows how much more genre adds and notebook 03 says plainly where the ceiling is.
# * My families mostly match the sound (H7), so the two-step genre model is worth testing, and its mistakes should land inside families more often than chance.
