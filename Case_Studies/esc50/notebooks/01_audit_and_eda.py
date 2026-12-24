# %% [markdown]
# # ESC-50, part 1: audit, look at the spectrograms, and test my guesses
#
# **What this part does.** Part 0 showed what the files are. Here I (1) turn sounds into pictures of pitch over time (mel spectrograms), (2) write down guesses about the data **before** testing them, (3) test every guess in code and let the numbers decide, and (4) draw a map of which sound classes resemble each other.
#
# **A rule I follow for the final exam.** Anything that only looks at the sound (how loud, how silent, how many clips per source) uses all 2,000 clips. Anything that looks at the **labels** (which feature separates classes, the sound-alike map) uses only folds 1 to 4. Fold 5 is the sealed exam and stays closed until notebook 03.
#
# **Words**
# * **Mel spectrogram**: a picture where time runs left to right, pitch bottom to top (spaced the way ears hear it), and brightness is how much energy is there.
# * **MFCC**: 20 numbers that summarise the *shape* of a spectrum. Classic speech and sound features.
# * **Spectral centroid**: the "centre of mass" of the pitches in the sound. High means bright or hissy, low means rumbly.
# * **Eta squared**: share of a number's variation that is explained by the class. 0 means class says nothing, 1 means class says everything.

# %%
import sys, pathlib, warnings, os
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.manifold import TSNE
from reportkit import Report, stage
from data import SMOKE, OUT, CACHE, load_meta, build_cache, audit_frame, dev_idx, assert_dev_only, SUPER
from plots import gallery, bar_by_class, super_legend, class_table, SUPER_COLORS, pct
rep = Report(OUT)
meta = load_meta(); ct = class_table(meta)
cache = build_cache(meta)
X, names, groups = cache["X_active"], list(cache["names"]), cache["groups"]
au = audit_frame(cache); LM = cache["logmel"].astype(np.float32)
y, sup = meta.target.values, meta.super.values
dev = dev_idx(meta); assert_dev_only(dev, meta)
col = lambda n: names.index(n)
Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
cat = meta.category.str.replace("_", " ").values
HYP = {}
def verdict(key, claim, ok, evidence):
    ok = None if ok is None else bool(ok); HYP[key] = ok; rep.result(f"{key} confirmed", bool(ok) if ok is not None else "not testable in this sample")
    print(f"{key}: {claim}\n   -> {'CONFIRMED' if ok else ('REJECTED' if ok is not None else 'NOT TESTABLE')}. {evidence}")
print(len(meta), "clips,", len(names), "hand-made numbers per clip,", len(dev), "development clips (folds 1-4)")

# %% [markdown]
# ## 1. Mel-spectrogram gallery
# **Why:** one picture per class. A model will see these pictures (or numbers squeezed out of them), so I should see them first. Bright horizontal lines mean a steady pitch (alarm, rooster), vertical stripes mean sudden bursts (door knock, clapping), a smooth haze means noise (rain, wind).

# %%
def draw_mel(ax, i, c):
    ax.imshow(LM[i], origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0 if LM.max() <= 0 else LM.max()); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for k, sub, fig in gallery(meta, draw_mel, title="Log-mel spectrograms: time left to right (5 s), pitch bottom to top, bright = loud"):
    rep.fig(fig, f"mel_gallery_{k+1}", f"Each of the {len(sub)} panels is the first fold-1 clip of a class; their average brightness runs from {min(X[meta.index[meta.target==t][0], col('centroid_mean')] for t in sub.target):.0f} Hz to {max(X[meta.index[meta.target==t][0], col('centroid_mean')] for t in sub.target):.0f} Hz, and the shapes differ between stripes, lines and haze.", "Spectrograms")

# %% [markdown]
# ## 2. Hypotheses, written down first
# I commit to these **before** running the checks. Every verdict below is computed, not typed.
#
# * **H1** Padding is common: more than 10% of clips are over a quarter digital silence.
# * **H2** Clips cut from the same source recording sound closer to each other than two random clips of the same class from different recordings.
# * **H3** No source recording appears in more than one fold.
# * **H4** The dataset was loudness-normalised, so the peak level says almost nothing about the class (eta squared below 0.10).
# * **H5** Clipping (samples stuck at full scale) is rare: under 1% of clips have more than 0.1% of samples at full scale.
# * **H6** Exterior or urban sounds (engines, trains) are lower in pitch than animal sounds: lower median spectral centroid.
# * **H7** Steady ambience classes (rain, wind, sea waves, engine, vacuum cleaner) are active for a larger share of the clip than short bursts (dog, door knock, mouse click, clapping, sneezing).
# * **H8** There are no exact or near duplicate clips under different names.
# * **H9** No clip has a DC offset (flat shift of the waveform) above 1% of full scale.
# * **H10** Hand-made features computed over active frames only are close to the plain version for most clips (median change below 5%), and differ a lot only for the padded ones.

# %% [markdown]
# ### H1: how much padding
# %%
sil = au.silent_frame_frac.values; share = float((sil > .25).mean())
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(sil, bins=40, color="#e45756"); ax.axvline(.25, color="k", ls="--"); ax.set_xlabel("share of the clip that is silent"); ax.set_ylabel("clips")
verdict("H1", ">10% of clips are over a quarter silent", share > .10, f"{pct(share,1)} of clips are over a quarter silent.")
rep.fig(fig, "h1_silence_share", f"{pct(share,1)} of clips are more than a quarter silence (guess was over 10%): {'padding is common, so averages over time must ignore it' if share>.10 else 'padding is not as common as I guessed'}.", "Hypotheses")

# %% [markdown]
# ### H2: same source, same sound?
# **Why this matters:** if clips from one recording are closer than random same-class clips, then mixing them across train and test makes a model look better than it is.
# %%
rng = np.random.default_rng(0)
same = []
for s, g in meta.groupby("src_file"):
    ix = g.index.values
    for a in range(len(ix)):
        for b in range(a + 1, len(ix)): same.append(np.linalg.norm(Z[ix[a]] - Z[ix[b]]))
diff = []
if same:
    by_c = {c: meta.index[meta.target == c].values for c in np.unique(y)}
    while len(diff) < len(same):
        c = rng.choice(list(by_c)); a, b = rng.choice(by_c[c], 2, replace=False)
        if meta.src_file[a] != meta.src_file[b]: diff.append(np.linalg.norm(Z[a] - Z[b]))
    u = stats.mannwhitneyu(same, diff, alternative="less")
    fig, ax = plt.subplots(figsize=(7, 3.6)); bins = np.linspace(min(min(same), min(diff)), max(max(same), max(diff)), 40)
    ax.hist(diff, bins=bins, alpha=.6, label="same class, different recordings", color="#4c78a8"); ax.hist(same, bins=bins, alpha=.6, label="same recording", color="#f58518"); ax.legend(); ax.set_xlabel("distance between two clips in feature space (smaller = more alike)")
    ms, md = float(np.median(same)), float(np.median(diff))
    verdict("H2", "same-source pairs are closer", u.pvalue < .01 and ms < md, f"median distance {ms:.1f} (same recording, {len(same)} pairs) against {md:.1f} (different recordings); Mann-Whitney p={u.pvalue:.2g}.")
    rep.fig(fig, "h2_same_source_distance", f"Clips from one recording sit at a median distance of {ms:.1f} from each other against {md:.1f} for two same-class clips from different recordings ({(1-ms/md)*100:.0f}% closer, {len(same)} pairs, p={u.pvalue:.2g}): {'mixing one recording across train and test would flatter any model' if ms<md else 'no sign that a recording leaves a fingerprint'}.", "Hypotheses")
    rep.result("same-source distance / different-source distance", ms / md)
else:
    verdict("H2", "same-source pairs are closer", None, "this sample has no source with two clips")

# %% [markdown]
# ### H3: sources across folds
# %%
fps = meta.groupby("src_file").fold.nunique(); multi = fps[fps > 1]
bad_rows = meta[meta.src_file.isin(multi.index)].sort_values(["src_file", "fold"])
fig, ax = plt.subplots(figsize=(7, 3.4))
by = bad_rows.groupby("category").src_file.nunique().sort_values(ascending=False).head(15)
if len(by): ax.barh(by.index[::-1].str.replace("_", " "), by.values[::-1], color="#e45756")
ax.set_xlabel("sources that appear in two folds"); ax.set_title("Which classes have sources split across folds")
verdict("H3", "no source recording is in two folds", len(multi) == 0, f"{len(multi)} of {len(fps)} sources appear in more than one fold, covering {len(bad_rows)} clips ({pct(len(bad_rows)/len(meta),1)}).")
rep.fig(fig, "h3_sources_across_folds", f"{len(multi)} source recordings ({len(bad_rows)} clips, {pct(len(bad_rows)/len(meta),1)} of the data) appear in more than one fold: {'the official folds are source-clean here' if len(multi)==0 else 'the folds are close to source-clean but not perfect, so I use clustered intervals in notebook 03 and report the size of the effect'}.", "Hypotheses")
rep.result("clips whose source is in two folds %", 100 * len(bad_rows) / len(meta))

# %% [markdown]
# ### H4 and H5: level and clipping
# %%
def eta2(v, g):
    v = np.asarray(v, float); gm = v.mean(); ss_b = sum(len(v[g == k]) * (v[g == k].mean() - gm) ** 2 for k in np.unique(g)); return ss_b / ((v - gm) ** 2).sum()
e_peak, e_rms = eta2(au.peak, y), eta2(20 * np.log10(np.maximum(au.rms, 1e-6)), y)
fig, ax = plt.subplots(figsize=(12, 3.8)); order = bar_by_class(ax, ct, au.assign(t=y).groupby("t").peak.median().reindex(ct.target).values, "median peak level (1.0 = full scale)"); super_legend(ax)
verdict("H4", "peak level says little about the class", e_peak < .10, f"eta squared for peak level = {e_peak:.2f}; for average loudness in dB = {e_rms:.2f}.")
rep.fig(fig, "h4_peak_by_class", f"Class explains {pct(e_peak)} of the variation in peak level and {pct(e_rms)} of the variation in average loudness. My guess was that the peak would say almost nothing (below 10%): {'confirmed' if e_peak<.10 else 'wrong, so loudness-type numbers are real clues and a model must be checked for leaning on them'}.", "Hypotheses")
rep.result("eta2 peak by class", e_peak); rep.result("eta2 loudness by class", e_rms)
clipshare = float((au.clip_frac > .001).mean())
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(np.log10(au.clip_frac + 1e-6), bins=40, color="#4c78a8"); ax.set_xlabel("log10 of share of samples at full scale (-6 means none)"); ax.set_ylabel("clips")
verdict("H5", "clipping is rare (<1% of clips)", clipshare < .01, f"{pct(clipshare,2)} of clips have more than 0.1% of samples at full scale.")
rep.fig(fig, "h5_clipping", f"{pct(clipshare,2)} of clips have more than 0.1% of their samples stuck at full scale (guess: under 1%); the worst clip has {pct(au.clip_frac.max(),1)} of its samples clipped.", "Hypotheses")

# %% [markdown]
# ### H6 and H7: pitch and activity
# %%
cen = X[:, col("centroid_mean")]
order_s = list(SUPER.values()); fig, ax = plt.subplots(figsize=(8, 3.8))
data = [cen[sup == s] for s in order_s]; present = [s for s, d in zip(order_s, data) if len(d)]
bp = ax.boxplot([d for d in data if len(d)], showfliers=False, patch_artist=True); ax.set_xticks(range(1, len(present) + 1)); ax.set_xticklabels(present)
for p, s in zip(bp["boxes"], [s for s, d in zip(order_s, data) if len(d)]): p.set_facecolor(SUPER_COLORS[s])
ax.set_ylabel("spectral centroid (Hz)"); plt.xticks(rotation=15, fontsize=8)
a_, e_ = cen[sup == "animals"], cen[sup == "exterior / urban"]
u = stats.mannwhitneyu(e_, a_, alternative="less"); ok6 = bool(u.pvalue < .01) if len(a_) and len(e_) else None
verdict("H6", "exterior sounds are lower than animals", ok6, f"median centroid exterior {np.median(e_):.0f} Hz against animals {np.median(a_):.0f} Hz (p={u.pvalue:.2g}).")
rep.fig(fig, "h6_centroid_by_group", f"Median brightness: exterior/urban {np.median(e_):.0f} Hz, animals {np.median(a_):.0f} Hz ({'exterior is lower as guessed' if np.median(e_)<np.median(a_) else 'exterior is NOT lower: my guess was wrong'}, p={u.pvalue:.2g}); the five groups overlap a lot, so brightness alone cannot name the group.", "Hypotheses")
act = au.assign(t=y, cat=meta.category.values).groupby("cat").silent_frame_frac.mean().rsub(1)
steady = [c for c in ["rain", "wind", "sea_waves", "engine", "vacuum_cleaner"] if c in act.index]; burst = [c for c in ["dog", "door_wood_knock", "mouse_click", "clapping", "sneezing"] if c in act.index]
fig, ax = plt.subplots(figsize=(12, 3.8)); vals = act.reindex(ct.category).values; order = bar_by_class(ax, ct, vals, "share of the clip that is not silent"); super_legend(ax, "lower left")
for t in ax.get_xticklabels():
    n = t.get_text().replace(" ", "_")
    if n in steady: t.set_color("#1b7837"); t.set_fontweight("bold")
    if n in burst: t.set_color("#b2182b"); t.set_fontweight("bold")
ok7 = (act[steady].mean() > act[burst].mean()) if steady and burst else None
verdict("H7", "steady classes are active longer than burst classes", ok7, (f"steady {act[steady].mean():.2f} against burst {act[burst].mean():.2f} (non-silent share)." if ok7 is not None else "needs both groups"))
if ok7 is not None: rep.fig(fig, "h7_activity_by_class", f"Steady classes (green labels) are non-silent {pct(act[steady].mean())} of the clip, burst classes (red labels) {pct(act[burst].mean())}: {'bursts leave more padding, as guessed' if ok7 else 'my guess was wrong, bursts are not more padded than steady sounds'}.", "Hypotheses")

# %% [markdown]
# ### H8 and H9: duplicates and offsets
# %%
D = squareform(pdist(Z)); np.fill_diagonal(D, np.inf); nn = D.min(1); thr = 0.02 * np.median(nn)
dups = int((nn < thr).sum())
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(nn, bins=50, color="#4c78a8"); ax.axvline(thr, color="r", ls="--", label="'duplicate' line"); ax.set_xlabel("distance to the nearest other clip"); ax.legend()
verdict("H8", "no near duplicates", dups == 0, f"{dups} clips have a neighbour closer than 2% of the median nearest-neighbour distance (smallest distance {nn.min():.3f}, median {np.median(nn):.1f}).")
rep.fig(fig, "h8_duplicates", f"Smallest nearest-neighbour distance is {nn.min():.3f} against a median of {np.median(nn):.1f}; {dups} clips sit within the duplicate line: {'no copies found' if dups==0 else 'near copies exist, so I list them in NOTES and keep them in the same fold when I sample'}.", "Hypotheses")
dc_rel = np.abs(au.dc) ; bad_dc = int((dc_rel > .01).sum())
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(au.dc, bins=50, color="#54a24b"); ax.set_xlabel("average sample value (DC offset)")
verdict("H9", "no DC offset above 1%", bad_dc == 0, f"{bad_dc} clips exceed 1% of full scale; largest {dc_rel.max():.4f}.")
rep.fig(fig, "h9_dc_offset", f"{bad_dc} clips have a DC offset above 1% of full scale; the largest is {dc_rel.max():.4f}: {'offsets are negligible and need no fixing' if bad_dc==0 else 'some clips are shifted and a high-pass filter would be worth testing'}.", "Hypotheses")

# %% [markdown]
# ### H10: what silence-aware averaging changes
# **Why:** a clip that is 80% padding has an MFCC average that is mostly the sound of zeros. Counting only the frames with sound fixes that. But it costs something: a model can no longer see how long the sound was, so I keep the active fraction as its own number.
# %%
Xa, Xp = cache["X_active"], cache["X_all"]
rel = np.abs(Xa - Xp).mean(1) / (np.abs(Xp).mean(1) + 1e-9)
c0 = col("mfcc_mean_0")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].scatter(au.silent_frame_frac, rel, s=5, alpha=.5, color="#4c78a8"); axs[0].set_xlabel("share of clip that is silent"); axs[0].set_ylabel("average relative change of the 207 numbers")
axs[1].scatter(Xp[:, c0], Xa[:, c0], s=5, alpha=.5, color="#f58518"); lim = [min(Xp[:, c0].min(), Xa[:, c0].min()), max(Xp[:, c0].max(), Xa[:, c0].max())]; axs[1].plot(lim, lim, "k--", lw=.8); axs[1].set_xlabel("first MFCC, all frames"); axs[1].set_ylabel("first MFCC, active frames")
med = float(np.median(rel)); r = float(stats.spearmanr(au.silent_frame_frac, rel)[0])
verdict("H10", "median change below 5%", med < .05, f"median relative change {pct(med,1)}; rank correlation with silence share {r:.2f}.")
rep.fig(fig, "h10_active_vs_all", f"Median change from using active frames only is {pct(med,1)} (guess: below 5%); it grows with the silent share (rank correlation {r:.2f}), and {pct((rel>.2).mean())} of clips change by more than 20%.", "Hypotheses")
rep.result("clips changed >20% by silence-aware stats %", 100 * float((rel > .2).mean()))

# %% [markdown]
# ## 3. How the sounds spread over pitch and time
# **Why:** class-by-class averages show what a classifier can use. The first two plots use only label-free info (group average by the class group of each clip), so all clips are fine here.

# %%
bm = np.stack([X[:, col(f"band_mean_{i}")] for i in range(64)], 1)
from audio import mel_filterbank, SR
fb = mel_filterbank(); cf = (fb * np.linspace(0, SR / 2, fb.shape[1])).sum(1) / fb.sum(1)
fig, ax = plt.subplots(figsize=(8, 4))
for s in order_s:
    if (sup == s).any(): ax.plot(cf, bm[sup == s].mean(0), label=s, color=SUPER_COLORS[s])
ax.set_xscale("log"); ax.set_xlabel("pitch (Hz, log scale)"); ax.set_ylabel("average level (dB)"); ax.legend(fontsize=7)
lowhi = {s: bm[sup == s][:, cf < 1000].mean() - bm[sup == s][:, cf > 4000].mean() for s in order_s if (sup == s).any()}
top = max(lowhi, key=lowhi.get); bot = min(lowhi, key=lowhi.get)
rep.fig(fig, "mean_spectrum_by_group", f"The group with the steepest fall from below 1 kHz to above 4 kHz is {top} ({lowhi[top]:.0f} dB), the flattest is {bot} ({lowhi[bot]:.0f} dB): groups differ in pitch balance, but the curves are close to each other relative to clip-to-clip spread.", "Spectrograms")
env = LM.mean(1)
fig, ax = plt.subplots(figsize=(9, 3.8)); tt = np.arange(env.shape[1]) * 512 / 22050
for s in order_s:
    if (sup == s).any(): ax.plot(tt, env[sup == s].mean(0), label=s, color=SUPER_COLORS[s])
ax.set_xlabel("seconds"); ax.set_ylabel("average level across pitch bands (dB)"); ax.legend(fontsize=7)
d0 = {s: env[sup == s][:, :40].mean() - env[sup == s][:, -40:].mean() for s in order_s if (sup == s).any()}
fl = max(d0, key=d0.get)
rep.fig(fig, "loudness_over_time_by_group", f"Average level over the 5 seconds: {fl} has the biggest drop from the first second to the last ({d0[fl]:.1f} dB), which is what you expect when short sounds start at the beginning and are padded with silence.", "Spectrograms")

# %%
cm = pd.DataFrame(bm).groupby(meta.category.values).mean().reindex(ct.category); cen_c = pd.Series(cen).groupby(meta.category.values).mean().reindex(ct.category)
o = np.argsort(cen_c.values); fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(cm.values[o], aspect="auto", cmap="magma", origin="lower"); ax.set_yticks(range(len(o))); ax.set_yticklabels([ct.category[i].replace("_", " ") for i in o], fontsize=6)
ax.set_xticks(range(0, 64, 8)); ax.set_xticklabels([f"{cf[i]:.0f}" for i in range(0, 64, 8)]); ax.set_xlabel("band centre (Hz)"); ax.grid(False); plt.colorbar(im, ax=ax, label="dB", fraction=.03)
rep.fig(fig, "class_band_heatmap", f"Classes sorted by brightness: from {ct.category[o[0]].replace('_',' ')} ({cen_c.values[o[0]]:.0f} Hz) to {ct.category[o[-1]].replace('_',' ')} ({cen_c.values[o[-1]]:.0f} Hz). The bright ridge moves with that order, so average pitch alone already orders the classes.", "Spectrograms")
fig, ax = plt.subplots(figsize=(7, 4.6))
zc, fl_ = X[:, col("t_zcr_mean")], X[:, col("flatness_mean")]
for s in order_s:
    if (sup == s).any(): ax.scatter(cen[sup == s], fl_[sup == s], s=6, alpha=.5, color=SUPER_COLORS[s], label=s)
ax.set_xlabel("spectral centroid (Hz)"); ax.set_ylabel("spectral flatness (1 = pure noise, 0 = pure tone)"); ax.set_yscale("log"); ax.legend(fontsize=7, markerscale=2)
rr = float(stats.spearmanr(cen, fl_)[0])
rep.fig(fig, "centroid_vs_flatness", f"Bright sounds are also noisier: rank correlation between brightness and flatness is {rr:.2f}. Tonal sounds (low flatness) are spread across groups, so tone versus noise is a clue but not a group label.", "Spectrograms")

# %% [markdown]
# ## 4. Which numbers carry class information (development folds only)
# **Why:** 207 hand-made numbers per clip. Mutual information says how much knowing one number reduces the uncertainty about the class. I compute it on folds 1-4 only.

# %%
with stage("mutual information", 600):
    mi = mutual_info_classif(X[dev], y[dev], random_state=0)
top = np.argsort(mi)[::-1][:20]; grp_mi = pd.Series(mi).groupby(groups).mean().sort_values(ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8)); axs[0].barh([names[i] for i in top][::-1], mi[top][::-1], color="#4c78a8"); axs[0].set_xlabel("mutual information with the class (nats)")
axs[1].bar(grp_mi.index, grp_mi.values, color="#54a24b"); axs[1].set_ylabel("average mutual information in the group"); plt.setp(axs[1].get_xticklabels(), rotation=30, fontsize=8)
rep.fig(fig, "feature_information", f"The most informative single number is {names[top[0]]} (MI {mi[top[0]]:.2f}); by group the highest average is {grp_mi.index[0]} ({grp_mi.iloc[0]:.2f}) and the lowest {grp_mi.index[-1]} ({grp_mi.iloc[-1]:.2f}).", "Features")
rep.result("most informative feature", names[top[0]])
c_ = Z[dev][:, [col(f"mfcc_mean_{i}") for i in range(20)]]; cc = np.corrcoef(c_.T)
fig, ax = plt.subplots(figsize=(5.5, 5)); im = ax.imshow(cc, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_title("Correlation of the 20 MFCC averages"); ax.grid(False); plt.colorbar(im, ax=ax, fraction=.04)
off = np.abs(cc[np.triu_indices(20, 1)])
rep.fig(fig, "mfcc_correlation", f"MFCCs are built to be close to uncorrelated: the average absolute correlation off the diagonal is {off.mean():.2f} and the largest is {off.max():.2f}, so they add little duplicate information.", "Features")

# %% [markdown]
# ## 5. A map of the sounds (development folds only)
# **Why:** if two classes have nearly the same numbers, no feature set will tell them apart, and a confusion matrix later should show them as pairs. I draw the map before I train, so I can check afterwards whether the model confusions match it.

# %%
Zd = Z[dev]; yd = y[dev]; supd = sup[dev]
pca = PCA(2, random_state=0).fit(Zd); P = pca.transform(Zd)
fig, ax = plt.subplots(figsize=(7, 5))
for s in order_s:
    if (supd == s).any(): ax.scatter(*P[supd == s].T, s=6, alpha=.5, color=SUPER_COLORS[s], label=s)
ax.set_xlabel(f"component 1 ({pct(pca.explained_variance_ratio_[0])} of the spread)"); ax.set_ylabel(f"component 2 ({pct(pca.explained_variance_ratio_[1])})"); ax.legend(fontsize=7, markerscale=2)
rep.fig(fig, "pca_by_group", f"The first two components hold {pct(pca.explained_variance_ratio_.sum())} of all spread and the five groups overlap heavily, so two directions are far from enough.", "The sound-alike map")
with stage("t-SNE", 600):
    ts = TSNE(2, perplexity=min(30, max(5, (len(Zd) - 1) // 4)), random_state=0, init="pca").fit_transform(PCA(min(30, Zd.shape[1], len(Zd) - 1), random_state=0).fit_transform(Zd))
fig, ax = plt.subplots(figsize=(7.5, 6))
for s in order_s:
    if (supd == s).any(): ax.scatter(*ts[supd == s].T, s=7, alpha=.6, color=SUPER_COLORS[s], label=s)
ax.legend(fontsize=7, markerscale=2); ax.set_xticks([]); ax.set_yticks([])
from sklearn.neighbors import NearestNeighbors
nbr = NearestNeighbors(n_neighbors=6).fit(ts).kneighbors(ts)[1][:, 1:]
same_group = float((supd[nbr] == supd[:, None]).mean()); same_class = float((yd[nbr] == yd[:, None]).mean())
rep.fig(fig, "tsne_by_group", f"In the t-SNE map, {pct(same_group)} of each clip's 5 nearest neighbours are in the same group and {pct(same_class)} are in the same class (a random pick would give about {pct(1/len(order_s))} and {pct(1/len(np.unique(yd)))}).", "The sound-alike map")
rep.result("t-SNE neighbours same class %", 100 * same_class)
e10 = meta.esc10.values[dev]
if e10.sum() > 10:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for k, c in enumerate(np.unique(yd[e10])): ax.scatter(*ts[e10 & (yd == c)].T, s=10, alpha=.7, label=cat[dev][e10 & (yd == c)][0], color=plt.cm.tab10(k % 10))
    ax.legend(fontsize=7, markerscale=1.5); ax.set_xticks([]); ax.set_yticks([])
    rep.fig(fig, "tsne_esc10", f"Only the ESC-10 classes (the authors' easier 10-class subset), same map: {int(e10.sum())} clips. These are the classes chosen for being clearly different, and they form {'tighter' if (yd[nbr][e10] == yd[e10][:, None]).mean() > same_class else 'no tighter'} neighbourhoods than the full set ({pct((yd[nbr][e10]==yd[e10][:,None]).mean())} same-class neighbours).", "The sound-alike map")

# %%
cls = np.unique(yd); M = np.stack([Zd[yd == c].mean(0) for c in cls]); lab = [meta.category[meta.target == c].iloc[0].replace("_", " ") for c in cls]
L = linkage(M, "average"); fig, ax = plt.subplots(figsize=(8, max(4, .22 * len(cls))))
dn = dendrogram(L, labels=lab, orientation="right", ax=ax, leaf_font_size=7, color_threshold=.7 * L[:, 2].max()); ax.set_xlabel("distance between class averages")
rep.fig(fig, "class_dendrogram", f"Sound-alike tree built from class averages only. The closest pair of classes is the merge at distance {L[0,2]:.2f}; the whole tree ends at {L[-1,2]:.2f}. Classes that join early are the ones I expect the model to mix up.", "The sound-alike map")
Dm = squareform(pdist(M)); iu = np.triu_indices(len(cls), 1); o = np.argsort(Dm[iu])[:min(15, len(iu[0]))]
pairs = [(lab[iu[0][k]], lab[iu[1][k]], Dm[iu][k]) for k in o]
fig, ax = plt.subplots(figsize=(7, 4.6)); ax.barh([f"{a} / {b}" for a, b, _ in pairs][::-1], [d for *_, d in pairs][::-1], color="#e45756"); ax.set_xlabel("distance between class averages (smaller = more alike)")
rep.fig(fig, "closest_class_pairs", f"The {len(pairs)} closest class pairs by their average numbers, starting with {pairs[0][0]} and {pairs[0][1]} (distance {pairs[0][2]:.2f}); the median distance over all pairs is {np.median(Dm[iu]):.2f}.", "The sound-alike map")
np.save(CACHE / "class_distance_pairs.npy", np.array([(a, b, d) for a, b, d in pairs], dtype=object), allow_pickle=True)
rep.result("closest class pair (by average numbers)", f"{pairs[0][0]} / {pairs[0][1]}")
rep.result("hypotheses confirmed", sum(1 for v in HYP.values() if v)); rep.result("hypotheses rejected", sum(1 for v in HYP.values() if v is False))
print(rep.count(), "figures so far")
