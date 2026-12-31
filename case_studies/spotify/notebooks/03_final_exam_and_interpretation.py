# %% [markdown]
# # Spotify Tracks, part 3: the final exam, the honest ceiling, and what the models learned
#
# **The exam.** About one artist in five was set aside in notebook 01 and has not been used for any choice since. Here the models chosen in notebook 02 are trained once on all the other artists and graded once on the exam artists. No setting is changed after seeing these scores.
#
# **How sure are the numbers?** The bootstrap redraws the exam *artists* with replacement 200 times (20 in a smoke run) and re-scores each time; the 95% range is the middle 95% of those scores. Whole artists are redrawn because tracks of one artist are not independent.
#
# **Reading the interpretation figures.** Two methods are used and compared:
# * **Permutation importance**: shuffle one column and see how much the score gets worse. A bigger drop means the model leaned on that column.
# * **SHAP**: splits each single prediction into a contribution per column. The average size of those contributions ranks the columns.
# * **Partial dependence**: the average prediction as one column is moved across its range with everything else left alone. Loudness and energy move together in real songs (notebook 01, H10), so their curves share credit.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from reportkit import Report, stage
from data import prepare, tracks_table, SMOKE, REPORT_DIR, AUDIO, GEO, JOBS, DATA, N_BOOT
from families import FAMILY_OF, FAMILIES, COLORS
from features import X_audio, X_with
from models import *
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report(REPORT_DIR)
rows, log, dev, exam = prepare()
tr, te = tracks_table(dev), tracks_table(exam)
CHOSEN = DATA / ("chosen_smoke.json" if SMOKE else "chosen.json")
chosen = json.loads(CHOSEN.read_text()) if CHOSEN.exists() else {}
PP = chosen.get("pop_params", dict(num_leaves=15, n_estimators=150, min_child_samples=40, learning_rate=.04))
GP = chosen.get("genre_params", dict(num_leaves=7, n_estimators=60))
print("chosen in notebook 02:", chosen if chosen else "nothing found, using defaults")
print(f"train: {len(tr):,} tracks / {len(dev):,} rows from {dev.group.nunique():,} artists | exam: {len(te):,} tracks / {len(exam):,} rows from {exam.group.nunique():,} artists | bootstrap draws {N_BOOT}")
SEC = {"p": "9. Final exam: popularity", "c": "10. The honest ceiling", "i": "11. Popularity: what the model uses", "g": "12. Final exam: genre", "n": "13. Genre: neighbours and mistakes", "j": "14. Genre: what the model uses"}
ci = lambda lo, hi: f"{lo:.3f} to {hi:.3f}"

# %% [markdown]
# ## 1. Popularity on the exam
# Models (all trained once on every dev track): the median rule; the average of the genre (a reference that uses a label); the tree model on audio; the two-step model on audio; and the tree model on audio plus genre (a reference for the ceiling).

# %%
Xd, yd = X_audio(tr), tr.popularity; Xe, ye = X_audio(te), te.popularity.values
Xdg, Xeg = X_with(tr, family=True, genre=True), X_with(te, family=True, genre=True)
with stage("fit popularity", 900):
    m_plain = lgbr(**PP).fit(Xd, yd)
    m_two = Hurdle(clf_kw=PP, reg_kw=PP).fit(Xd, yd)
    m_gen = lgbr(**PP).fit(Xdg, yd)
gmean = yd.groupby(tr.track_genre).mean()
PRED = {"median rule": np.full(len(te), yd.median()), "genre average (uses label)": te.track_genre.map(gmean).fillna(yd.mean()).values,
        "tree, audio": m_plain.predict(Xe), "two-step, audio": m_two.predict(Xe), "tree, audio + genre (reference)": m_gen.predict(Xeg)}
P_pos_e, MU_e = m_two.parts(Xe)
groups_e = te.group.values
BOOT = {}
for nm, p in PRED.items():
    lo, mid, hi, d_m = cluster_boot(groups_e, lambda ix, p=p: mae(ye[ix], p[ix]), N_BOOT)
    lo2, mid2, hi2, d_r = cluster_boot(groups_e, lambda ix, p=p: r2(ye[ix], p[ix]), N_BOOT)
    BOOT[nm] = dict(mae=mae(ye, p), mae_lo=lo, mae_hi=hi, r2=r2(ye, p), r2_lo=lo2, r2_hi=hi2, d_mae=d_m, d_r2=d_r)
B = pd.DataFrame({k: {c: v for c, v in d.items() if not c.startswith("d_")} for k, d in BOOT.items()}).T; print(B.round(3))
for k, d in BOOT.items():
    rep.result(f"EXAM popularity typical miss: {k}", f"{d['mae']:.2f} (95% range {d['mae_lo']:.2f} to {d['mae_hi']:.2f})"); rep.result(f"EXAM popularity R2: {k}", f"{d['r2']:.3f} (95% range {d['r2_lo']:.3f} to {d['r2_hi']:.3f})")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4)); order = list(PRED)
cols = ["#bab0ac", "#bab0ac", "#4c78a8", "#e45756", "#54a24b"]
axes[0].barh(order, B.mae, xerr=[B.mae - B.mae_lo, B.mae_hi - B.mae], color=cols); axes[0].set_xlabel("typical miss in popularity points (lower is better)"); axes[0].invert_yaxis()
axes[1].barh(order, B.r2, xerr=[B.r2 - B.r2_lo, B.r2_hi - B.r2], color=cols); axes[1].set_xlabel("share of popularity spread explained (higher is better)"); axes[1].invert_yaxis(); axes[1].set_yticklabels([]); axes[1].axvline(0, color="k", lw=.8)
rep.fig(fig, "exam_popularity_scores", f"On the exam artists the audio-only tree misses by {B.mae['tree, audio']:.1f} points (range {B.mae_lo['tree, audio']:.1f} to {B.mae_hi['tree, audio']:.1f}) against {B.mae['median rule']:.1f} for the median rule, and explains {B.r2['tree, audio']:.1%} of the spread (range {B.r2_lo['tree, audio']:.1%} to {B.r2_hi['tree, audio']:.1%}). "
        f"Adding genre brings the miss to {B.mae['tree, audio + genre (reference)']:.1f} and the share explained to {B.r2['tree, audio + genre (reference)']:.1%}.", SEC["p"])

# %%
dd = {"R2 gain": (BOOT["two-step, audio"]["d_r2"] - BOOT["tree, audio"]["d_r2"]), "typical-miss change": (BOOT["two-step, audio"]["d_mae"] - BOOT["tree, audio"]["d_mae"])}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, (k, d) in zip(axes, dd.items()):
    ax.hist(d, bins=30, color="#e45756" if "R2" in k else "#4c78a8"); ax.axvline(0, color="k"); ax.axvline(np.percentile(d, 2.5), color="gray", ls=":"); ax.axvline(np.percentile(d, 97.5), color="gray", ls=":"); ax.set_title(f"two-step minus plain tree: {k}"); ax.set_xlabel("difference over bootstrap redraws (dotted = 95% range)")
lo_r, hi_r = np.percentile(dd["R2 gain"], [2.5, 97.5]); lo_m, hi_m = np.percentile(dd["typical-miss change"], [2.5, 97.5])
two_sig = (lo_r > 0) or (hi_r < 0)
rep.fig(fig, "two_step_vs_plain_bootstrap", f"Two-step minus plain tree on the exam: share explained changes by {BOOT['two-step, audio']['r2']-BOOT['tree, audio']['r2']:+.4f} (95% range {lo_r:+.4f} to {hi_r:+.4f}) and the typical miss by {BOOT['two-step, audio']['mae']-BOOT['tree, audio']['mae']:+.2f} points (range {lo_m:+.2f} to {hi_m:+.2f}). "
        f"{'The share-explained difference is outside zero.' if two_sig else 'The share-explained range includes zero, so the two models cannot be told apart on this exam.'}", SEC["p"])
rep.result("EXAM two-step vs plain: R2 difference excludes zero", bool(two_sig))

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (nm, ttl) in zip(axes, [("tree, audio", "tree, audio"), ("two-step, audio", "two-step, audio"), ("tree, audio + genre (reference)", "tree, audio + genre")]):
    res_ = ye - PRED[nm]; ax.hexbin(PRED[nm], res_, gridsize=35, bins="log", cmap="Blues", mincnt=1); ax.axhline(0, color="#e45756"); ax.set_xlabel("predicted popularity"); ax.set_title(ttl)
axes[0].set_ylabel("true minus predicted")
pz = (ye == 0); rz = {nm: float(np.mean(PRED[nm][pz] - ye[pz])) for nm in ("tree, audio", "two-step, audio")}
rep.fig(fig, "residuals_vs_predicted", f"Residuals (true minus predicted) for three models. The bottom edge is the zero-popularity tracks, which the two audio-only models overpredict: by {rz['tree, audio']:.1f} points on average for the plain tree and {rz['two-step, audio']:.1f} for the two-step model. "
        f"The audio-only models predict a narrow range ({np.percentile(PRED['tree, audio'],5):.0f} to {np.percentile(PRED['tree, audio'],95):.0f} for the middle 90%) while true values spread over {np.percentile(ye,5):.0f} to {np.percentile(ye,95):.0f}.", SEC["p"])

# %%
fig, ax = plt.subplots(figsize=(6.5, 5.2)); mx = 0
for nm, c in (("tree, audio", "#4c78a8"), ("two-step, audio", "#e45756"), ("tree, audio + genre (reference)", "#54a24b")):
    q = pd.DataFrame({"p": PRED[nm], "y": ye}); q["b"] = pd.qcut(q.p.rank(method="first"), 10, labels=False); g = q.groupby("b").mean(); ax.plot(g.p, g.y, "o-", color=c, label=nm); mx = max(mx, g.p.max(), g.y.max())
ax.plot([0, mx], [0, mx], color="gray", ls=":"); ax.set_xlabel("average prediction in the tenth"); ax.set_ylabel("average true popularity in the tenth"); ax.legend(fontsize=8)
g = pd.DataFrame({"p": PRED["tree, audio"], "y": ye}); g["b"] = pd.qcut(g.p.rank(method="first"), 10, labels=False); gg = g.groupby("b").mean()
rep.fig(fig, "calibration_popularity", f"Tracks sorted into tenths by predicted popularity. For the audio tree the lowest tenth averages {gg.y.iloc[0]:.1f} true popularity and the highest {gg.y.iloc[-1]:.1f}; the predictions themselves run from {gg.p.iloc[0]:.1f} to {gg.p.iloc[-1]:.1f}. "
        f"The ordering is {'right' if gg.y.is_monotonic_increasing else 'mostly right but not strictly rising'}; the gap between tenths is {(gg.y.iloc[-1]-gg.y.iloc[0]):.1f} true points against {(gg.p.iloc[-1]-gg.p.iloc[0]):.1f} predicted.", SEC["p"])

# %%
by_f = te.assign(e_plain=np.abs(ye - PRED["tree, audio"]), e_med=np.abs(ye - PRED["median rule"]), e_gen=np.abs(ye - PRED["tree, audio + genre (reference)"])).groupby("family")[["e_med", "e_plain", "e_gen"]].mean().sort_values("e_med")
fig, ax = plt.subplots(figsize=(10, 4)); xx = np.arange(len(by_f)); w = .27
for i, (c, l, col) in enumerate((("e_med", "median rule", "#bab0ac"), ("e_plain", "tree, audio", "#4c78a8"), ("e_gen", "tree, audio + genre", "#54a24b"))): ax.bar(xx + (i - 1) * w, by_f[c], w, label=l, color=col)
ax.set_xticks(xx); ax.set_xticklabels(by_f.index, rotation=30, ha="right"); ax.set_ylabel("typical miss (points)"); ax.legend()
gain = (by_f.e_med - by_f.e_plain)
rep.fig(fig, "error_by_family", f"Audio helps most in {gain.idxmax()} (miss {by_f.e_plain[gain.idxmax()]:.1f} against {by_f.e_med[gain.idxmax()]:.1f} for the median rule) and least in {gain.idxmin()} ({by_f.e_plain[gain.idxmin()]:.1f} against {by_f.e_med[gain.idxmin()]:.1f}). The audio tree beats the median rule in {int((gain > 0).sum())} of {len(by_f)} families.", SEC["p"])

# %%
zmask = ye == 0
parts = pd.DataFrame({m: [mae(ye[zmask], PRED[m][zmask]), mae(ye[~zmask], PRED[m][~zmask])] for m in ("median rule", "tree, audio", "two-step, audio", "tree, audio + genre (reference)")}, index=["true zeros", "true non-zeros"])
fig, ax = plt.subplots(figsize=(8, 3.8)); parts.plot.bar(ax=ax, color=["#bab0ac", "#4c78a8", "#e45756", "#54a24b"], rot=0); ax.set_ylabel("typical miss (points)")
rep.fig(fig, "error_zero_vs_nonzero", f"On true zeros ({zmask.mean():.1%} of exam tracks) the plain tree misses by {parts.loc['true zeros','tree, audio']:.1f} points and the two-step model by {parts.loc['true zeros','two-step, audio']:.1f}; on non-zero tracks it is {parts.loc['true non-zeros','tree, audio']:.1f} and {parts.loc['true non-zeros','two-step, audio']:.1f}. The two-step model gives {'nearly the same errors as the plain tree on both groups (within 0.2 points)' if abs(parts.loc['true zeros','two-step, audio'] - parts.loc['true zeros','tree, audio']) < 0.2 and abs(parts.loc['true non-zeros','two-step, audio'] - parts.loc['true non-zeros','tree, audio']) < 0.2 else 'a different trade-off, read from the bars'}.", SEC["p"])

# %%
auc_e = roc_auc_score(~zmask, P_pos_e); fpr, tpr, _ = roc_curve(~zmask, P_pos_e)
lo, mid, hi, d_auc = cluster_boot(groups_e, lambda ix: roc_auc_score(~zmask[ix], P_pos_e[ix]) if len(set(zmask[ix])) > 1 else np.nan, N_BOOT)
auc_lo, auc_hi = np.nanpercentile(d_auc, [2.5, 97.5])
fig, axes = plt.subplots(1, 2, figsize=(11, 4)); axes[0].plot(fpr, tpr, color="#e45756"); axes[0].plot([0, 1], [0, 1], color="gray", ls=":"); axes[0].set_xlabel("zeros wrongly called non-zero"); axes[0].set_ylabel("non-zeros correctly called non-zero"); axes[0].set_title(f"AUC {auc_e:.3f}")
cm = np.array([[((P_pos_e < .5) & zmask).sum(), ((P_pos_e >= .5) & zmask).sum()], [((P_pos_e < .5) & ~zmask).sum(), ((P_pos_e >= .5) & ~zmask).sum()]])
axes[1].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1); axes[1].grid(False); axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["says zero", "says non-zero"]); axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(["true zero", "true non-zero"])
for i in range(2):
    for j in range(2): axes[1].text(j, i, f"{cm[i,j]:,}\n({cm[i,j]/cm[i].sum():.0%})", ha="center", va="center")
rep.fig(fig, "zero_classifier_exam", f"Step 1 of the two-step model ranks non-zero tracks above zero tracks with AUC {auc_e:.3f} (95% range {auc_lo:.3f} to {auc_hi:.3f}; 0.5 is a coin flip). At a 0.5 cut-off it recognises {cm[0,0]/cm[0].sum():.0%} of true zeros and keeps {cm[1,1]/cm[1].sum():.0%} of non-zeros.", SEC["p"])
rep.result("EXAM zero-or-not AUC", f"{auc_e:.3f} (95% range {auc_lo:.3f} to {auc_hi:.3f})")

# %%
n_art = te.groupby("group").popularity.transform("size"); bin_ = pd.cut(n_art, [0, 1, 4, 10, 10**6], labels=["1 track", "2 to 4", "5 to 10", "11 or more"])
ea = pd.DataFrame({"bin": bin_, "audio": np.abs(ye - PRED["tree, audio"]), "median": np.abs(ye - PRED["median rule"])}).groupby("bin", observed=True).agg(audio=("audio", "mean"), median=("median", "mean"), n=("audio", "size"))
fig, ax = plt.subplots(figsize=(7, 3.8)); xx = np.arange(len(ea)); ax.bar(xx - .2, ea["median"], .4, label="median rule", color="#bab0ac"); ax.bar(xx + .2, ea["audio"], .4, label="tree, audio", color="#4c78a8"); ax.set_xticks(xx); ax.set_xticklabels([f"{i}\n(n={n:,})" for i, n in zip(ea.index, ea.n)]); ax.set_xlabel("tracks the artist has in the exam"); ax.set_ylabel("typical miss"); ax.legend()
rep.fig(fig, "error_by_artist_size", f"Miss by how many exam tracks the artist has: from {ea.audio.iloc[0]:.1f} (single-track artists) to {ea.audio.iloc[-1]:.1f} ({ea.index[-1]}). The median rule's miss runs {ea['median'].iloc[0]:.1f} to {ea['median'].iloc[-1]:.1f}, so prolific artists are {'harder' if ea.audio.iloc[-1] > ea.audio.iloc[0] else 'easier'} for the audio model.", SEC["p"])

# %% [markdown]
# ## 2. The honest ceiling for popularity
# **Question:** how much of a track's popularity can audio explain at all? The stacked bar splits the spread into the part audio explains, the extra part genre explains, and the rest that these models leave unexplained (candidates the file lacks: artist fame, playlists, release date, marketing).

# %%
r_a = max(0, BOOT["tree, audio"]["r2"]); r_g = max(r_a, BOOT["tree, audio + genre (reference)"]["r2"])
fig, ax = plt.subplots(figsize=(9, 2.8)); ax.barh([0], [r_a], color="#4c78a8", label=f"audio ({r_a:.1%})"); ax.barh([0], [r_g - r_a], left=[r_a], color="#54a24b", label=f"extra from genre ({r_g-r_a:.1%})"); ax.barh([0], [1 - r_g], left=[r_g], color="#e5e5ea", label=f"left unexplained ({1-r_g:.1%})")
ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_xlabel("share of the popularity spread (exam artists)"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.35), ncol=3); ax.grid(False)
rep.fig(fig, "honest_ceiling", f"Audio explains {r_a:.1%} of the popularity spread on unseen artists (range {max(0,BOOT['tree, audio']['r2_lo']):.1%} to {BOOT['tree, audio']['r2_hi']:.1%}). Genre adds {r_g-r_a:.1%} more. {1-r_g:.1%} stays unexplained; artist fame, playlists and release timing are candidates, and none of them is in this file.", SEC["c"])
rep.result("EXAM share of popularity explained by audio", r_a); rep.result("EXAM share explained by audio + genre", r_g)

# %%
# how good can any audio model be? compare against track-level noise: the same song under different ids
tw = dev.groupby("track_key").agg(n=("track_id", "nunique"), m=("popularity", "mean"), s=("popularity", "std")).query("n > 1")
pairs = dev[dev.track_key.isin(tw.index)].drop_duplicates(["track_key", "track_id"]).groupby("track_key").popularity.agg(["first", "last"])
twin_mae = float((pairs["first"] - pairs["last"]).abs().mean()); twin_corr = float(np.corrcoef(pairs["first"], pairs["last"])[0, 1])
fig, ax = plt.subplots(figsize=(5.8, 5.2)); ax.hexbin(pairs["first"], pairs["last"], gridsize=30, bins="log", cmap="Blues", mincnt=1); ax.plot([0, 100], [0, 100], color="gray", lw=1); ax.set_xlabel("popularity of one id"); ax.set_ylabel("popularity of another id of the same song")
rep.fig(fig, "same_song_two_ids", f"For {len(pairs):,} dev songs that exist under two track ids, the two popularity values correlate at {twin_corr:.2f} and differ by {twin_mae:.1f} points on average. That is how much a song's own identity pins popularity down; "
        f"the audio tree's typical miss of {B.mae['tree, audio']:.1f} points on new artists is {'close to' if B.mae['tree, audio'] < 2 * twin_mae else 'well above'} that figure.", SEC["c"])
rep.result("same song two ids popularity correlation (dev)", twin_corr)

# %% [markdown]
# ## 3. What the popularity model uses
# ### Permutation importance and SHAP (two methods)

# %%
rng = np.random.default_rng(0); samp = np.sort(rng.choice(len(te), min(3000, len(te)), replace=False)); Xs_, ys_ = Xe.iloc[samp].reset_index(drop=True), ye[samp]
def perm(predict, X, y, reps=3):
    base = mae(y, predict(X)); out = {}
    for c in X.columns:
        d = []
        for r in range(reps):
            Xp = X.copy(); Xp[c] = np.random.default_rng(r).permutation(Xp[c].values); d.append(mae(y, predict(Xp)) - base)
        out[c] = np.mean(d)
    return pd.Series(out)
with stage("permutation popularity", 600):
    pi_plain = perm(m_plain.predict, Xs_, ys_); pi_two = perm(m_two.predict, Xs_, ys_)
import shap
with stage("shap popularity", 600):
    shs = np.sort(rng.choice(len(te), min(2000, len(te)), replace=False)); Xsh = Xe.iloc[shs]
    expl = shap.TreeExplainer(m_plain); sv = expl.shap_values(Xsh)
shap_imp = pd.Series(np.abs(sv).mean(0), index=AUDIO)
rho_pi = stats.spearmanr(pi_plain.reindex(AUDIO), shap_imp.reindex(AUDIO))[0]
order_ = pi_plain.sort_values().index
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
axes[0].barh(order_, pi_plain[order_], color="#4c78a8", label="plain tree"); axes[0].barh(order_, pi_two[order_], color="#e45756", alpha=.5, label="two-step"); axes[0].set_xlabel("typical miss gets worse by this many points\nwhen the column is shuffled"); axes[0].legend(loc="lower right"); axes[0].set_title("Permutation importance")
axes[1].barh(order_, shap_imp[order_], color="#54a24b"); axes[1].set_xlabel("average size of the column's push on a prediction (points)"); axes[1].set_title("SHAP importance (plain tree)")
top_pi, top_sh = pi_plain.idxmax(), shap_imp.idxmax()
rep.fig(fig, "importance_two_methods", f"Permutation importance ranks {top_pi} first (shuffling it costs {pi_plain.max():.2f} points) and SHAP ranks {top_sh} first (average push {shap_imp.max():.2f} points); the two rankings {'agree' if rho_pi > .6 else 'only partly agree'} (rank correlation {rho_pi:.2f}). "
        f"The top three by permutation are {', '.join(pi_plain.sort_values(ascending=False).index[:3])}; by SHAP {', '.join(shap_imp.sort_values(ascending=False).index[:3])}.", SEC["i"])
rep.result("popularity importance agreement (permutation vs SHAP, rank correlation)", rho_pi)

# %%
plt.figure(figsize=(8, 5.5)); shap.summary_plot(sv, Xsh, show=False, max_display=14, plot_size=None); fig = plt.gcf()
rep.fig(fig, "shap_beeswarm_popularity", f"Each dot is one exam track. Colour is the column's value (red high, blue low) and position is its push on predicted popularity. The widest spread is {top_sh}; for it high values push {'up' if np.corrcoef(Xsh[top_sh].fillna(Xsh[top_sh].median()), sv[:, AUDIO.index(top_sh)])[0,1] > 0 else 'down'} (correlation of value with push {np.corrcoef(Xsh[top_sh].fillna(Xsh[top_sh].median()), sv[:, AUDIO.index(top_sh)])[0,1]:+.2f}).", SEC["i"])

# %%
top4 = shap_imp.sort_values(ascending=False).index[:4]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, c in zip(axes, top4):
    ax.scatter(Xsh[c], sv[:, AUDIO.index(c)], s=5, alpha=.4, color="#4c78a8"); ax.axhline(0, color="gray", lw=.8); ax.set_xlabel(c)
    q = pd.DataFrame({"x": Xsh[c].values, "s": sv[:, AUDIO.index(c)]}).dropna(); q["b"] = pd.qcut(q.x, 12, duplicates="drop"); g = q.groupby("b", observed=True).mean(); ax.plot(g.x, g.s, color="#e45756", lw=2)
axes[0].set_ylabel("push on predicted popularity")
SWING = max(float(pd.DataFrame({'x': Xsh[c].values, 's': sv[:, AUDIO.index(c)]}).dropna().assign(b=lambda q: pd.qcut(q.x, 12, duplicates='drop')).groupby('b', observed=True).s.mean().agg(lambda s_: s_.max() - s_.min())) for c in top4)
rep.fig(fig, "shap_dependence_top4", f"Push on predicted popularity against value for the four columns with the largest SHAP importance ({', '.join(top4)}). The red curves swing by {SWING:.2f} points at most, {'a small movement' if SWING < 5 else 'a visible movement'} on a 0 to 100 scale.", SEC["i"])

# %% [markdown]
# ### Partial dependence: the feature-effect story
# Each thin line is one track (ICE), the thick line is their average (PDP). The dashed line is the same curve from the two-step model.

# %%
feats = ["danceability", "energy", "loudness", "speechiness"]; Xp0 = Xe.iloc[np.sort(rng.choice(len(te), min(1000, len(te)), replace=False))].reset_index(drop=True)
def pdp(model, c, grid):
    out = np.zeros((len(Xp0), len(grid)))
    for j, v in enumerate(grid):
        Xt = Xp0.copy(); Xt[c] = v; out[:, j] = model.predict(Xt)
    return out
fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), sharey=True); effect = {}
for ax, c in zip(axes, feats):
    grid = np.linspace(Xe[c].quantile(.02), Xe[c].quantile(.98), 20); ice = pdp(m_plain, c, grid); ice2 = pdp(m_two, c, grid)
    for l in ice[:80]: ax.plot(grid, l, color="#4c78a8", alpha=.07, lw=.8)
    ax.plot(grid, ice.mean(0), color="#1f3a5f", lw=2.5, label="plain tree"); ax.plot(grid, ice2.mean(0), color="#e45756", lw=2, ls="--", label="two-step"); ax.set_xlabel(c)
    effect[c] = (ice.mean(0)[-1] - ice.mean(0)[0], ice.mean(0).max() - ice.mean(0).min(), grid[0], grid[-1])
axes[0].set_ylabel("average predicted popularity"); axes[0].legend(fontsize=8)
rep.fig(fig, "partial_dependence_four", f"Moving one column across its range changes the average prediction by {effect['danceability'][0]:+.1f} points for danceability, {effect['energy'][0]:+.1f} for energy, {effect['loudness'][0]:+.1f} for loudness and {effect['speechiness'][0]:+.1f} for speechiness (2nd to 98th percentile). "
        f"The largest swing of the four is {max(effect, key=lambda k: effect[k][1])} ({max(v[1] for v in effect.values()):.1f} points) on a 0 to 100 scale.", SEC["i"])
for c in feats: rep.result(f"popularity effect over range: {c}", f"{effect[c][0]:+.2f} points from {effect[c][2]:.2f} to {effect[c][3]:.2f}")

# %%
fams_show = ["electronic", "urban", "calm", "kids_fun", "rock", "classical_jazz"]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), sharey=False); swings = {}
gfeat = m_gen.booster_.feature_name()
for ax, c in zip(axes, feats):
    grid = np.linspace(Xe[c].quantile(.02), Xe[c].quantile(.98), 15)
    for f in fams_show:
        sub = Xeg[te.family.values == f]
        if len(sub) < 30: continue
        sub = sub.iloc[:300].reset_index(drop=True); curve = []
        for v in grid:
            Xt = sub.copy(); Xt[c] = v; curve.append(m_gen.predict(Xt).mean())
        ax.plot(grid, curve, color=COLORS[f], label=f, lw=2); swings[(f, c)] = curve[-1] - curve[0]
    ax.set_xlabel(c)
axes[0].set_ylabel("average predicted popularity"); axes[0].legend(fontsize=7)
sw = pd.Series(swings); big = sw.abs().idxmax()
rep.fig(fig, "partial_dependence_by_family", f"The audio-plus-genre model, one line per family. The biggest within-family swing is {big[0]} on {big[1]} ({sw[big]:+.1f} points); the lines sit at different heights because genre sets the base level, and their slopes {'differ by family' if sw.abs().max() > 2 * sw.abs().median() else 'are similar across families'}.", SEC["i"])

# %% [markdown]
# ## 4. Genre on the exam
# Trained once on every dev row. Models: blind guess, nearest average sound (the dumb rule), flat boosted trees and family-then-genre boosted trees, with the settings chosen in notebook 02.

# %%
GEN = sorted(dev.track_genre.unique()); GIDX = {g: i for i, g in enumerate(GEN)}; NG = len(GEN)
fam_of_idx = np.array([FAMILY_OF[g] for g in GEN]); Xg, Xge = X_audio(dev), X_audio(exam)
yg = dev.track_genre.map(GIDX).values; yge = exam.track_genre.map(GIDX).values
sets_all = pd.concat([dev, exam]).groupby("track_id").track_genre.agg(set); sets_e = exam.track_id.map(sets_all).values
with stage("fit genre", 2400):
    t0 = time.time(); flat = FlatGenre(GEN, **GP).fit(Xg, np.array(GEN)[yg]); t_flat = time.time() - t0
    t0 = time.time(); hier = HierGenre(GEN, FAMILY_OF, **GP).fit(Xg, np.array(GEN)[yg], dev.family.values); t_hier = time.time() - t0
sc = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xg); Zg, Zge = sc.transform(Xg), sc.transform(Xge)
C = np.vstack([Zg[yg == k].mean(0) for k in range(NG)]); dd_ = ((Zge[:, None, :] - C[None]) ** 2).sum(-1); e = np.exp(-(dd_ - dd_.min(1, keepdims=True))); P_cent = e / e.sum(1, keepdims=True)
GP_ = {"nearest average sound": P_cent, "flat boosted trees": flat.proba(Xge), "family then genre": hier.proba(Xge)}
groups_g = exam.group.values
def gm(P, ix):
    pred = P[ix].argmax(1); return dict(top1=float((pred == yge[ix]).mean()), top3=topk(P[ix], yge[ix], 3), top5=topk(P[ix], yge[ix], 5), any1=any_label_top1(pred, sets_e[ix], GEN),
                                         f1=macro_f1(yge[ix], pred, NG), fam=float((fam_of_idx[pred] == fam_of_idx[yge[ix]]).mean()))
allix = np.arange(len(exam)); GEX = {}
for nm, P in GP_.items():
    pt = gm(P, allix); GEX[nm] = pt | {"d_top1": cluster_boot(groups_g, lambda ix, P=P: gm(P, ix)["top1"], N_BOOT)[3], "d_top5": cluster_boot(groups_g, lambda ix, P=P: gm(P, ix)["top5"], N_BOOT)[3]}
GT = pd.DataFrame({k: {m: v for m, v in d.items() if not m.startswith("d_")} for k, d in GEX.items()}).T; print(GT.round(3))
for k, d in GEX.items():
    lo, hi = np.percentile(d["d_top1"], [2.5, 97.5]); rep.result(f"EXAM genre top-1: {k}", f"{d['top1']:.3f} (95% range {lo:.3f} to {hi:.3f})")
    lo, hi = np.percentile(d["d_top5"], [2.5, 97.5]); rep.result(f"EXAM genre top-5: {k}", f"{d['top5']:.3f} (95% range {lo:.3f} to {hi:.3f})")
rep.result("EXAM genre any-label top-1: flat", float(GT.loc["flat boosted trees", "any1"])); rep.result("EXAM genre macro F1: flat", float(GT.loc["flat boosted trees", "f1"]))

# %%
fig, ax = plt.subplots(figsize=(10, 4.4)); w = .26; yy = np.arange(len(GT)); names = list(GT.index)
for i, (c, col) in enumerate((("top1", "#4c78a8"), ("top3", "#72b7b2"), ("top5", "#54a24b"))):
    lo = np.array([np.percentile(GEX[n]["d_" + c] if c != "top3" else GEX[n]["d_top1"], 2.5) if c != "top3" else np.nan for n in names]); hi = np.array([np.percentile(GEX[n]["d_" + c], 97.5) if c != "top3" else np.nan for n in names])
    err = None if c == "top3" else [GT[c].values - lo, hi - GT[c].values]
    ax.barh(yy + (i - 1) * w, GT[c], w, xerr=err, label=c.replace("top", "top-"), color=col)
ax.set_yticks(yy); ax.set_yticklabels(names); ax.axvline(1 / NG, color="gray", ls=":"); ax.set_xlabel("accuracy on exam artists (dotted = blind guess; whiskers = 95% range)"); ax.legend(loc="lower right")
bn = GT.top1.idxmax()
rep.fig(fig, "exam_genre_scores", f"On unseen artists the best top-1 accuracy is {GT.top1.max():.1%} ({bn}) against {1/NG:.1%} for a blind guess and {GT.loc['nearest average sound','top1']:.1%} for the nearest-average-sound rule. Top-3 reaches {GT.top3.max():.1%} and top-5 {GT.top5.max():.1%}.", SEC["g"])

# %%
dfl = GEX["family then genre"]["d_top1"] - GEX["flat boosted trees"]["d_top1"]; dfl5 = GEX["family then genre"]["d_top5"] - GEX["flat boosted trees"]["d_top5"]
lo1, hi1 = np.percentile(dfl, [2.5, 97.5]); lo5, hi5 = np.percentile(dfl5, [2.5, 97.5])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6)); axes[0].hist(dfl, bins=30, color="#e45756"); axes[1].hist(dfl5, bins=30, color="#4c78a8")
for ax, t in zip(axes, ("top-1", "top-5")): ax.axvline(0, color="k"); ax.set_xlabel(f"family-first minus flat, {t} accuracy"); ax.set_title(f"{t}, over bootstrap redraws")
d1 = GT.top1["family then genre"] - GT.top1["flat boosted trees"]; d5 = GT.top5["family then genre"] - GT.top5["flat boosted trees"]
rep.fig(fig, "hier_vs_flat_exam", f"Family-first minus flat on the exam: top-1 {d1:+.3f} (95% range {lo1:+.3f} to {hi1:+.3f}) and top-5 {d5:+.3f} (range {lo5:+.3f} to {hi5:+.3f}). "
        f"{'The top-1 range excludes zero' if (lo1 > 0 or hi1 < 0) else 'The top-1 range includes zero, so neither design wins on exact accuracy'}; training took {t_hier:.0f} s for family-first and {t_flat:.0f} s for flat.", SEC["g"])
rep.result("EXAM hierarchy minus flat top-1", f"{d1:+.3f} (95% range {lo1:+.3f} to {hi1:+.3f})")

# %%
best = "family then genre" if GT.top1["family then genre"] >= GT.top1["flat boosted trees"] else "flat boosted trees"; Pb = GP_[best]
ks_ = np.arange(1, 16); curves = np.array([[topk(Pb[ix], yge[ix], k) for k in ks_] for ix in [np.concatenate([np.where(groups_g == g)[0] for g in np.random.default_rng(s).choice(np.unique(groups_g), len(np.unique(groups_g)))]) for s in range(min(N_BOOT, 40))]])
fig, ax = plt.subplots(figsize=(7.5, 4.2)); mean_c = np.array([topk(Pb, yge, k) for k in ks_])
ax.fill_between(ks_, np.percentile(curves, 2.5, 0), np.percentile(curves, 97.5, 0), alpha=.25, color="#4c78a8"); ax.plot(ks_, mean_c, "o-", color="#4c78a8", label=best); ax.plot(ks_, ks_ / NG, ":", color="k", label="blind guess"); ax.set_xlabel("k (true genre among the k best guesses)"); ax.set_ylabel("accuracy"); ax.legend()
rep.fig(fig, "topk_curve_exam", f"With 5 guesses the model finds the true genre for {mean_c[4]:.1%} of exam tracks, with 10 guesses {mean_c[9]:.1%} and with 15 {mean_c[14]:.1%} (blind guessing at 15: {15/NG:.1%}). Shaded band is the 95% range over artist redraws.", SEC["g"])

# %%
exact, anyl = GT.loc[best, "top1"], GT.loc[best, "any1"]
nG = exam.groupby("track_id").track_genre.transform("nunique").values; pred_b = Pb.argmax(1); ok = pred_b == yge
by_n = pd.Series(ok).groupby(np.clip(nG, 1, 3)).mean()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8)); axes[0].bar(["exact genre", "any genre the\ntrack is listed under"], [exact, anyl], color=["#4c78a8", "#72b7b2"]); axes[0].set_ylabel("top-1 accuracy")
for i, v in enumerate([exact, anyl]): axes[0].text(i, v, f"{v:.1%}", ha="center", va="bottom")
axes[1].bar(["1 genre", "2 genres", "3 or more"], by_n.values, color="#f58518"); axes[1].set_xlabel("genres the exam track is listed under"); axes[1].set_ylabel("exact top-1 accuracy")
rep.fig(fig, "any_label_score", f"Counting any listed genre as correct lifts top-1 from {exact:.1%} to {anyl:.1%}. Exact accuracy is {by_n.iloc[0]:.1%} for tracks listed under a single genre and {by_n.iloc[-1]:.1%} for tracks listed under 3 or more, where the row's label is only one of several right answers.", SEC["g"])
rep.result("EXAM genre any-label top-1", anyl)

# %%
f1e = pd.Series(f1_score(yge, pred_b, average=None, labels=list(range(NG)), zero_division=0), index=GEN).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(12, 9), sharex=True); half = (NG + 1) // 2
for ax, part in zip(axes, (f1e.iloc[:half], f1e.iloc[half:])):
    ax.barh(part.index, part.values, color=[COLORS[FAMILY_OF[g]] for g in part.index]); ax.set_xlabel("F1 score on exam artists (1 = perfect)"); ax.tick_params(axis="y", labelsize=6.5)
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[f]) for f in FAMILIES]; axes[0].legend(handles, list(FAMILIES), fontsize=7, loc="lower right")
rep.fig(fig, "per_genre_f1_exam", f"All {NG} genres ranked. Best: {', '.join(f1e.index[-3:][::-1])} (F1 {f1e.iloc[-1]:.2f} to {f1e.iloc[-3]:.2f}). Worst: {', '.join(f1e.index[:3])} (F1 {f1e.iloc[0]:.2f} to {f1e.iloc[2]:.2f}). {int((f1e < .05).sum())} genres score under 0.05 and {int((f1e > .3).sum())} score above 0.3.", SEC["g"])
fam_f1 = pd.Series({f: f1e[[g for g in GEN if FAMILY_OF[g] == f]].mean() for f in FAMILIES}).sort_values()
rep.result("EXAM genre: best genre by F1", f"{f1e.index[-1]} ({f1e.iloc[-1]:.2f})"); rep.result("EXAM genre: worst genre by F1", f"{f1e.index[0]} ({f1e.iloc[0]:.2f})")

# %% [markdown]
# ## 5. Genre neighbours and mistakes
# The family confusion shows where whole families get mixed up. The genre-pair confusion shows which two genres are mistaken for each other, and the last figure checks whether those mix-ups are the pairs that sound alike in notebook 01's map.

# %%
fam_i = {f: i for i, f in enumerate(FAMILIES)}; cmf = np.zeros((len(FAMILIES),) * 2)
for t, p in zip(fam_of_idx[yge], fam_of_idx[pred_b]): cmf[fam_i[t], fam_i[p]] += 1
cmn = cmf / cmf.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.8, 6.8)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1); ax.grid(False); ax.set_xticks(range(len(FAMILIES))); ax.set_xticklabels(FAMILIES, rotation=60, ha="right"); ax.set_yticks(range(len(FAMILIES))); ax.set_yticklabels(FAMILIES); ax.set_xlabel("predicted family"); ax.set_ylabel("true family"); fig.colorbar(im, label="share of the true family")
for i in range(len(FAMILIES)):
    for j in range(len(FAMILIES)):
        if cmn[i, j] > .07: ax.text(j, i, f"{cmn[i,j]:.0%}", ha="center", va="center", fontsize=7, color="w" if cmn[i, j] > .5 else "k")
off = cmn.copy(); np.fill_diagonal(off, 0); i, j = np.unravel_index(off.argmax(), off.shape); fam_acc = float((fam_of_idx[pred_b] == fam_of_idx[yge]).mean())
rep.fig(fig, "family_confusion_exam", f"Family-level confusion on the exam. The family is right for {fam_acc:.1%} of tracks (a guess by family size alone gives {float((pd.Series(fam_of_idx[yge]).value_counts(normalize=True)**2).sum()):.1%}). Biggest mix-up: true {list(FAMILIES)[i]} called {list(FAMILIES)[j]} ({off[i,j]:.0%}); best recognised: {list(FAMILIES)[int(np.diag(cmn).argmax())]} ({np.diag(cmn).max():.0%}).", SEC["n"])
rep.result("EXAM family accuracy", fam_acc)

# %%
cmg = pd.crosstab(yge, pred_b).reindex(index=range(NG), columns=range(NG), fill_value=0).values.astype(float); rate = cmg / cmg.sum(1, keepdims=True); np.fill_diagonal(rate, 0)
iu = np.dstack(np.unravel_index(np.argsort(-rate.ravel())[:25], rate.shape))[0]
lab = [f"{GEN[a]}  ->  {GEN[b]}" for a, b in iu]; vals = [rate[a, b] for a, b in iu]; cross = [FAMILY_OF[GEN[a]] != FAMILY_OF[GEN[b]] for a, b in iu]
fig, ax = plt.subplots(figsize=(8.5, 7)); ax.barh(lab[::-1], vals[::-1], color=["#e45756" if c else "#4c78a8" for c in cross[::-1]]); ax.set_xlabel("share of the true genre's exam tracks called the other genre (red = crosses family lines)")
rep.fig(fig, "genre_pair_confusions", f"The most common single mix-up is {lab[0].replace('  ->  ', ' called ')} ({vals[0]:.0%} of {GEN[iu[0][0]]} tracks). {sum(not c for c in cross)} of the 25 biggest mix-ups stay inside a family and {sum(cross)} cross a family line.", SEC["n"])
rep.result("EXAM top genre mix-up", f"{lab[0]} ({vals[0]:.0%})")

# %%
Zc = (dev[GEO] - dev[GEO].mean()) / dev[GEO].std(); cent = Zc.fillna(0).groupby(dev.track_genre).mean().reindex(GEN)
Dc = np.sqrt(((cent.values[:, None] - cent.values[None]) ** 2).sum(-1)); iu2 = np.triu_indices(NG, 1)
sym = (rate + rate.T)[iu2]; dist = Dc[iu2]; keep = sym > 0
rho_d = stats.spearmanr(dist[keep], sym[keep])[0] if keep.sum() > 10 else np.nan
fig, ax = plt.subplots(figsize=(7, 4.8)); ax.hexbin(dist[keep], sym[keep], gridsize=35, bins="log", cmap="Blues", mincnt=1, yscale="log"); ax.set_xlabel("sound distance between the two genres (notebook 01)"); ax.set_ylabel("mix-up rate between the two (both directions, log)")
rep.fig(fig, "confusion_vs_sound_distance", f"{'Genre pairs that sound close are mistaken for each other more often' if rho_d < -.2 else 'Sound distance explains little of which genres get mixed up'}: rank correlation between sound distance and mix-up rate is {rho_d:+.2f} over {int(keep.sum()):,} pairs with at least one mix-up. {'The map in notebook 01 foretells the mistakes.' if rho_d < -.2 else 'The link is weak.'}", SEC["n"])
rep.result("EXAM mix-ups vs sound distance (rank correlation)", rho_d)

# %%
nearest = np.sort(Dc + np.eye(NG) * 1e9, 1)[:, 0]; rec5 = np.array([topk(Pb[yge == k], np.full((yge == k).sum(), k), 5) if (yge == k).sum() else np.nan for k in range(NG)])
msk = ~np.isnan(rec5); rho_n = stats.spearmanr(nearest[msk], rec5[msk])[0]
fig, ax = plt.subplots(figsize=(7.5, 5)); ax.scatter(nearest[msk], rec5[msk], c=[COLORS[FAMILY_OF[g]] for g, m in zip(GEN, msk) if m], s=22)
for row, k in enumerate(np.argsort(-rec5)[:3].tolist() + np.argsort(rec5)[:3][::-1].tolist()):
    ax.annotate(GEN[k], (nearest[k], rec5[k]), xytext=(0.62, 0.95 - 0.06 * row if row < 3 else 0.2 - 0.06 * (row - 3)), textcoords="axes fraction", fontsize=7, arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
ax.set_xlabel("distance to the genre's nearest neighbour in sound"); ax.set_ylabel("share of its exam tracks found in the top 5")
rep.fig(fig, "isolation_vs_recall", f"{'Genres with a close neighbour are harder to find' if rho_n > .2 else 'A close neighbour does not clearly make a genre harder to find'}: rank correlation between nearest-neighbour distance and top-5 recall is {rho_n:+.2f}. The best top-5 recall is {np.nanmax(rec5):.0%} ({GEN[int(np.nanargmax(rec5))]}); the worst is {np.nanmin(rec5):.0%} ({GEN[int(np.nanargmin(rec5))]}).", SEC["n"])

# %%
conf = Pb.max(1); bins_ = pd.qcut(conf, 10, duplicates="drop"); rel = pd.DataFrame({"c": conf, "ok": ok, "b": bins_}).groupby("b", observed=True).mean()
fig, ax = plt.subplots(figsize=(6, 4.6)); ax.plot(rel.c, rel.ok, "o-", color="#4c78a8"); ax.plot([0, rel.c.max()], [0, rel.c.max()], ":", color="gray"); ax.set_xlabel("the model's chance for its top pick (average in the tenth)"); ax.set_ylabel("how often that pick is right")
rep.fig(fig, "genre_confidence_calibration", f"Tracks sorted into tenths by the model's confidence: the least confident tenth is right {rel.ok.iloc[0]:.1%} of the time and the most confident {rel.ok.iloc[-1]:.1%}. The dotted line is perfect honesty; the model's stated chance runs {'above' if (rel.c > rel.ok).mean() > .5 else 'below'} the real hit rate in {max((rel.c > rel.ok).mean(), (rel.c < rel.ok).mean()):.0%} of tenths.", SEC["n"])

# %%
fam_acc_f = pd.Series({f: (pred_b == yge)[fam_of_idx[yge] == f].mean() for f in FAMILIES}); fam_fl = pd.Series({f: (GP_["flat boosted trees"].argmax(1) == yge)[fam_of_idx[yge] == f].mean() for f in FAMILIES}); fam_hi = pd.Series({f: (GP_["family then genre"].argmax(1) == yge)[fam_of_idx[yge] == f].mean() for f in FAMILIES})
fig, ax = plt.subplots(figsize=(10, 3.8)); xx = np.arange(len(FAMILIES)); ax.bar(xx - .2, fam_fl, .4, label="flat", color="#4c78a8"); ax.bar(xx + .2, fam_hi, .4, label="family first", color="#e45756"); ax.set_xticks(xx); ax.set_xticklabels(FAMILIES, rotation=30, ha="right"); ax.set_ylabel("exact genre accuracy inside the family"); ax.legend()
rep.fig(fig, "genre_accuracy_by_family_exam", f"Exact genre accuracy by true family: family-first is ahead in {int((fam_hi > fam_fl).sum())} of {len(FAMILIES)} families. Best family: {fam_fl.idxmax() if fam_fl.max() >= fam_hi.max() else fam_hi.idxmax()} ({max(fam_fl.max(), fam_hi.max()):.0%}); worst: {fam_fl.idxmin() if fam_fl.min() <= fam_hi.min() else fam_hi.idxmin()} ({min(fam_fl.min(), fam_hi.min()):.0%}).", SEC["n"])

# %% [markdown]
# ## 6. What the genre model uses

# %%
sidx = np.sort(rng.choice(len(exam), min(3000, len(exam)), replace=False)); Xs2, ys2 = Xge.iloc[sidx].reset_index(drop=True), yge[sidx]
def perm_acc(predict, X, y, reps=3):
    base = (predict(X) == y).mean(); out = {}
    for c in X.columns:
        d = []
        for r in range(reps):
            Xp = X.copy(); Xp[c] = np.random.default_rng(r).permutation(Xp[c].values); d.append(base - (predict(Xp) == y).mean())
        out[c] = np.mean(d)
    return pd.Series(out)
with stage("permutation genre", 900):
    Pb_model = hier if best == "family then genre" else flat
    pg = perm_acc(lambda X: Pb_model.proba(X).argmax(1), Xs2, ys2)
with stage("shap family model", 900):
    shs2 = np.sort(rng.choice(len(exam), min(2000, len(exam)), replace=False)); Xsh2 = Xge.iloc[shs2]
    sv2 = shap.TreeExplainer(hier.f).shap_values(Xsh2)
    sv2 = np.stack(sv2, -1) if isinstance(sv2, list) else sv2
imp_f = pd.DataFrame(np.abs(sv2).mean(0), index=AUDIO, columns=hier.f.classes_)
shap_g = imp_f.mean(1); rho_g = stats.spearmanr(pg.reindex(AUDIO), shap_g.reindex(AUDIO))[0]
o = pg.sort_values().index; fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
axes[0].barh(o, pg[o], color="#4c78a8"); axes[0].set_xlabel("top-1 accuracy lost when the column is shuffled"); axes[0].set_title(f"Permutation importance ({best})"); axes[1].barh(o, shap_g[o], color="#54a24b"); axes[1].set_xlabel("average push on the family model's probabilities"); axes[1].set_title("SHAP importance (family model)")
rep.fig(fig, "importance_genre_two_methods", f"For genre, shuffling {pg.idxmax()} costs the most ({pg.max():.1%} of accuracy) and SHAP on the family model ranks {shap_g.idxmax()} first; the two rankings {'agree' if rho_g > .6 else 'only partly agree'} (rank correlation {rho_g:.2f}). Shuffling the least useful column ({pg.idxmin()}) costs {pg.min():.1%}.", SEC["j"])
rep.result("genre importance agreement (permutation vs SHAP, rank correlation)", rho_g)

# %%
nrm = imp_f / imp_f.sum(0)
fig, ax = plt.subplots(figsize=(9.5, 5.5)); im = ax.imshow(nrm.values.T, cmap="YlOrRd", aspect="auto"); ax.grid(False); ax.set_xticks(range(len(AUDIO))); ax.set_xticklabels(AUDIO, rotation=60, ha="right"); ax.set_yticks(range(nrm.shape[1])); ax.set_yticklabels(nrm.columns); fig.colorbar(im, label="share of the family's total SHAP importance")
r_, c_ = np.unravel_index(nrm.values.T.argmax(), nrm.values.T.shape)
rep.fig(fig, "shap_family_by_feature", f"What identifies each family. The strongest single link is {nrm.columns[r_]} on {AUDIO[c_]} ({nrm.values.T[r_, c_]:.0%} of that family's importance). The family leaning most on speechiness is {nrm.columns[nrm.loc['speechiness'].argmax()]} ({nrm.loc['speechiness'].max():.0%} of its importance); the one leaning most on acousticness is {nrm.columns[nrm.loc['acousticness'].argmax()]} ({nrm.loc['acousticness'].max():.0%}).", SEC["j"])

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), sharey=True); Xg0 = Xge.iloc[np.sort(rng.choice(len(exam), min(1500, len(exam)), replace=False))].reset_index(drop=True); pk = {}
fam_idx = list(hier.fams)
for ax, c in zip(axes, feats):
    grid = np.linspace(Xge[c].quantile(.02), Xge[c].quantile(.98), 14); curves = []
    for v in grid:
        Xt = Xg0.copy(); Xt[c] = v; curves.append(hier.family_proba(Xt).mean(0))
    curves = np.array(curves)
    for k, f in enumerate(fam_idx): ax.plot(grid, curves[:, k], color=COLORS[f], lw=2, label=f); pk[(f, c)] = curves[:, k].max() - curves[:, k].min()
    ax.set_xlabel(c)
axes[0].set_ylabel("average predicted chance of the family"); axes[0].legend(fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(2.1, -0.18), frameon=False)
ps = pd.Series(pk); bg = ps.idxmax()
rep.fig(fig, "partial_dependence_genre_families", f"Average predicted chance of each family as one column moves. The biggest swing is {bg[0]} on {bg[1]} (a spread of {ps[bg]:.2f} in probability across the range). Speechiness moves {max(ps[(f,'speechiness')] for f in fam_idx):.2f} at most, danceability {max(ps[(f,'danceability')] for f in fam_idx):.2f}, energy {max(ps[(f,'energy')] for f in fam_idx):.2f}, loudness {max(ps[(f,'loudness')] for f in fam_idx):.2f}.", SEC["j"])

# %% [markdown]
# ## 7. Summary and what was not done

# %%
summary = [
 f"Popularity, exam artists: audio-only tree misses by {B.mae['tree, audio']:.1f} points against {B.mae['median rule']:.1f} for the median rule; share explained {B.r2['tree, audio']:.1%}.",
 f"Popularity ceiling: audio + genre explains {r_g:.1%}; {1-r_g:.1%} stays unexplained.",
 f"Two-step against plain tree: R2 difference {BOOT['two-step, audio']['r2']-BOOT['tree, audio']['r2']:+.4f}, range {lo_r:+.4f} to {hi_r:+.4f}.",
 f"Genre, exam artists: top-1 {GT.top1.max():.1%} ({bn}), top-5 {GT.top5.max():.1%}, any-label top-1 {GT.loc[bn,'any1']:.1%}; family right for {fam_acc:.1%}.",
 f"Family-first minus flat: top-1 {d1:+.3f} (range {lo1:+.3f} to {hi1:+.3f}).",
 f"Genre mix-ups follow sound distance with rank correlation {rho_d:+.2f}.",
]
for sline in summary: print("-", sline)
rep.result("EXAM summary", " | ".join(summary)); print(f"\n{rep.count()} figures in total")

# %% [markdown]
# **Limits, in plain words.**
# * Popularity is a snapshot of one moment, so part of what the models miss is timing.
# * The file has no artist fame, release date or playlist data; those are the likely missing pieces for popularity.
# * Genre labels come from a sampling design, so one song can carry several valid labels; the any-label score reflects that.
# * The genre families are my own grouping; other groupings would change the family-level numbers but not the exact-genre numbers.
# * The exam holds about 20% of artists; the bootstrap ranges show how much that single draw can move each number.
