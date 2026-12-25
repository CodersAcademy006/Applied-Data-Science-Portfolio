# %% [markdown]
# # Spotify Tracks, part 2: validation that matches real use, baselines, experiments
#
# **What this notebook decides.** Everything here uses the dev artists only; the exam stays closed until notebook 03.
#
# **Plan**
# 1. *Leakage first.* The same song lives under several rows and ids, and one artist has many songs. I measure how much a random split flatters a model compared with a split by artist. The artist split is then used for everything that follows, because a new track on Spotify usually comes from an artist the model has never seen.
# 2. *Popularity.* Dumb rules first. Then one plain regressor against a two-step model (is popularity above zero? if yes, how high?). Then what genre adds, what each group of audio columns adds, tuning, and how much more data would help.
# 3. *Genre.* Dumb rules first (nearest average sound). Then ordinary models, then a flat 114-way model against a two-step one (pick the family, then the genre inside it). Scores include top-3 and top-5, because neighbouring genres sound alike.
#
# **Words used here**
# * **Fold**: the data is cut into 3 parts by artist; each part is used once as the test and the other two as training. Reported as mean plus or minus the spread over the 3 folds.
# * **MAE** (typical miss): the average distance between predicted and true popularity, in points on the 0 to 100 scale. Lower is better.
# * **R2** ("share explained"): 1 means perfect, 0 means no better than always guessing the average, below 0 means worse than that.
# * **Top-k accuracy**: the true genre is among the model's k best guesses.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
from reportkit import Report, stage
from data import prepare, tracks_table, artist_sample, SMOKE, REPORT_DIR, AUDIO, FEATURE_GROUPS, JOBS, DATA
from families import FAMILY_OF, FAMILIES, COLORS
from features import X_audio, X_with
from models import *
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report(REPORT_DIR)
rows, log, dev, exam = prepare()
tr = tracks_table(dev)
SEC = {"l": "6. Leakage: random split against artist split", "p": "7. Popularity models", "g": "8. Genre models"}
FR = 1.0 if SMOKE else .25        # share of artists used for popularity experiments
FRG = 1.0 if SMOKE else .15       # share of artists used for genre experiments (114 classes cost more)
CHOSEN = DATA / ("chosen_smoke.json" if SMOKE else "chosen.json"); chosen = {}
ms = lambda df, c: f"{df[c].mean():.2f} +/- {df[c].std():.2f}"
print(len(dev), "dev rows", len(tr), "dev tracks | popularity share", FR, "genre share", FRG)

# %% [markdown]
# ## 1. How much does a random split flatter a model?
# **Why:** a model that has seen one copy of a song (or another song by the same artist) can answer by memory. I grade the same model three ways: random rows, whole songs held out together, whole artists held out together. The gap between them is the size of the leak.
#
# For popularity the model is a gradient-boosted tree model (LightGBM) and for genre an Extra Trees forest, which is good at remembering near-identical rows.

# %%
sub = artist_sample(dev, FR, "leak").reset_index(drop=True)
Xs, ys = X_audio(sub), sub.popularity
folds = {"random rows": random_folds(len(sub)),
         "whole songs together": group_folds(sub.track_key.values),
         "whole artists together": group_folds(sub.group.values)}
def twin_share(fl):
    out = []
    for tr_, va_ in fl:
        seen = set(sub.track_key.values[tr_]); out.append(np.mean([k in seen for k in sub.track_key.values[va_]]))
    return float(np.mean(out))
def artist_share(fl):
    out = []
    for tr_, va_ in fl:
        seen = set(sub.group.values[tr_]); out.append(np.mean([k in seen for k in sub.group.values[va_]]))
    return float(np.mean(out))
leak = {}
Xi = Xs.fillna(Xs.median())
gens = sorted(dev.track_genre.unique()); gidx = {g: i for i, g in enumerate(gens)}; sub_gi = sub.track_genre.map(gidx).values
for name, fl in folds.items():
    with stage(f"leak {name}", 600):
        _, t = cv_reg(lambda: lgbr(n_estimators=120), Xs, ys, fl)
        acc = []
        for tr_, va_ in fl:
            m = ExtraTreesClassifier(100, min_samples_leaf=1, n_jobs=JOBS, random_state=0).fit(Xi.iloc[tr_], sub_gi[tr_]); acc.append((m.predict(Xi.iloc[va_]) == sub_gi[va_]).mean())
    leak[name] = dict(r2=t.r2.mean(), mae=t.mae.mean(), acc=float(np.mean(acc)), twin=twin_share(fl), same_artist=artist_share(fl))
L = pd.DataFrame(leak).T; print(L)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8)); cols = ["#e45756", "#f58518", "#4c78a8"]
for ax, (c, ttl) in zip(axes, [("r2", "Popularity: share explained (R2)"), ("acc", "Genre: top-1 accuracy"), ("twin", "Validation rows whose song is also in training")]):
    ax.bar(range(3), L[c], color=cols); ax.set_xticks(range(3)); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in L.index], fontsize=8); ax.set_title(ttl, fontsize=10)
    for i, v in enumerate(L[c]): ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
gap_r2 = L.r2.iloc[0] - L.r2.iloc[2]; gap_acc = L.acc.iloc[0] - L.acc.iloc[2]
rep.fig(fig, "leak_gap", f"The same models score R2 {L.r2.iloc[0]:.2f} on random rows but {L.r2.iloc[2]:.2f} when whole artists are held out, and genre accuracy {L.acc.iloc[0]:.1%} against {L.acc.iloc[2]:.1%}. "
        f"{L.twin.iloc[0]:.0%} of randomly chosen test rows have their song in training; with artist groups that falls to {L.twin.iloc[2]:.0%}. Holding out songs only (middle bar) removes part of the leak ({L.r2.iloc[1]:.2f} and {L.acc.iloc[1]:.1%}).", SEC["l"])
rep.result("leak: popularity R2 random rows", L.r2.iloc[0]); rep.result("leak: popularity R2 artist split", L.r2.iloc[2]); rep.result("leak: genre accuracy random rows", L.acc.iloc[0]); rep.result("leak: genre accuracy artist split", L.acc.iloc[2])

# %%
fig, ax = plt.subplots(figsize=(7, 3.6)); w = .38; xx = np.arange(3)
ax.bar(xx - w/2, L.twin, w, label="same song in training", color="#e45756"); ax.bar(xx + w/2, L.same_artist, w, label="same artist in training", color="#4c78a8")
ax.set_xticks(xx); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in L.index], fontsize=8); ax.set_ylabel("share of test rows"); ax.set_ylim(0, 1.25); ax.legend(loc="upper center", ncol=2)
rep.fig(fig, "what_leaks", f"With random rows {L.same_artist.iloc[0]:.0%} of test rows have a known artist in training. Holding out songs drops the same-song share to {L.twin.iloc[1]:.0%} but the same-artist share stays at {L.same_artist.iloc[1]:.0%}; only the artist split gets both to {L.same_artist.iloc[2]:.0%}.", SEC["l"])

# %% [markdown]
# **Decision.** All validation from here on holds out whole artists (3 folds). Popularity is modelled per track id (copies averaged, because their audio and popularity agree). Genre keeps every row because the same song under two genres is two correct answers, which the any-label score below accounts for.

# %% [markdown]
# ## 2. Popularity: dumb rules first
# **Why:** a model only earns its place by beating the simplest rule. The rules use only what the training part knows.

# %%
trs = artist_sample(tr, FR, "pop").reset_index(drop=True)
y = trs.popularity; PF = group_folds(trs.group.values); n_tr = len(trs)
X0 = X_audio(trs); XF = X_with(trs, family=True); XG = X_with(trs, family=True, genre=True)
POP = {}
def record(name, oof_df, oof=None):
    POP[name] = dict(mae=oof_df.mae.mean(), mae_sd=oof_df.mae.std(), r2=oof_df.r2.mean(), r2_sd=oof_df.r2.std())
    print(f"{name:34s} typical miss {ms(oof_df,'mae')}   share explained {ms(oof_df,'r2')}")
OOF = {}
OOF["average"], t = cv_oof(lambda a, b: np.full(len(b), y.iloc[a].mean()), y, PF); record("always the average", t)
OOF["median"], t = cv_oof(lambda a, b: np.full(len(b), y.iloc[a].median()), y, PF); record("always the median", t)
def genre_mean(col):
    def f(a, b):
        m = y.iloc[a].groupby(trs[col].iloc[a]).mean(); return trs[col].iloc[b].map(m).fillna(y.iloc[a].mean()).values
    return f
OOF["family mean"], t = cv_oof(genre_mean("family"), y, PF); record("average of the family", t)
OOF["genre mean"], t = cv_oof(genre_mean("track_genre"), y, PF); record("average of the genre", t)

# %% [markdown]
# **Note.** The genre average uses a label the model will not have for brand-new tracks in some products. It is a reference point for how much genre matters and sits outside the audio-only comparison.

# %% [markdown]
# ## 3. Popularity: models on audio alone
# **Why these four:** a straight-line model (Ridge) to see if curved effects matter; a tree model fit to the squared miss (the usual choice); the same tree model fit to the absolute miss (aims at the median, which suits a score with a spike at zero); and the two-step model.

# %%
ridge = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
OOF["ridge"], t = cv_reg(ridge, X0, y, PF); record("straight-line (Ridge), audio", t)
OOF["lgb"], t = cv_reg(lambda: lgbr(n_estimators=150), X0, y, PF); record("tree model, squared miss, audio", t)
OOF["lgb_l1"], t = cv_reg(lambda: lgbr(n_estimators=150, objective="l1"), X0, y, PF); record("tree model, absolute miss, audio", t)
def run_hurdle(X):
    om, oc, op, omu = np.zeros(n_tr), np.zeros(n_tr), np.zeros(n_tr), np.zeros(n_tr)
    for a, b in PF:
        h = Hurdle(clf_kw=dict(n_estimators=150), reg_kw=dict(n_estimators=150)).fit(X.iloc[a], y.iloc[a]); p, mu = h.parts(X.iloc[b])
        op[b], omu[b], om[b], oc[b] = p, mu, p * mu, np.where(p >= .5, mu, 0)
    sc = lambda o: pd.DataFrame([{"mae": mae(y.iloc[b], o[b]), "r2": r2(y.iloc[b], o[b])} for _, b in PF])
    return om, oc, op, omu, sc(om), sc(oc)
with stage("hurdle audio", 600):
    OOF["h_mean"], OOF["h_cut"], P_pos, MU, t1, t2 = run_hurdle(X0)
record("two-step, expected value, audio", t1); record("two-step, zero or height, audio", t2)

# %%
S = pd.DataFrame(POP).T.sort_values("mae")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True); cm = {"rule": "#bab0ac", "model": "#4c78a8", "two": "#e45756"}
colr = ["#bab0ac" if n.startswith(("always", "average")) else "#e45756" if "two-step" in n else "#4c78a8" for n in S.index]
axes[0].barh(S.index, S.mae, xerr=S.mae_sd, color=colr); axes[0].set_xlabel("typical miss in popularity points (lower is better)"); axes[0].invert_yaxis()
S2 = S.sort_values("r2", ascending=False); axes[1].barh(S2.index, S2.r2, xerr=S2.r2_sd, color=["#bab0ac" if n.startswith(("always", "average")) else "#e45756" if "two-step" in n else "#4c78a8" for n in S2.index]); axes[1].set_xlabel("share of popularity spread explained (higher is better)")
audio_only = S.loc[[i for i in S.index if "audio" in i]]
best_mae = audio_only.mae.idxmin(); best_r2 = audio_only.r2.idxmax()
rep.fig(fig, "popularity_model_table", f"Among audio-only models the smallest typical miss is {audio_only.mae.min():.1f} points ({best_mae}) and the best share explained is {audio_only.r2.max():.3f} ({best_r2}). "
        f"Always guessing the median misses by {POP['always the median']['mae']:.1f}; the genre average, which uses a label, misses by {POP['average of the genre']['mae']:.1f}. Audio alone moves the typical miss by {POP['always the median']['mae']-audio_only.mae.min():.1f} points from the median rule.", SEC["p"])
for k, v in POP.items(): rep.result(f"popularity cv: {k} (typical miss)", f"{v['mae']:.2f} +/- {v['mae_sd']:.2f}")
rep.result("popularity best audio-only model", best_mae)

# %% [markdown]
# ### Is the two-step model worth it?
# The two-step model first asks "is this track above zero?" (a yes/no model, scored by AUC: the chance it ranks a true non-zero track above a true zero track, 0.5 being a coin flip), then predicts the height for the non-zero ones.

# %%
pos = (y > 0).values
auc = roc_auc_score(pos, P_pos); mae_pos = mae(y[pos], MU[pos]); mae_pos_plain = mae(y[pos], OOF["lgb"][pos])
cut_zero_hit = float(((P_pos < .5) & ~pos).sum() / max(1, (~pos).sum())); cut_pos_hit = float(((P_pos >= .5) & pos).sum() / max(1, pos.sum()))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].hist(P_pos[~pos], bins=30, alpha=.7, label="true zero", color="#e45756", density=True); axes[0].hist(P_pos[pos], bins=30, alpha=.6, label="true above zero", color="#4c78a8", density=True); axes[0].set_xlabel("model's chance of 'above zero'"); axes[0].legend(); axes[0].set_title(f"Step 1 (AUC {auc:.2f})")
axes[1].bar(["plain tree\n(on non-zero tracks)", "step 2 model"], [mae_pos_plain, mae_pos], color=["#4c78a8", "#e45756"]); axes[1].set_ylabel("typical miss on non-zero tracks"); axes[1].set_title("Step 2")
axes[2].bar(["zeros caught", "non-zeros kept"], [cut_zero_hit, cut_pos_hit], color=["#e45756", "#4c78a8"]); axes[2].set_ylim(0, 1); axes[2].set_title("Step 1 at a 0.5 cut-off")
rep.fig(fig, "hurdle_parts", f"Step 1 separates zeros from non-zeros with AUC {auc:.2f} (0.5 would be a coin flip). On non-zero tracks the step 2 model misses by {mae_pos:.1f} points against {mae_pos_plain:.1f} for the plain tree. At a 0.5 cut-off it catches {cut_zero_hit:.0%} of true zeros and keeps {cut_pos_hit:.0%} of non-zeros.", SEC["p"])
rep.result("zero or not AUC (audio only, artist folds)", auc)
two_better = POP["two-step, expected value, audio"]["r2"] > POP["tree model, squared miss, audio"]["r2"]
rep.result("two-step beats plain tree on R2", bool(two_better))

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)
for ax, (k, ttl) in zip(axes, [("lgb", "plain tree"), ("lgb_l1", "tree, absolute miss"), ("h_mean", "two-step")]):
    hb = ax.hexbin(OOF[k], y, gridsize=35, bins="log", cmap="Blues", mincnt=1, extent=(0, 100, 0, 100)); ax.plot([0, 100], [0, 100], color="gray", lw=1); ax.set_title(ttl); ax.set_xlabel("predicted popularity")
axes[0].set_ylabel("true popularity")
sp = {k: float(np.std(OOF[k])) for k in ("lgb", "lgb_l1", "h_mean")}
rep.fig(fig, "pred_vs_true_popularity", f"Predictions from audio alone are bunched in a narrow band (spread {sp['lgb']:.1f} points for the plain tree, {sp['lgb_l1']:.1f} for the absolute-miss tree, {sp['h_mean']:.1f} for the two-step) while the true values spread over {y.std():.1f}. Correlation between prediction and truth: {np.corrcoef(OOF['lgb'], y)[0,1]:.2f} (plain tree), {np.corrcoef(OOF['lgb_l1'], y)[0,1]:.2f} (absolute-miss tree), {np.corrcoef(OOF['h_mean'], y)[0,1]:.2f} (two-step).", SEC["p"])

# %% [markdown]
# ## 4. What does genre add, and what is the ceiling?
# **Why:** audio alone looks weak. I add information step by step to see where the explained share comes from: family, genre, and (as a warning sign) the artist's other tracks. The last rung only works on a random split, where the artist is already known; it shows how a leaky split can fake a high score.

# %%
LAD = {}
def ladder(name, X, folds=PF):
    _, t = cv_reg(lambda: lgbr(n_estimators=150), X, y, folds); LAD[name] = dict(r2=t.r2.mean(), sd=t.r2.std(), mae=t.mae.mean()); print(name, f"{t.r2.mean():.3f} +/- {t.r2.std():.3f}")
ladder("audio only", X0); ladder("audio + family", XF); ladder("audio + genre", XG)
RF = random_folds(n_tr)
def artist_enc(folds):
    oof_r2 = []
    for a, b in folds:
        yt = y.iloc[a]; g = trs.group.iloc[a]; s = yt.groupby(g).transform("sum"); n = yt.groupby(g).transform("size")
        loo = ((s - yt) / (n - 1)).where(n > 1)
        m = yt.groupby(g).mean(); enc_b = trs.group.iloc[b].map(m)
        Xa = XG.iloc[a].assign(artist_avg=loo.values); Xb = XG.iloc[b].assign(artist_avg=enc_b.values)
        p = lgbr(n_estimators=150).fit(Xa, yt).predict(Xb); oof_r2.append(r2(y.iloc[b], p))
    return float(np.mean(oof_r2)), float(np.std(oof_r2))
with stage("artist leak rung", 600):
    a_r, a_sd = artist_enc(RF); LAD["+ artist's other tracks (random split only)"] = dict(r2=a_r, sd=a_sd, mae=np.nan)
    b_r, b_sd = artist_enc(PF); LAD["same, with artist split"] = dict(r2=b_r, sd=b_sd, mae=np.nan)
LD = pd.DataFrame(LAD).T
fig, ax = plt.subplots(figsize=(9, 4.4)); cc = ["#4c78a8", "#72b7b2", "#54a24b", "#e45756", "#bab0ac"]
ax.bar(range(len(LD)), LD.r2, yerr=LD.sd, color=cc); ax.set_xticks(range(len(LD))); ax.set_xticklabels([i.replace(" (", "\n(").replace(" + ", "\n+ ") for i in LD.index], fontsize=7.5); ax.set_ylabel("share of popularity spread explained (R2)"); ax.axhline(0, color="k", lw=.8)
for i, v in enumerate(LD.r2): ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
rep.fig(fig, "ceiling_ladder", f"How much of popularity can be explained, rung by rung: audio only {LD.r2.iloc[0]:.2f}, adding family {LD.r2.iloc[1]:.2f}, adding genre {LD.r2.iloc[2]:.2f}. "
        f"Knowing the artist's other tracks lifts a random split to {LD.r2.iloc[3]:.2f}, yet with whole artists held out the same trick gives {LD.r2.iloc[4]:.2f}: that rung only works when the artist is already known. Audio alone leaves {1-LD.r2.iloc[0]:.0%} of the spread unexplained.", SEC["p"])
rep.result("ceiling: R2 audio only", LD.r2.iloc[0]); rep.result("ceiling: R2 audio + genre", LD.r2.iloc[2]); rep.result("ceiling: R2 with artist history, random split", LD.r2.iloc[3])

# %%
ab = {}
for gname, cols in FEATURE_GROUPS.items():
    keep = [c for c in AUDIO if c not in cols]; _, t = cv_reg(lambda: lgbr(n_estimators=150), X0[keep], y, PF); ab[gname] = t.r2.mean() - LAD["audio only"]["r2"]
ab_s = pd.Series(ab).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.barh(ab_s.index, ab_s.values, color=["#e45756" if v < 0 else "#54a24b" for v in ab_s.values]); ax.axvline(0, color="k"); ax.set_xlabel("change in R2 when the group is removed")
rep.fig(fig, "feature_group_ablation", f"Removing the group '{ab_s.index[0]}' ({', '.join(FEATURE_GROUPS[ab_s.index[0]])}) costs {-ab_s.iloc[0]:.3f} R2, the most of any group; removing '{ab_s.index[-1]}' changes it by {ab_s.iloc[-1]:+.3f}. Every change is tiny next to the whole-genre gain of {LD.r2.iloc[2]-LD.r2.iloc[0]:.2f}.", SEC["p"])

# %% [markdown]
# ## 5. Tuning and more data
# **Why a small grid:** the tree model is not very sensitive and the signal is weak, so a small grid on part of the data is enough to see whether tuning matters.

# %%
tsub = artist_sample(tr, FR * .6, "tune").reset_index(drop=True); Xt, yt = X_audio(tsub), tsub.popularity; TF = group_folds(tsub.group.values)
grid = [(nl, ne, mc) for nl in (7, 15, 31) for ne in (100, 250) for mc in (40, 200)]
res = []
with stage("tuning popularity", 900):
    for nl, ne, mc in grid:
        _, t = cv_reg(lambda: lgbr(num_leaves=nl, n_estimators=ne, min_child_samples=mc, learning_rate=.04), Xt, yt, TF); res.append(dict(leaves=nl, rounds=ne, min_rows=mc, r2=t.r2.mean(), mae=t.mae.mean()))
G = pd.DataFrame(res); bestg = G.loc[G.r2.idxmax()]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, mc in zip(axes, (40, 200)):
    piv = G[G.min_rows == mc].pivot(index="leaves", columns="rounds", values="r2"); im = ax.imshow(piv.values, cmap="Blues", aspect="auto"); ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index); ax.set_xlabel("boosting rounds"); ax.set_title(f"min rows per leaf {mc}"); ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i,j]:.3f}", ha="center", va="center", fontsize=8)
axes[0].set_ylabel("leaves per tree")
rep.fig(fig, "tuning_grid_popularity", f"All 12 settings land between R2 {G.r2.min():.3f} and {G.r2.max():.3f}; the best is {int(bestg.leaves)} leaves, {int(bestg.rounds)} rounds, {int(bestg.min_rows)} rows per leaf. Tuning moves the score by {G.r2.max()-G.r2.min():.3f}, {'a small amount next to the gap between audio-only and audio + genre in the ceiling figure' if G.r2.max()-G.r2.min() < .5*(LD.r2.iloc[2]-LD.r2.iloc[0]) else 'a large amount'}.", SEC["p"])
chosen["pop_params"] = dict(num_leaves=int(bestg.leaves), n_estimators=int(bestg.rounds), min_child_samples=int(bestg.min_rows), learning_rate=.04)

# %%
sizes = [.1, .25, .5, 1.0]; lc = {"audio only": [], "audio + genre": []}
for fr in sizes:
    for nm, X in (("audio only", X0), ("audio + genre", XG)):
        sc = []
        for a, b in PF:
            a2 = a[: max(50, int(len(a) * fr))] if fr < 1 else a
            sc.append(r2(y.iloc[b], lgbr(n_estimators=150).fit(X.iloc[a2], y.iloc[a2]).predict(X.iloc[b])))
        lc[nm].append(np.mean(sc))
fig, ax = plt.subplots(figsize=(7, 4)); n_train = [int(len(PF[0][0]) * s) for s in sizes]
for nm, c in (("audio only", "#4c78a8"), ("audio + genre", "#54a24b")): ax.plot(n_train, lc[nm], "o-", label=nm, color=c)
ax.set_xlabel("training tracks"); ax.set_ylabel("R2 on held-out artists"); ax.legend(); ax.set_xscale("log")
gain_last = lc["audio only"][-1] - lc["audio only"][-2]
rep.fig(fig, "learning_curve_popularity", f"Going from {n_train[-2]:,} to {n_train[-1]:,} training tracks moves audio-only R2 by {gain_last:+.3f} (to {lc['audio only'][-1]:.3f}); with genre added the last step moves it {lc['audio + genre'][-1]-lc['audio + genre'][-2]:+.3f}. "
        f"{'The curve is still rising, so more data would help a little' if gain_last > .01 else 'The curve has flattened, so more of the same data is unlikely to help'}.", SEC["p"])

# %% [markdown]
# ## 6. Genre: dumb rules first, then models
# **Why a sample:** a 114-way model is many times slower than a yes/no model, so experiments run on a share of the artists; notebook 03 trains on all dev artists.
#
# A track can sit under several genres in the file, so I report two scores: *exact* (the genre on this row) and *any-label* (any genre this track was listed under).

# %%
gs = artist_sample(dev, FRG, "genre").reset_index(drop=True)
GEN = sorted(gs.track_genre.unique()); GIDX = {g: i for i, g in enumerate(GEN)}; NG = len(GEN)
yg = gs.track_genre.map(GIDX).values; fam_g = gs.family.values; XA = X_audio(gs)
sets_by_track = dev.groupby("track_id").track_genre.agg(set); gsets = gs.track_id.map(sets_by_track).values
GF = group_folds(gs.group.values)
fam_of_idx = np.array([FAMILY_OF[g] for g in GEN])
def gscore(P, idx):
    pred = P.argmax(1)
    return dict(top1=topk(P, idx, 1), top3=topk(P, idx, 3), top5=topk(P, idx, 5), any1=any_label_top1(pred, GSETS_CUR, GEN),
                f1=macro_f1(idx, pred, NG), fam=float((fam_of_idx[pred] == fam_of_idx[idx]).mean()))
GRES, GOOF, GTIME = {}, {}, {}
def eval_genre(name, make_fit_proba):
    global GSETS_CUR
    oof = np.zeros((len(gs), NG)); rows_ = []; t0 = time.time()
    for a, b in GF:
        oof[b] = make_fit_proba(a, b)
        GSETS_CUR = [gsets[i] for i in b]; rows_.append(gscore(oof[b], yg[b]))
    df = pd.DataFrame(rows_); GRES[name] = df.mean().to_dict() | {f"{k}_sd": v for k, v in df.std().to_dict().items()}; GOOF[name] = oof; GTIME[name] = time.time() - t0
    print(f"{name:28s} top1 {df.top1.mean():.3f} top3 {df.top3.mean():.3f} top5 {df.top5.mean():.3f} any-label {df.any1.mean():.3f} family {df.fam.mean():.3f}  ({GTIME[name]:.0f}s)")

def centroid_proba(a, b):
    sc = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(XA.iloc[a]); Za, Zb = sc.transform(XA.iloc[a]), sc.transform(XA.iloc[b])
    C = np.vstack([Za[yg[a] == k].mean(0) if (yg[a] == k).any() else np.full(Za.shape[1], 1e3) for k in range(NG)])
    d = ((Zb[:, None, :] - C[None]) ** 2).sum(-1); e = np.exp(-(d - d.min(1, keepdims=True))); return e / e.sum(1, keepdims=True)
def sk(model_fn):
    def f(a, b):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model_fn()).fit(XA.iloc[a], yg[a]); P = np.zeros((len(b), NG)); P[:, m.classes_] = m.predict_proba(XA.iloc[b]); return P
    return f
def lg(cls, **kw):
    def f(a, b):
        m = cls(GEN, **kw) if cls is FlatGenre else cls(GEN, FAMILY_OF, **kw)
        m.fit(XA.iloc[a], np.array(GEN)[yg[a]], fam_g[a]); return m.proba(XA.iloc[b])
    return f
GSETS_CUR = None
with stage("genre dumb+classic", 1500):
    eval_genre("nearest average sound", centroid_proba)
    eval_genre("logistic regression", sk(lambda: LogisticRegression(max_iter=300, C=1.0)))
    eval_genre("25 nearest tracks", sk(lambda: KNeighborsClassifier(25, weights="distance")))
    eval_genre("random forest (extra trees)", sk(lambda: ExtraTreesClassifier(150, min_samples_leaf=2, n_jobs=JOBS, random_state=0)))

# %%
with stage("genre lightgbm", 2400):
    eval_genre("boosted trees, flat", lg(FlatGenre))
    eval_genre("boosted trees, family then genre", lg(HierGenre))

# %%
GR = pd.DataFrame(GRES).T; order = GR.top1.sort_values().index
fig, ax = plt.subplots(figsize=(10, 4.4)); w = .26; yy = np.arange(len(order))
for i, (c, col) in enumerate((("top1", "#4c78a8"), ("top3", "#72b7b2"), ("top5", "#54a24b"))): ax.barh(yy + (i - 1) * w, GR.loc[order, c], w, xerr=GR.loc[order, c + "_sd"], label=c.replace("top", "top-"), color=col)
ax.set_yticks(yy); ax.set_yticklabels(order); ax.axvline(1 / NG, color="gray", ls=":"); ax.set_xlabel("accuracy on held-out artists (dotted = blind guess)"); ax.legend(loc="lower right")
b = GR.top1.idxmax(); flat, hier = GR.loc["boosted trees, flat"], GR.loc["boosted trees, family then genre"]
rep.fig(fig, "genre_model_comparison", f"Best top-1 accuracy is {GR.top1.max():.1%} ({b}); blind guessing gets {1/NG:.1%} and the nearest-average-sound rule gets {GR.loc['nearest average sound','top1']:.1%}. Top-3 reaches {GR.top3.max():.1%} and top-5 {GR.top5.max():.1%}. "
        f"Flat against two-step boosted trees: {flat.top1:.1%} against {hier.top1:.1%} exact, {flat.top5:.1%} against {hier.top5:.1%} top-5.", SEC["g"])
for k in GR.index: rep.result(f"genre cv top-1: {k}", f"{GR.loc[k,'top1']:.3f} +/- {GR.loc[k,'top1_sd']:.3f}")

# %%
ks_ = list(range(1, 11)); fig, ax = plt.subplots(figsize=(7.5, 4.4))
for nm, c in (("nearest average sound", "#bab0ac"), ("logistic regression", "#f58518"), ("random forest (extra trees)", "#72b7b2"), ("boosted trees, flat", "#4c78a8"), ("boosted trees, family then genre", "#e45756")):
    ax.plot(ks_, [np.mean([topk(GOOF[nm][b], yg[b], k) for _, b in GF]) for k in ks_], "o-", label=nm, color=c, ms=3)
ax.plot(ks_, [k / NG for k in ks_], ":", color="k", label="blind guess"); ax.set_xlabel("k (the true genre is among the k best guesses)"); ax.set_ylabel("accuracy"); ax.legend(fontsize=7)
t10 = np.mean([topk(GOOF["boosted trees, flat"][b], yg[b], 10) for _, b in GF])
rep.fig(fig, "topk_curves", f"Allowing more guesses: the flat boosted model goes from {GR.loc['boosted trees, flat','top1']:.1%} at k = 1 to {t10:.1%} at k = 10 (blind guessing: {10/NG:.1%}). {'Half of the tracks have their true genre in the ten best guesses.' if t10 >= .5 else 'Even ten guesses leave the true genre out for ' + format(1-t10, '.0%') + ' of tracks.'}", SEC["g"])

# %%
fa = lambda nm: pd.Series({f: float(np.mean([(fam_of_idx[GOOF[nm][b].argmax(1)] == fam_of_idx[yg[b]])[fam_of_idx[yg[b]] == f].mean() for _, b in GF if (fam_of_idx[yg[b]] == f).any()])) for f in FAMILIES})
fl, hi = fa("boosted trees, flat"), fa("boosted trees, family then genre")
fig, ax = plt.subplots(figsize=(10, 3.8)); xx = np.arange(len(fl)); ax.bar(xx - .2, fl.values, .4, label="flat", color="#4c78a8"); ax.bar(xx + .2, hi.values, .4, label="family then genre", color="#e45756"); ax.set_xticks(xx); ax.set_xticklabels(fl.index, rotation=30, ha="right"); ax.set_ylabel("share whose family is predicted right"); ax.set_ylim(0, ax.get_ylim()[1] * 1.15); ax.legend(loc="upper center", ncol=2)
better = int((hi > fl).sum())
rep.fig(fig, "family_accuracy_flat_vs_hier", f"The family is predicted right for {GR.loc['boosted trees, flat','fam']:.1%} of tracks by the flat model and {GR.loc['boosted trees, family then genre','fam']:.1%} by the family-first model; the family-first model is ahead in {better} of {len(fl)} families. The hardest family is {fl.idxmin()} ({fl.min():.0%} flat).", SEC["g"])

# %%
def inside_family_share(nm):
    out = []
    for _, b in GF:
        pred = GOOF[nm][b].argmax(1); wrong = pred != yg[b]; out.append((fam_of_idx[pred] == fam_of_idx[yg[b]])[wrong].mean())
    return float(np.mean(out))
sh = {n: inside_family_share(n) for n in ("nearest average sound", "boosted trees, flat", "boosted trees, family then genre")}
fam_sizes = pd.Series(fam_of_idx).value_counts(normalize=True); rand_in = float((fam_sizes ** 2).sum())
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar(["random wrong\nguess", *[n.replace(", ", ",\n").replace("nearest average sound", "nearest\naverage sound") for n in sh]], [rand_in, *sh.values()], color=["#bab0ac", "#bab0ac", "#4c78a8", "#e45756"]); ax.set_ylabel("share of wrong answers\nstaying inside the true family", fontsize=9)
for i, v in enumerate([rand_in, *sh.values()]): ax.text(i, v, f"{v:.0%}", ha="center", va="bottom")
rep.fig(fig, "errors_stay_in_family", f"When the flat boosted model is wrong, {sh['boosted trees, flat']:.0%} of the time the guess is still a genre of the true family; a random wrong guess would be {rand_in:.0%}. The family-first model gives {sh['boosted trees, family then genre']:.0%}.", SEC["g"])

# %%
oofall = np.vstack([GOOF["boosted trees, flat"][b] for _, b in GF]); idxall = np.concatenate([yg[b] for _, b in GF])
cm_ = np.zeros((len(FAMILIES), len(FAMILIES))); fl_idx = {f: i for i, f in enumerate(FAMILIES)}
predf = fam_of_idx[oofall.argmax(1)]; truef = fam_of_idx[idxall]
for t, p in zip(truef, predf): cm_[fl_idx[t], fl_idx[p]] += 1
cmn = cm_ / cm_.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.5, 6.5)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1); ax.grid(False); ax.set_xticks(range(len(FAMILIES))); ax.set_xticklabels(FAMILIES, rotation=60, ha="right"); ax.set_yticks(range(len(FAMILIES))); ax.set_yticklabels(FAMILIES); ax.set_xlabel("predicted family"); ax.set_ylabel("true family"); fig.colorbar(im, label="share of the true family")
for i in range(len(FAMILIES)):
    for j in range(len(FAMILIES)):
        if cmn[i, j] > .07: ax.text(j, i, f"{cmn[i,j]:.0%}", ha="center", va="center", fontsize=7, color="w" if cmn[i, j] > .5 else "k")
off = cmn.copy(); np.fill_diagonal(off, 0); i, j = np.unravel_index(off.argmax(), off.shape)
rep.fig(fig, "family_confusion_cv", f"Out-of-fold family confusion for the flat model. The most common mix-up is true {list(FAMILIES)[i]} predicted as {list(FAMILIES)[j]} ({off[i,j]:.0%} of {list(FAMILIES)[i]} tracks); the best-recognised family is {list(FAMILIES)[int(np.diag(cmn).argmax())]} ({np.diag(cmn).max():.0%}).", SEC["g"])

# %%
f1g = pd.Series(__import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(idxall, oofall.argmax(1), average=None, labels=list(range(NG)), zero_division=0), index=GEN).sort_values()
show = pd.concat([f1g.head(15), f1g.tail(15)])
fig, ax = plt.subplots(figsize=(8, 7)); ax.barh(show.index, show.values, color=[COLORS[FAMILY_OF[g]] for g in show.index]); ax.set_xlabel("F1 score for the genre (1 = perfect; combines catching it and not over-calling it)")
rep.fig(fig, "per_genre_f1_cv", f"The easiest genres to recognise are {', '.join(f1g.index[-3:][::-1])} (F1 {f1g.iloc[-1]:.2f} to {f1g.iloc[-3]:.2f}); the hardest are {', '.join(f1g.index[:3])} (F1 {f1g.iloc[0]:.2f} to {f1g.iloc[2]:.2f}). {int((f1g < .1).sum())} of {NG} genres score under 0.1.", SEC["g"])
rep.result("genre cv: genres with F1 under 0.1", int((f1g < .1).sum()))

# %% [markdown]
# ## 7. Genre: tuning, ablation, more data
# **Why only the two boosted models:** they are the contenders. The grid is small because every setting trains 100+ small trees per round.

# %%
gsub = artist_sample(gs, .6 if not SMOKE else 1.0, "gt").reset_index(drop=True); gy = gsub.track_genre.map(GIDX).values; gX = X_audio(gsub); gf = group_folds(gsub.group.values)
tune = []
with stage("genre tuning", 2400):
    for nl in (7, 15):
        for ne in (40, 80):
            for kind, cls in (("flat", FlatGenre), ("family first", HierGenre)):
                sc = []
                for a, b in gf:
                    m = cls(GEN, **dict(num_leaves=nl, n_estimators=ne)) if cls is FlatGenre else cls(GEN, FAMILY_OF, num_leaves=nl, n_estimators=ne)
                    m.fit(gX.iloc[a], np.array(GEN)[gy[a]], gsub.family.values[a]); sc.append(topk(m.proba(gX.iloc[b]), gy[b], 1))
                tune.append(dict(kind=kind, leaves=nl, rounds=ne, top1=np.mean(sc)))
T = pd.DataFrame(tune); bt = T.loc[T.top1.idxmax()]
fig, ax = plt.subplots(figsize=(8, 3.8)); lab = [f"{r.leaves} leaves, {r.rounds} rounds" for r in T[T.kind == "flat"].itertuples()]; xx = np.arange(len(lab))
ax.bar(xx - .2, T[T.kind == "flat"].top1.values, .4, label="flat", color="#4c78a8"); ax.bar(xx + .2, T[T.kind == "family first"].top1.values, .4, label="family first", color="#e45756"); ax.set_xticks(xx); ax.set_xticklabels(lab, rotation=20, ha="right", fontsize=8); ax.set_ylabel("top-1 accuracy"); ax.set_ylim(0, ax.get_ylim()[1] * 1.15); ax.legend(loc="upper center", ncol=2)
rep.fig(fig, "tuning_grid_genre", f"Across 4 settings each, flat scores {T[T.kind=='flat'].top1.min():.1%} to {T[T.kind=='flat'].top1.max():.1%} and family-first {T[T.kind=='family first'].top1.min():.1%} to {T[T.kind=='family first'].top1.max():.1%}. The best cell is {bt.kind}, {int(bt.leaves)} leaves, {int(bt.rounds)} rounds ({bt.top1:.1%}).", SEC["g"])
chosen["genre_params"] = dict(num_leaves=int(bt.leaves), n_estimators=int(bt.rounds)); chosen["genre_best_kind"] = bt.kind

# %%
ab = {}
for gname, cols in FEATURE_GROUPS.items():
    keep = [c for c in AUDIO if c not in cols]; Xk = X_audio(gs)[keep].fillna(X_audio(gs)[keep].median()); acc = []
    for a, b in GF:
        m = ExtraTreesClassifier(100, min_samples_leaf=2, n_jobs=JOBS, random_state=0).fit(Xk.iloc[a], yg[a]); acc.append((m.predict(Xk.iloc[b]) == yg[b]).mean())
    ab[gname] = float(np.mean(acc))
Xk = X_audio(gs).fillna(X_audio(gs).median()); base = np.mean([(ExtraTreesClassifier(100, min_samples_leaf=2, n_jobs=JOBS, random_state=0).fit(Xk.iloc[a], yg[a]).predict(Xk.iloc[b]) == yg[b]).mean() for a, b in GF])
abs_ = (pd.Series(ab) - base).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.barh(abs_.index, abs_.values, color="#e45756"); ax.axvline(0, color="k"); ax.set_xlabel("change in top-1 accuracy when the group is removed (random forest)")
rep.fig(fig, "feature_group_ablation_genre", f"For genre, removing '{abs_.index[0]}' ({', '.join(FEATURE_GROUPS[abs_.index[0]])}) costs {-abs_.iloc[0]:.1%} accuracy, the most of any group; removing '{abs_.index[-1]}' costs {-abs_.iloc[-1]:.1%}. The full random forest scores {base:.1%}.", SEC["g"])

# %%
lcg = []
fracs = [.25, .5, 1.0]
for fr in fracs:
    acc = []
    for a, b in GF:
        a2 = a[: int(len(a) * fr)]; m = FlatGenre(GEN, **chosen["genre_params"]).fit(XA.iloc[a2], np.array(GEN)[yg[a2]]); acc.append(topk(m.proba(XA.iloc[b]), yg[b], 1))
    lcg.append(np.mean(acc))
fig, ax = plt.subplots(figsize=(6.5, 3.8)); nn_ = [int(len(GF[0][0]) * f) for f in fracs]; ax.plot(nn_, lcg, "o-", color="#4c78a8"); ax.set_xlabel("training rows"); ax.set_ylabel("top-1 accuracy on held-out artists"); ax.set_xscale("log")
rep.fig(fig, "learning_curve_genre", f"Doubling the training rows from {nn_[1]:,} to {nn_[2]:,} moves top-1 accuracy from {lcg[1]:.1%} to {lcg[2]:.1%} ({lcg[2]-lcg[1]:+.1%}). {'Still climbing: the final model trains on all dev artists for that reason' if lcg[2]-lcg[1] > .005 else 'Nearly flat'}.", SEC["g"])

# %%
fig, ax = plt.subplots(figsize=(8, 3.6)); tt = pd.Series(GTIME).sort_values()
ax.barh(tt.index, tt.values, color="#bab0ac"); ax.set_xlabel("seconds for 3 folds on this machine")
rep.fig(fig, "training_time_genre", f"Cost matters too: {tt.index[0]} takes {tt.iloc[0]:.0f} s and {tt.index[-1]} takes {tt.iloc[-1]:.0f} s for the three folds. The best model is {GR.top1.idxmax()} at {GR.top1.max():.1%} top-1.", SEC["g"])

# %% [markdown]
# ## 8. What goes forward to the exam

# %%
chosen["pop_model"] = "two-step" if two_better else "plain tree"
chosen["genre_model"] = "family first" if hier.top1 >= flat.top1 else "flat"
CHOSEN.write_text(json.dumps(chosen, indent=1)); print(chosen)
rep.result("chosen popularity model for exam", chosen["pop_model"]); rep.result("chosen genre model for exam", chosen["genre_model"])
print(f"{rep.count()} figures so far")

# %% [markdown]
# **Findings so far (all computed above).** A random split overstates both tasks; the artist split is the honest one. Audio alone explains a small share of popularity and adding genre explains much more; the artist's own history looks powerful only because of leakage. For genre, top-k accuracy shows the model usually puts the right genre among its short list of neighbours, and the family-first model keeps its mistakes inside the right family.
