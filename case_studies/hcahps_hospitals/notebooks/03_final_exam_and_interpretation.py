# %% [markdown]
# # US hospital patient ratings, part 3: the sealed exam and what it means
#
# **What is opened here for the first time.** (a) The 20% of hospitals that were sealed from the start, and (b) every hospital's 2020 file. Nothing below was used to choose a model, a setting or a guess. The settings (`num_leaves`, `min_child_samples`, the shrinkage pseudo-count `k`) are read from notebook 2's results.
#
# **Two exam questions.**
# * **New hospitals:** sealed hospitals in 2020. The model never saw them, or any other year of them. Only context is known.
# * **Known hospitals:** any hospital in 2020 whose scores for 2016 to 2018 are available. The model was trained on development hospitals only. I deliberately use only 2016 to 2018 as history, because the 2019 file shares half of its survey window with the 2020 file (see notebook 0), and I measure how much that overlap flatters a forecast.
#
# Every score comes with a **95% range from a hospital bootstrap**: draw whole hospitals with replacement 400 times and recompute the number each time.

# %%
import sys, pathlib, warnings, datetime
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, Results
import hc
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9962b"
NL, MC, K_SHRINK = int(R["tuned num_leaves"]), int(R["tuned min_child_samples"]), float(R["best pseudo-count k"])
d_all = hc.load(); dev, sealed, exam = hc.split(d_all)
(OUT / "reports").mkdir(exist_ok=True)
(OUT / "reports" / "EXAM_OPENED.txt").write_text(f"Sealed hospitals and the 2020 file were first opened by notebook 3 on {datetime.date.today()}.\nSettings read from notebook 2: num_leaves={NL}, min_child_samples={MC}, k={K_SHRINK:g}.\n")
TR = hc.CLEAN_TRAIN_YEARS
CTX = hc.CAT + hc.NUM
trn = dev[dev.has_target & dev.year.isin(TR)].copy()
pe = hc.PlaceEnc().fit(trn); trn = pd.concat([trn, hc.place_train(trn)], axis=1)
ex = exam[exam.has_target].copy(); ex = pd.concat([ex, pe.transform(ex)], axis=1)
ex["new_hospital"] = ex.fid.isin(sealed.fid)
ctx_model = hc.lgb(num_leaves=NL, min_child_samples=MC).fit(trn[CTX + hc.PLACE], trn.top)
ex["prior"] = ctx_model.predict(ex[CTX + hc.PLACE])
# Development hospitals were in the training rows, so the model has seen them. For their 2020 rows I replace the prior by one from models that never saw that hospital (5 hospital folds).
fo = hc.fold_of(trn.fid.unique(), 5); trn["fold"] = trn.fid.map(fo); ex["fold"] = ex.fid.map(fo)
for f in range(5):
    a_ = trn[trn.fold != f].drop(columns=hc.PLACE); b_ = ex[(ex.fold == f) & ~ex.new_hospital]
    pe_f = hc.PlaceEnc().fit(a_); a_ = pd.concat([a_, hc.place_train(a_)], axis=1); b_ = pd.concat([b_.drop(columns=hc.PLACE), pe_f.transform(b_)], axis=1)
    ex.loc[b_.index, "prior"] = hc.lgb(num_leaves=NL, min_child_samples=MC).fit(a_[CTX + hc.PLACE], a_.top).predict(b_[CTX + hc.PLACE])
# history 2016-2018 for everyone (sealed hospitals' own earlier rows are inputs here, never training rows)
hist_src = pd.concat([dev, sealed]); hist_src = hist_src[hist_src.has_target]
H = hc.history(hist_src, TR); H19 = hc.history(hist_src, [2019]).add_suffix("_2019")
ex = ex.join(H, on="fid").join(H19[["hist_mean_2019"]], on="fid")
base_mean = trn.top.mean()
print("exam rows with a score:", len(ex), "| from sealed hospitals:", int(ex.new_hospital.sum()), "| known (have 2016-2018 history):", int(ex.hist_mean.notna().sum()))

# %% [markdown]
# ## 1. My guesses for the exam, written before looking
# | # | Guess |
# |---|---|
# | E1 | For sealed (new) hospitals, context alone beats the global average: the miss is at least 20% smaller, and the 95% range of that skill stays above zero. |
# | E2 | The R squared of the context model on sealed hospitals in 2020 is within 0.08 of what notebook 2 found on development hospitals in 2019. |
# | E3 | For known hospitals, shrunk history has a lower average miss than the plain history average, and the 95% range of the difference excludes zero. |
# | E4 | Copying the 2019 score (whose survey window overlaps 2020 by half) beats shrunk history on the 2020 exam, and by more than copying 2018 does, showing how shared patients flatter a forecast. |
# | E5 | The shrunk history finds at least 55% of the true top 10% of hospitals. |
# | E6 | Errors are not larger for any owner type than for the others by more than 1 point on average. |
# | E7 | Moving from raw to context-adjusted league tables changes who is in the top decile by at least 25% of its members. |

# %% [markdown]
# ## 2. New hospitals: how far can context alone go? (E1, E2)

# %%
S = "1. Sealed exam: new hospitals"
nh = ex[ex.new_hospital].copy(); nh["base"] = base_mean
mae_ctx = hc.boot(nh, lambda x: hc.mae(x.top, x.prior)); mae_base = hc.boot(nh, lambda x: hc.mae(x.top, x.base))
skill = hc.boot(nh, lambda x: 1 - hc.mae(x.top, x.prior) / hc.mae(x.top, x.base)); r2n = hc.boot(nh, lambda x: hc.r2(x.top, x.prior))
for k_, v_ in [("EXAM new hospitals MAE context", mae_ctx), ("EXAM new hospitals MAE global mean", mae_base), ("EXAM new hospitals skill vs global mean", skill), ("EXAM new hospitals R2", r2n)]:
    R[k_] = v_[0]; R[k_ + " low"] = v_[1]; R[k_ + " high"] = v_[2]
fig, ax = plt.subplots(figsize=(7, 3)); lab = ["global average", "context model"]
for i, (v, c) in enumerate([(mae_base, GREY), (mae_ctx, GREEN)]): ax.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=c, capsize=4, ms=7)
ax.set_yticks([0, 1]); ax.set_yticklabels(lab); ax.set_xlabel("average miss on sealed hospitals in 2020 (points, 95% range)"); ax.set_ylim(-.5, 1.5)
rep.fig(fig, "exam_new_hospitals", f"On {len(nh)} sealed hospitals the context model misses by {mae_ctx[0]:.2f} points (range {mae_ctx[1]:.2f} to {mae_ctx[2]:.2f}) against {mae_base[0]:.2f} for the global average: skill {skill[0]*100:.0f}%, R squared {r2n[0]:.2f}.", S)
verdict("E1 skill at least 20% and the range stays above zero", skill[0] >= .20 and skill[1] > 0, f"skill {skill[0]*100:.1f}% (range {skill[1]*100:.1f}% to {skill[2]*100:.1f}%).")
dev_r2 = R["R2 full context model, tuned (new hospitals, 2019)"]
verdict("E2 exam R squared within 0.08 of development", abs(r2n[0] - dev_r2) <= .08, f"exam {r2n[0]:.3f} (range {r2n[1]:.3f} to {r2n[2]:.3f}) against development {dev_r2:.3f}.")
fig, ax = plt.subplots(figsize=(5.6, 5)); hb = ax.hexbin(nh.prior, nh.top, gridsize=28, cmap="Blues", mincnt=1); lim = [min(nh.prior.min(), nh.top.min()), max(nh.prior.max(), nh.top.max())]; ax.plot(lim, lim, color=RED, lw=1); ax.set_xlabel("predicted top from context only"); ax.set_ylabel("actual top in 2020"); fig.colorbar(hb, label="hospitals")
rep.fig(fig, "exam_new_scatter", f"Predictions for never-seen hospitals span {nh.prior.min():.0f} to {nh.prior.max():.0f}% while real scores span {nh.top.min():.0f} to {nh.top.max():.0f}%: context sorts hospitals but leaves wide scatter around the line.", S)

# %% [markdown]
# ## 3. Known hospitals: history, shrinkage and the overlap trap (E3, E4, E5)

# %%
S = "2. Sealed exam: known hospitals"
kn = ex.dropna(subset=["hist_mean"]).copy()
kn["raw"] = kn.hist_wmean.fillna(kn.hist_mean); kn["shrunk"] = hc.eb(kn.raw, kn.hist_n.fillna(0), kn.prior, K_SHRINK)
kn["last2018"] = kn.hist_last; ov = kn.dropna(subset=["hist_mean_2019"]).copy()
cols = {"global average": "base", "context only": "prior", "last year used (2018)": "last2018", "history average 2016-18": "raw", "shrunk history": "shrunk"}
kn["base"] = base_mean
tab = {k: hc.boot(kn, lambda x, c=c: hc.mae(x.top, x[c]), B=300, seed=2) for k, c in cols.items()}
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (k, v) in enumerate(tab.items()): ax.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=GREEN if "shrunk" in k else BLUE, capsize=4, ms=7)
ax.set_yticks(range(len(tab))); ax.set_yticklabels(tab.keys()); ax.invert_yaxis(); ax.set_xlabel("average miss on 2020, known hospitals (points, 95% range)"); ax.grid(axis="x", alpha=.25)
for k, v in tab.items(): R[f"EXAM known MAE {k}"] = v[0]
rep.fig(fig, "exam_known_hospitals", f"For {len(kn):,} known hospitals the average miss is {tab['global average'][0]:.2f} (global average), {tab['context only'][0]:.2f} (context only), {tab['history average 2016-18'][0]:.2f} (history average) and {tab['shrunk history'][0]:.2f} (shrunk history).", S)
dif = hc.boot(kn, lambda x: hc.mae(x.top, x.shrunk) - hc.mae(x.top, x.raw), B=400, seed=3); R["EXAM shrunk minus raw MAE"], R["EXAM shrunk minus raw MAE low"], R["EXAM shrunk minus raw MAE high"] = dif
verdict("E3 shrunk beats the plain history average and the range of the difference excludes zero", dif[2] < 0, f"difference {dif[0]:+.3f} points (range {dif[1]:+.3f} to {dif[2]:+.3f}).")
fig, ax = plt.subplots(figsize=(6, 3.4))
kn["band"] = pd.qcut(kn.hist_n, 4, labels=["fewest answers", "second", "third", "most answers"])
gb = kn.groupby("band", observed=True).apply(lambda g: pd.Series({"gain": hc.mae(g.top, g.raw) - hc.mae(g.top, g.shrunk)}))
ax.bar(gb.index.astype(str), gb.gain, color=GREEN); ax.set_ylabel("points of average miss saved by shrinking"); ax.tick_params(axis="x", labelsize=8)
R["EXAM shrinkage gain, fewest answers"] = float(gb.gain.iloc[0]); R["EXAM shrinkage gain, most answers"] = float(gb.gain.iloc[-1])
rep.fig(fig, "exam_shrinkage_by_size", f"On the exam, shrinking saves {gb.gain.iloc[0]:.2f} points of miss for the fewest-answers quarter and {gb.gain.iloc[-1]:.2f} for the most-answers quarter.", S)

# %%
tab2 = {"copy 2018 (clean window)": hc.boot(ov, lambda x: hc.mae(x.top, x.last2018), B=300, seed=4), "copy 2019 (window shares half its patients with 2020)": hc.boot(ov, lambda x: hc.mae(x.top, x.hist_mean_2019), B=300, seed=4), "shrunk history 2016-18": hc.boot(ov, lambda x: hc.mae(x.top, x.shrunk), B=300, seed=4)}
fig, ax = plt.subplots(figsize=(8.5, 3))
for i, (k, v) in enumerate(tab2.items()): ax.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=RED if "2019" in k else BLUE, capsize=4, ms=7)
ax.set_yticks(range(3)); ax.set_yticklabels(tab2.keys(), fontsize=8); ax.invert_yaxis(); ax.set_xlabel("average miss on 2020 (points, 95% range)")
for k, v in tab2.items(): R[f"EXAM overlap test: {k}"] = v[0]
a18, a19, shr = tab2["copy 2018 (clean window)"][0], tab2["copy 2019 (window shares half its patients with 2020)"][0], tab2["shrunk history 2016-18"][0]
rep.fig(fig, "exam_overlap_trap", f"Copying the 2019 score misses by {a19:.2f} points and copying 2018 by {a18:.2f}: sharing half the patients makes the naive forecast look {(1-a19/a18)*100:.0f}% better; shrunk history from clean years misses by {shr:.2f}.", S)
verdict("E4 copying 2019 beats shrunk history and beats copying 2018", a19 < shr and a19 < a18, f"copy 2019 {a19:.2f}, shrunk {shr:.2f}, copy 2018 {a18:.2f} points.")

# %%
topn = int(len(kn) * .10); truth = set(kn.nlargest(topn, "top").index)
hit = {}
for k in ["last2018", "raw", "prior", "shrunk"]:
    pick = lambda x, k=k: len(set(x.nlargest(topn, k).index) & set(x.nlargest(topn, "top").index)) / topn
    hit[k] = pick(kn)
rs_ = np.random.RandomState(5); idx = kn.groupby("fid").indices; ids = np.array(list(idx)); bs = {k: [] for k in hit}
for _ in range(200):
    samp = kn.iloc[np.concatenate([idx[i] for i in ids[rs_.randint(0, len(ids), len(ids))]])].reset_index(drop=True)
    for k in hit: bs[k].append(len(set(samp.nlargest(topn, k).index) & set(samp.nlargest(topn, "top").index)) / topn)
names = {"last2018": "last year (2018)", "raw": "history average", "prior": "context only", "shrunk": "shrunk history"}
fig, ax = plt.subplots(figsize=(7, 3.4))
for i, k in enumerate(hit): lo, hi = np.percentile(bs[k], [2.5, 97.5]); ax.errorbar(hit[k] * 100, i, xerr=[[hit[k] * 100 - lo * 100], [hi * 100 - hit[k] * 100]], fmt="o", color=GREEN if k == "shrunk" else BLUE, capsize=4)
ax.set_yticks(range(4)); ax.set_yticklabels([names[k] for k in hit]); ax.invert_yaxis(); ax.set_xlabel("% of the true top 10% of 2020 found in the method's top 10% (95% range)")
R["EXAM top-decile hit rate shrunk"] = hit["shrunk"]; R["EXAM top-decile hit rate raw history"] = hit["raw"]; R["EXAM top-decile hit rate context only"] = hit["prior"]
rep.fig(fig, "exam_top_decile", f"Shrunk history finds {hit['shrunk']*100:.0f}% of the true top 10% of hospitals, the raw history average {hit['raw']*100:.0f}% and context alone {hit['prior']*100:.0f}%; a random pick would find 10%.", S)
verdict("E5 shrunk history finds at least 55% of the true top 10%", hit["shrunk"] >= .55, f"hit rate {hit['shrunk']*100:.1f}%.")

# %% [markdown]
# ## 4. Calibration and where the errors sit (E6)

# %%
S = "3. Calibration and subgroup errors"
kn["dec"] = pd.qcut(kn.shrunk, 10, labels=False); cal = kn.groupby("dec").agg(p=("shrunk", "mean"), a=("top", "mean"), s=("top", "sem"))
slope = hc.boot(kn, lambda x: np.polyfit(x.shrunk, x.top, 1)[0], B=300, seed=6); R["EXAM calibration slope"] = slope[0]
fig, ax = plt.subplots(figsize=(5.4, 5)); ax.errorbar(cal.p, cal.a, yerr=1.96 * cal.s, fmt="o", color=BLUE, capsize=3); ax.plot([cal.p.min(), cal.p.max()], [cal.p.min(), cal.p.max()], color=RED); ax.set_xlabel("predicted top (decile average)"); ax.set_ylabel("actual top in 2020")
rep.fig(fig, "exam_calibration", f"In ten groups of known hospitals the predicted and actual 2020 scores line up; the fitted slope is {slope[0]:.2f} (range {slope[1]:.2f} to {slope[2]:.2f}, 1.00 is perfect).", S)
kn["resid"] = kn.top - kn.shrunk
def grp(col):
    out = []
    for g_, sub in kn.groupby(col, observed=True):
        if len(sub) >= 40: out.append((str(g_), *hc.boot(sub, lambda x: x.resid.mean(), B=200, seed=7), hc.mae(sub.top, sub.shrunk), len(sub)))
    return pd.DataFrame(out, columns=["g", "m", "lo", "hi", "mae", "n"])
go, gt = grp("own_group"), grp("htype")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4), sharex=True); fig.subplots_adjust(wspace=.75)
for a_, gdf, tt in [(ax[0], go, "owner"), (ax[1], gt, "hospital type")]:
    a_.errorbar(gdf.m, range(len(gdf)), xerr=[gdf.m - gdf.lo, gdf.hi - gdf.m], fmt="o", color=BLUE, capsize=3); a_.axvline(0, color=GREY, ls="--"); a_.set_yticks(range(len(gdf))); a_.set_yticklabels([f"{g} (n={n})" for g, n in zip(gdf.g, gdf.n)], fontsize=8); a_.set_title(tt, fontsize=10); a_.set_xlabel("average actual minus predicted (points)")
R["EXAM largest owner/type bias"] = float(pd.concat([go, gt]).m.abs().max())
rep.fig(fig, "exam_bias_owner_type", f"Average error by owner and by hospital type stays within {pd.concat([go,gt]).m.abs().max():.2f} points of zero.", S)
maes = go.set_index("g").mae; verdict("E6 no owner type has an average miss more than 1 point above the others", (maes.max() - maes.min()) <= 1, f"average miss by owner: " + ", ".join(f"{k} {v:.2f}" for k, v in maes.items()) + ".")
kn["sizeband"] = pd.qcut(kn.n, 5, labels=["smallest", "2", "3", "4", "largest"]); gs = kn.groupby("sizeband", observed=True).apply(lambda g: pd.Series({"mae": hc.mae(g.top, g.shrunk), "luck": np.sqrt(((hc.funnel(g.top, g.n) / 1.96) ** 2).mean()), "n": len(g)}))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.bar(np.arange(5) - .2, gs.mae, .4, color=BLUE, label="average miss of shrunk history"); ax.bar(np.arange(5) + .2, gs.luck, .4, color=RED, label="noise of the 2020 reading (luck only)"); ax.set_xticks(range(5)); ax.set_xticklabels(gs.index); ax.set_xlabel("size of 2020 survey (quintile)"); ax.set_ylabel("points"); ax.legend(frameon=False, fontsize=8)
rep.fig(fig, "exam_error_by_size", f"The miss is {gs.mae.iloc[0]:.1f} points for the smallest fifth and {gs.mae.iloc[-1]:.1f} for the largest, while the luck-only noise of the 2020 reading alone is {gs.luck.iloc[0]:.1f} and {gs.luck.iloc[-1]:.1f}.", S)
big = kn.groupby("state", observed=True).filter(lambda g: len(g) >= 60); gstt = big.groupby("state", observed=True).resid.agg(["mean", "sem", "size"]).sort_values("mean")
fig, ax = plt.subplots(figsize=(6, 0.3 * len(gstt) + 1.2)); ax.errorbar(gstt["mean"], range(len(gstt)), xerr=1.96 * gstt["sem"], fmt="o", color=BLUE, capsize=3); ax.axvline(0, color=GREY, ls="--"); ax.set_yticks(range(len(gstt))); ax.set_yticklabels([f"{i} ({n})" for i, n in zip(gstt.index.astype(str), gstt["size"])], fontsize=8); ax.set_xlabel("average actual minus predicted (points)"); ax.grid(axis="y", alpha=0)
R["EXAM biggest state bias"] = float(gstt["mean"].abs().max())
rep.fig(fig, "exam_bias_state", f"Among the {len(gstt)} states with 60+ known hospitals the largest state-level bias is {gstt['mean'].abs().max():.2f} points ({gstt['mean'].abs().idxmax()}).", S)

# %% [markdown]
# ## 5. Does the league table follow the hospital or its context? (E7)
# Raw ranking: sort the sealed hospitals by their 2020 score. Adjusted ranking: sort by the score minus what the context model expects for that kind of hospital. The context used for adjusting is the structure, state and local average group only (type, owner, ER, EHR flag, state and the local average) so that response rate and size, which could themselves be hospital behaviour, stay in the rating.

# %%
S = "4. Raw versus context-adjusted league table"
STRUCTPLACE = hc.STRUCT + ["state"] + hc.PLACE
adj_model = hc.lgb(num_leaves=NL, min_child_samples=MC).fit(trn[STRUCTPLACE], trn.top)
nh["adj_prior"] = adj_model.predict(nh[STRUCTPLACE]); nh["adj"] = nh.top - nh.adj_prior
cut = int(len(nh) * .10); raw_top = set(nh.nlargest(cut, "top").index); adj_top = set(nh.nlargest(cut, "adj").index); kept = len(raw_top & adj_top) / cut; R["share of raw top decile kept after adjusting"] = kept
nh["pr_raw"] = nh.top.rank(pct=True) * 100; nh["pr_adj"] = nh.adj.rank(pct=True) * 100
fig, ax = plt.subplots(figsize=(6, 5.2))
for ty, c in [("Acute Care Hospitals", BLUE), ("Critical Access Hospitals", RED)]:
    s_ = nh[nh.htype == ty]; ax.scatter(s_.pr_raw, s_.pr_adj, s=8, alpha=.5, color=c, label=ty)
ax.plot([0, 100], [0, 100], color=GREY, lw=1); ax.set_xlabel("percentile by raw 2020 score"); ax.set_ylabel("percentile after removing what type, owner and place predict"); ax.legend(frameon=False, fontsize=8)
rep.fig(fig, "exam_raw_vs_adjusted", f"Adjusting for type, owner, state and local average keeps {kept*100:.0f}% of the raw top decile in the adjusted top decile; the rank correlation between the two tables is {hc.spearman(nh.top, nh.adj):.2f}.", S)
verdict("E7 at least 25% of the raw top decile leaves it after adjusting", (1 - kept) >= .25, f"{(1-kept)*100:.0f}% of the raw top decile leave it.")
comp = pd.DataFrame({"raw top decile": nh.loc[list(raw_top)].htype.value_counts(normalize=True), "adjusted top decile": nh.loc[list(adj_top)].htype.value_counts(normalize=True), "all sealed hospitals": nh.htype.value_counts(normalize=True)}).fillna(0) * 100
comp2 = pd.DataFrame({"raw top decile": nh.loc[list(raw_top)].own_group.value_counts(normalize=True), "adjusted top decile": nh.loc[list(adj_top)].own_group.value_counts(normalize=True), "all sealed hospitals": nh.own_group.value_counts(normalize=True)}).fillna(0) * 100
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); comp.T.plot.bar(ax=ax[0], stacked=True, color=[BLUE, GREY, RED], legend=True, rot=15); comp2.T.plot.bar(ax=ax[1], stacked=True, color=[GOLD, GREEN, BLUE], rot=15)
for a_ in ax: a_.set_ylabel("% of hospitals"); a_.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.28), ncol=3); a_.tick_params(axis="x", labelsize=8)
cah_raw, cah_adj = comp.loc["Critical Access Hospitals", "raw top decile"] if "Critical Access Hospitals" in comp.index else 0, comp.loc["Critical Access Hospitals", "adjusted top decile"] if "Critical Access Hospitals" in comp.index else 0
R["critical access share of raw top decile %"] = float(cah_raw); R["critical access share of adjusted top decile %"] = float(cah_adj)
rep.fig(fig, "exam_top_decile_makeup", f"Critical access hospitals are {cah_raw:.0f}% of the raw top decile and {cah_adj:.0f}% of the adjusted one ({comp.loc['Critical Access Hospitals','all sealed hospitals']:.0f}% of all sealed hospitals): a large part of 'top hospital' status is the kind of hospital.", S)

# %% [markdown]
# ## 6. What does the model lean on? Two methods
# **Method 1, permutation importance:** shuffle one column among the sealed hospitals and see how much the average miss grows. **Method 2, SHAP:** a game-theory split of each single prediction into pieces, one per column, shown for 2,000 hospital-years. They answer differently (what the model needs versus how it moves each prediction), so I look at both.

# %%
S = "5. Interpretation"
rs = np.random.RandomState(0); base_mae = hc.mae(nh.top, ctx_model.predict(nh[CTX + hc.PLACE])); imp = {}
cols_i = CTX + hc.PLACE
for c in cols_i:
    sc = []
    for _ in range(5):
        z = nh[CTX + hc.PLACE].copy(); z[c] = z[c].sample(frac=1, random_state=rs.randint(1e6)).values; sc.append(hc.mae(nh.top, ctx_model.predict(z)) - base_mae)
    imp[c] = np.mean(sc)
imp = pd.Series(imp).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 4.8)); ax.barh(imp.index, imp.values, color=BLUE); ax.set_xlabel("rise in average miss when the column is shuffled (points)"); ax.grid(axis="y", alpha=0)
R["top permutation feature"] = imp.index[-1]
rep.fig(fig, "perm_importance", f"Shuffling '{imp.index[-1]}' raises the miss by {imp.iloc[-1]:.2f} points, more than any other column; the three most useful are {', '.join(imp.index[-3:][::-1])}.", S)
import shap
samp = trn.sample(min(2000, len(trn)), random_state=1)
sv = shap.TreeExplainer(ctx_model).shap_values(samp[cols_i]); ms = pd.Series(np.abs(sv).mean(0), index=cols_i).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 4.8)); ax.barh(ms.index, ms.values, color=GREEN); ax.set_xlabel("average size of the push on the prediction (points)"); ax.grid(axis="y", alpha=0)
R["top SHAP feature"] = ms.index[-1]
rep.fig(fig, "shap_importance", f"On 2,000 training rows the biggest average push on a prediction comes from '{ms.index[-1]}' ({ms.iloc[-1]:.2f} points), then '{ms.index[-2]}' ({ms.iloc[-2]:.2f}).", S)
agree = hc.spearman(imp.reindex(ms.index), ms); R["agreement of the two importance rankings"] = agree
# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for a_, c in zip(ax, ["resp", "log_n", "state_mean"]):
    xs = np.linspace(samp[c].quantile(.02), samp[c].quantile(.98), 25); pd_ = []
    for v in xs: z = samp[cols_i].copy(); z[c] = v; pd_.append(ctx_model.predict(z).mean())
    a_.plot(xs, pd_, color=BLUE, lw=2); a_.set_xlabel({"resp": "response rate (%)", "log_n": "log of survey count", "state_mean": "average top of other hospitals in the state"}[c]); a_.set_ylabel("average predicted top")
rr = np.array(ax[0].lines[0].get_ydata()); R["predicted top rise across response rate range"] = float(rr[-1] - rr[0])
rep.fig(fig, "partial_dependence", f"Moving the response rate from its 2nd to its 98th percentile alone shifts the average prediction by {rr[-1]-rr[0]:+.1f} points; survey count and the state average are the other two curves.", S)
print(rep.count(), "figures in total")

# %% [markdown]
# ## 7. The headline: hospital, context or luck?
# Same split as in notebook 2, now with exam numbers. For the sealed hospitals the context share is the exam R squared. The stable ceiling (ICC) comes from development hospitals in notebook 1, because it needs several readings per hospital from windows that share no patients.

# %%
S = "6. The answer"
icc = R["variance split: icc"]; r2_ctx = max(r2n[0], 0); r2_sh = hc.r2(kn.top, kn.shrunk); r2_ctx_kn = hc.r2(kn.top, kn.prior)
parts = [r2_ctx_kn, max(r2_sh - r2_ctx_kn, 0), max(icc - r2_sh, 0), 1 - max(icc, r2_sh)]; labs = ["context (type, owner, place, size, response rate)", "added by the hospital's own history", "stable but not captured", "luck and year-to-year change"]
fig, ax = plt.subplots(figsize=(8, 2.8)); left = 0
for p_, l_, c_ in zip(parts, labs, [BLUE, GREEN, GOLD, GREY]): ax.barh(0, p_ * 100, left=left, color=c_, label=f"{l_}: {p_*100:.0f}%"); left += p_ * 100
ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_xlabel("% of the variance of one hospital's 2020 score (known hospitals)"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.4))
for k_, v_ in zip(["context", "added by history", "stable not captured", "luck"], parts): R[f"EXAM variance share: {k_}"] = float(v_)
rep.fig(fig, "exam_context_vs_hospital_vs_luck", f"In 2020, context explains {parts[0]*100:.0f}% of the spread in a hospital's score, its own history adds {parts[1]*100:.0f}%, {parts[2]*100:.0f}% is stable but unexplained and about {parts[3]*100:.0f}% is luck or change.", S)
print("done", rep.count(), "figures")
