# %% [markdown]
# # Inside Airbnb London, part 3: the sealed exam, fairness across areas, and what the model learned
#
# **The exam.** Whole boroughs were set aside before any analysis, and exam rows whose host also has a dev listing were removed. The final model is trained on all dev data, then scored ONCE on the exam boroughs. I decided the settings in notebook 2; nothing here changes them.
#
# **Fairness question.** Does the price model make bigger or one-sided mistakes in some parts of London? I measure this two ways: on the exam boroughs (never seen), and on every dev borough using predictions made while that borough was held out.
#
# **Words.** *Bias* = median signed % error (above 0 means prices predicted too high). *MdAPE* = median absolute % error. *Calibration* = when the model says 150 pounds, do listings really cost about 150?

# %%
import sys, pathlib, warnings, os, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from data import SMOKE, DATA, load_geo, borough_polygons
from features import get_table, make_folds, sample, ladder, GROUPS, exam_boroughs
from models import XY, gbm, gbm_clf, GroupMedian, GeoKNN, scores, cluster_bootstrap, pdp, ice
from geo import choropleth
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report("/tmp/airbnb_smoke" if SMOKE else PROJ)
SEC = {"A": "12 Final exam", "B": "13 Fairness across areas", "C": "14 What the model learned", "D": "15 Occupancy on the exam"}
BOOT = int(os.environ.get("AIRBNB_BOOT", "40" if SMOKE else "200"))
d = get_table(); dev = d[d["split"] == "dev"]; dp = dev[dev["priced"]].reset_index(drop=True)
ex = d[(d["split"] == "exam") & d["priced"]].reset_index(drop=True)
poly = borough_polygons(load_geo()); sealed = exam_boroughs(d)
print(f"dev priced {len(dp):,} | exam priced {len(ex):,} in boroughs {sealed} | rows set aside for shared hosts {int((d['split'] == 'shared_host').sum()):,}")
assert not set(dp["id"]) & set(ex["id"]) and not set(dp["host_id"].dropna()) & set(ex["host_id"].dropna()), "host or listing on both sides"
CACHE = DATA / "cache"; CACHE.mkdir(exist_ok=True)
bp = json.loads((CACHE / "best_params.json").read_text()) if (CACHE / "best_params.json").exists() else {}
print("settings from notebook 2:", bp or "defaults (notebook 2 not run)")
FULL = ladder()["text"]
rep.result("exam listings with a price", int(len(ex))); rep.result("exam boroughs", ", ".join(sealed))

# %% [markdown]
# ## A. The exam, opened once

# %%
with stage("final fit", 600):
    Xd, yd = XY(dp, FULL)
    model = gbm(**bp, n_estimators=300).fit(Xd, yd)      # fits in seconds, so no cache is needed
Xe, ye = XY(ex, FULL)
for c in Xe.columns:
    if str(Xd[c].dtype) == "category": Xe[c] = pd.Categorical(Xe[c].astype(object), categories=Xd[c].cat.categories)
pe = model.predict(Xe)
sc_m = scores(ye, pe)
# baselines fitted on dev, scored on exam
bl = {}
bl["Overall median"] = np.full(len(ex), np.median(yd))
bl["Median by room type"] = GroupMedian(("room_type",)).fit(dp[["room_type"]], yd).predict(ex[["room_type"]])
bl["15 nearest listings on the map"] = GeoKNN(15).fit(dp[["room_type", "latitude", "longitude"]], yd).predict(ex[["room_type", "latitude", "longitude"]])
sc_b = {k: scores(ye, v) for k, v in bl.items()}
best_b = max(sc_b, key=lambda k: sc_b[k]["r2"])
ci, draws = cluster_bootstrap(ye, pe, ex["host_id"].to_numpy(), {"r2": lambda a, b: scores(a, b)["r2"], "mdape": lambda a, b: scores(a, b)["mdape"], "mae": lambda a, b: scores(a, b)["mae_gbp"]}, n=BOOT)
ci_b, _ = cluster_bootstrap(ye, bl[best_b], ex["host_id"].to_numpy(), {"r2": lambda a, b: scores(a, b)["r2"], "mdape": lambda a, b: scores(a, b)["mdape"]}, n=BOOT)
rng = np.random.default_rng(1)
print(pd.DataFrame({"model": sc_m, **{k: v for k, v in sc_b.items()}}).round(3))
rep.result("EXAM R2", float(sc_m["r2"])); rep.result("EXAM R2 low", ci["r2"][0]); rep.result("EXAM R2 high", ci["r2"][1])
rep.result("EXAM typical miss (MdAPE)", float(sc_m["mdape"])); rep.result("EXAM mean absolute error pounds", float(sc_m["mae_gbp"]))
rep.result("EXAM best baseline", best_b); rep.result("EXAM best baseline R2", float(sc_b[best_b]["r2"])); rep.result("EXAM best baseline MdAPE", float(sc_b[best_b]["mdape"]))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); names = list(sc_b) + ["LightGBM (final)"]
r2s = [sc_b[k]["r2"] for k in sc_b] + [sc_m["r2"]]; md = [sc_b[k]["mdape"] for k in sc_b] + [sc_m["mdape"]]
ax[0].barh(names, r2s, color=["#9ecae1"] * len(sc_b) + ["#08519c"]); ax[0].errorbar(sc_m["r2"], len(names) - 1, xerr=[[max(sc_m["r2"] - ci["r2"][0], 0)], [max(ci["r2"][1] - sc_m["r2"], 0)]], color="k", capsize=4); ax[0].set_xlabel("R-squared on exam boroughs")
ax[1].barh(names, np.array(md) * 100, color=["#fdd0a2"] * len(sc_b) + ["#e6550d"]); ax[1].set_yticklabels([]); ax[1].set_xlabel("typical miss, % of true price")
rep.fig(fig, "exam_scores", f"On {len(ex):,} listings in unseen boroughs the final model scores R-squared {sc_m['r2']:.2f} (95% range {ci['r2'][0]:.2f} to {ci['r2'][1]:.2f}, redrawing whole hosts {BOOT} times) with a typical miss of {sc_m['mdape']:.0%}. The best simple rule, '{best_b}', gets {sc_b[best_b]['r2']:.2f} and {sc_b[best_b]['mdape']:.0%}.", SEC["A"])

fig, ax = plt.subplots(figsize=(5.8, 5.2)); ax.hexbin(np.exp(pe), np.exp(ye), gridsize=40, bins="log", cmap="Blues", mincnt=1, xscale="log", yscale="log")
lim = [min(np.exp(pe).min(), np.exp(ye).min()), max(np.exp(pe).max(), np.exp(ye).max())]; ax.plot(lim, lim, "--", color="#d62728"); ax.set_xlabel("predicted price"); ax.set_ylabel("actual price"); ax.set_title("Exam: predicted against actual")
within = float((np.abs(np.exp(pe) - np.exp(ye)) / np.exp(ye) <= .2).mean())
rep.fig(fig, "exam_pred_vs_actual", f"{within:.0%} of exam listings are predicted within 20% of the true price. The dashed line is a perfect prediction.", SEC["A"])

err = (np.exp(pe) - np.exp(ye)) / np.exp(ye)
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.hist(np.clip(err, -1, 2) * 100, bins=70, color="#4c78a8"); ax.axvline(0, color="#d62728"); ax.set_xlabel("percentage error (clipped at -100% and +200%)"); ax.set_ylabel("listings"); ax.set_title("Exam errors")
rep.fig(fig, "exam_error_hist", f"The median error is {np.median(err):+.1%} (above 0 = predicted too high) and the middle half of errors runs from {np.percentile(err, 25):+.0%} to {np.percentile(err, 75):+.0%}. {(err > 1).mean():.1%} of listings are predicted more than double the real price.", SEC["A"])

q = pd.qcut(pe, 10, labels=False, duplicates="drop"); cal = pd.DataFrame({"p": np.exp(pe), "y": np.exp(ye), "q": q}).groupby("q").agg(p=("p", "median"), y=("y", "median"), n=("y", "size"))
fig, ax = plt.subplots(figsize=(5.8, 5)); ax.plot(cal["p"], cal["y"], "o-", color="#08519c"); lim = [cal.min().min() * .9, cal.max().max() * 1.1]; ax.plot(lim, lim, "--", color="#d62728"); ax.set_xlabel("median predicted price in the decile"); ax.set_ylabel("median actual price"); ax.set_title("Calibration on the exam")
top_gap = (cal["p"] / cal["y"] - 1).iloc[-1]; bot_gap = (cal["p"] / cal["y"] - 1).iloc[0]
rep.fig(fig, "exam_calibration", f"In the lowest tenth of predictions the model is {bot_gap:+.0%} off the real median; in the highest tenth {top_gap:+.0%}. Dots on the dashed line would mean predictions can be read at face value.", SEC["A"])
rep.result("exam calibration gap, lowest decile", float(bot_gap)); rep.result("exam calibration gap, highest decile", float(top_gap))

# %% [markdown]
# ### Where does the exam model miss? (error analysis)
# **Why:** one average hides the groups that suffer. I cut errors by price band, room type, distance and host type.

# %%
ex = ex.assign(pred=np.exp(pe), act=np.exp(ye)); ex["pe"] = (ex["pred"] - ex["act"]) / ex["act"]; ex["ape"] = ex["pe"].abs()
def cut_fig(col_or_series, name, title, take_fn, order=None):
    g = ex.groupby(col_or_series, observed=True).agg(n=("ape", "size"), mdape=("ape", "median"), bias=("pe", "median"))
    g = g[g["n"] >= 5]
    if order: g = g.reindex([o for o in order if o in g.index])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].bar(g.index.astype(str), g["mdape"] * 100, color="#f58518"); ax[0].set_ylabel("typical miss, %"); ax[0].tick_params(axis="x", rotation=30, labelsize=8)
    ax[1].bar(g.index.astype(str), g["bias"] * 100, color=["#e45756" if v > 0 else "#4c78a8" for v in g["bias"]]); ax[1].axhline(0, color="k", lw=.6); ax[1].set_ylabel("bias, % (above 0 = too high)"); ax[1].tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle(title); rep.fig(fig, name, take_fn(g) if len(g) else "Too few exam listings in every group to report.", SEC["A"]); return g
gp = cut_fig(pd.qcut(ex["act"], 5, labels=False, duplicates="drop").map(lambda i: f"fifth {int(i) + 1}"), "exam_by_price_band", "Exam errors by true price fifth", lambda g: f"Bias is {g['bias'].iloc[0]:+.0%} in the cheapest fifth and {g['bias'].iloc[-1]:+.0%} in the priciest{', the usual squeeze toward the middle' if g['bias'].iloc[0] > 0 > g['bias'].iloc[-1] else ''}. Typical miss: {g['mdape'].iloc[0]:.0%} cheapest, {g['mdape'].iloc[-1]:.0%} priciest.")
cut_fig(ex["room_type"].astype(str), "exam_by_room_type", "Exam errors by room type", lambda g: f"Typical miss ranges from {g['mdape'].min():.0%} ({g['mdape'].idxmin()}) to {g['mdape'].max():.0%} ({g['mdape'].idxmax()}).")
cut_fig(pd.cut(ex["dist_centre_km"], [0, 3, 6, 10, 15, 100], labels=["0-3 km", "3-6", "6-10", "10-15", "15+"]), "exam_by_distance", "Exam errors by distance to the centre", lambda g: f"Typical miss is {g['mdape'].iloc[0]:.0%} near the centre and {g['mdape'].iloc[-1]:.0%} in the outer band; bias runs {g['bias'].min():+.0%} to {g['bias'].max():+.0%}.", ["0-3 km", "3-6", "6-10", "10-15", "15+"])
cut_fig(np.where(ex["host_commercial"] == 1, "host with 5+ listings", np.where(ex["host_multi"] == 1, "host with 2-4", "single-listing host")), "exam_by_host_type", "Exam errors by host type", lambda g: f"Typical miss is {g['mdape'].min():.0%} for {g['mdape'].idxmin()} and {g['mdape'].max():.0%} for {g['mdape'].idxmax()}.")
worst = ex.sort_values("ape", ascending=False).head(12)[["id", "neighbourhood_cleansed", "room_type", "property_type", "accommodates", "act", "pred", "pe"]].round(2)
print("12 worst exam misses:"); print(worst.to_string())

# %% [markdown]
# ## B. Is the model fair to every part of London?
# **How I measure it.** For every dev borough I use the prediction made when that borough was held out (3 borough folds, final settings), so each borough is judged by a model that never saw it. The exam boroughs add 5 more. For each borough I report its typical miss and its bias. Fair means similar misses and no systematic over- or under-pricing of one area.

# %%
fo = make_folds(dp, "borough"); oof = np.full(len(dp), np.nan)
with stage("out-of-fold predictions", 600):
    for tr, va in fo:
        oof[va] = gbm(**bp, n_estimators=300).fit(Xd.iloc[tr], yd[tr]).predict(Xd.iloc[va])
dp["pred"] = np.exp(oof); dp["act"] = np.exp(yd); dp["pe"] = (dp["pred"] - dp["act"]) / dp["act"]; dp["ape"] = dp["pe"].abs()
allp = pd.concat([dp.assign(origin="dev, held out"), ex.assign(origin="exam")], ignore_index=True)
bb = allp.groupby("neighbourhood_cleansed").agg(n=("ape", "size"), mdape=("ape", "median"), bias=("pe", "median"), med_price=("act", "median")); bb = bb[bb["n"] >= 10]
print(bb.round(3).sort_values("mdape").to_string())
bs = bb.sort_values("bias")
fig, ax = plt.subplots(figsize=(7.5, max(4, .25 * len(bs)) + .5)); ax.barh(bs.index, bs["bias"] * 100, color=["#e45756" if v > 0 else "#4c78a8" for v in bs["bias"]]); ax.axvline(0, color="k", lw=.6); ax.tick_params(axis="y", labelsize=8)
ax.set_xlabel("bias, % (right = predicted too high)"); ax.set_title("Bias by borough, each predicted while held out")
share_pos = (bb["bias"] > 0).mean()
rep.fig(fig, "fair_bias_by_borough", f"Bias runs from {bb['bias'].min():+.0%} ({bb['bias'].idxmin()}) to {bb['bias'].max():+.0%} ({bb['bias'].idxmax()}); {share_pos:.0%} of the {len(bb)} boroughs are over-priced. The spread between boroughs is {(bb['bias'].max() - bb['bias'].min()) * 100:.0f} points.", SEC["B"])
rep.result("bias spread between boroughs (points)", float(bb["bias"].max() - bb["bias"].min())); rep.result("borough typical-miss range", f"{bb['mdape'].min():.0%} to {bb['mdape'].max():.0%}")

ms = bb.sort_values("mdape")
fig, ax = plt.subplots(figsize=(7.5, max(4, .25 * len(ms)) + .5)); ax.barh(ms.index, ms["mdape"] * 100, color="#f58518"); ax.tick_params(axis="y", labelsize=8); ax.set_xlabel("typical miss, % of true price"); ax.set_title("Typical miss by borough")
rep.fig(fig, "fair_mdape_by_borough", f"Typical miss runs from {ms['mdape'].min():.0%} ({ms.index[0]}) to {ms['mdape'].max():.0%} ({ms.index[-1]}), a gap of {(ms['mdape'].max() - ms['mdape'].min()) * 100:.0f} points.", SEC["B"])

vals = bb["bias"].to_dict(); fig, ax = plt.subplots(figsize=(7.5, 6))
lim = max(abs(bb["bias"]).max(), .05); pc = choropleth(ax, poly, vals, cmap="RdBu_r", vmin=-lim, vmax=lim); fig.colorbar(pc, ax=ax, shrink=.7).set_label("bias (red = too high, blue = too low)"); ax.set_title("Where the model over- and under-prices")
rep.fig(fig, "fair_bias_map", f"Over-priced boroughs (red) number {(bb['bias'] > 0.02).sum()} and under-priced (blue) {(bb['bias'] < -0.02).sum()} of {len(bb)} (2% dead zone). Grey = fewer than 10 listings.", SEC["B"])

rho_f, p_f = stats.spearmanr(bb["med_price"], bb["bias"]) if len(bb) > 4 else (np.nan, np.nan)
fig, ax = plt.subplots(figsize=(6.5, 4.4)); ax.scatter(bb["med_price"], bb["bias"] * 100, s=bb["n"] / bb["n"].max() * 200 + 15, color="#4c78a8", alpha=.7)
for b, r in bb.iterrows(): ax.annotate(b[:12], (r["med_price"], r["bias"] * 100), fontsize=6)
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("borough median price (pounds)"); ax.set_ylabel("bias, %"); ax.set_title("Do pricey areas get under-priced?")
rep.fig(fig, "fair_bias_vs_price", f"Rank correlation between a borough's median price and its bias is {rho_f:.2f} (p = {p_f:.2f}, {len(bb)} boroughs). {'Pricier areas are under-priced more' if rho_f < -.3 else 'There is no strong tilt by area price level' if abs(rho_f) < .3 else 'Pricier areas are over-priced more'}.", SEC["B"])
rep.result("rank corr borough price vs bias", float(rho_f))

fig, ax = plt.subplots(figsize=(6, 4.2)); ax.scatter(bb["n"], bb["mdape"] * 100, color="#59a14f"); ax.set_xscale("log"); ax.set_xlabel("listings in the borough (log scale)"); ax.set_ylabel("typical miss, %"); ax.set_title("Do thin boroughs get worse predictions?")
rho_n = stats.spearmanr(bb["n"], bb["mdape"])[0] if len(bb) > 4 else np.nan
rep.fig(fig, "fair_size_vs_error", f"Rank correlation between how many listings a borough has and its typical miss is {rho_n:.2f}. {'Smaller boroughs are harder' if rho_n < -.3 else 'Size of the borough does not decide the error'}.", SEC["B"])

groups = [g["ape"].to_numpy() for _, g in allp.groupby("neighbourhood_cleansed") if len(g) >= 10]
kw = stats.kruskal(*groups) if len(groups) > 2 else None
tier = pd.qcut(allp["neighbourhood_cleansed"].map(bb["med_price"]), 3, labels=["cheapest third of boroughs", "middle third", "priciest third"], duplicates="drop")
tt = allp.groupby(tier, observed=True).agg(n=("ape", "size"), mdape=("ape", "median"), bias=("pe", "median"))
print(tt.round(3)); print("Kruskal-Wallis across boroughs:", kw)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6)); ax[0].bar(tt.index.astype(str), tt["mdape"] * 100, color="#f58518"); ax[0].tick_params(axis="x", rotation=20, labelsize=7); ax[0].set_ylabel("typical miss, %")
ax[1].bar(tt.index.astype(str), tt["bias"] * 100, color=["#e45756" if v > 0 else "#4c78a8" for v in tt["bias"]]); ax[1].axhline(0, color="k", lw=.6); ax[1].tick_params(axis="x", rotation=20, labelsize=7); ax[1].set_ylabel("bias, %")
fig.suptitle("Area price tiers (boroughs grouped by their median price)")
rep.fig(fig, "fair_by_area_tier", f"Cheapest-third boroughs: typical miss {tt['mdape'].iloc[0]:.0%}, bias {tt['bias'].iloc[0]:+.0%}. Priciest-third: miss {tt['mdape'].iloc[-1]:.0%}, bias {tt['bias'].iloc[-1]:+.0%}. A Kruskal-Wallis test of the miss across boroughs gives p = {kw.pvalue:.3g}, so differences between boroughs are {'real beyond chance' if kw.pvalue < .05 else 'not distinguishable from chance'}." if kw is not None and len(tt) == 3 else "Too few boroughs to tier in this run.", SEC["B"])
if kw is not None: rep.result("Kruskal-Wallis p, miss across boroughs", float(kw.pvalue))

# mitigation: a straight-line recalibration on dev predictions, tested on the exam
slope_, icpt_ = np.polyfit(oof, yd, 1)
pe_fix = icpt_ + slope_ * pe; err_fix = (np.exp(pe_fix) - ex["act"]) / ex["act"]
def spread(e, frame):
    g = pd.DataFrame({"e": e.to_numpy(), "b": frame["neighbourhood_cleansed"].to_numpy()}).groupby("b")["e"].agg(["median", "size"]); g = g[g["size"] >= 5]
    return (g["median"].max() - g["median"].min()) if len(g) > 1 else np.nan
sp0, sp1 = spread(ex["pe"], ex), spread(err_fix, ex)
fig, ax = plt.subplots(figsize=(7, 3.8)); lab = ["biggest borough bias gap", "overall typical miss", "overall median bias"]
v0 = [sp0, ex["ape"].median(), ex["pe"].median()]; v1 = [sp1, err_fix.abs().median(), err_fix.median()]
xs = np.arange(3); ax.bar(xs - .2, np.array(v0) * 100, .4, label="as predicted", color="#4c78a8"); ax.bar(xs + .2, np.array(v1) * 100, .4, label="after straight-line recalibration", color="#59a14f"); ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("%"); ax.legend(fontsize=8); ax.set_title("Can a simple fix narrow the gaps? (fitted on dev, tested on exam)")
rep.fig(fig, "fair_mitigation", f"A straight-line recalibration fitted on dev predictions changes the exam borough bias gap from {sp0:.0%} to {sp1:.0%} and the typical miss from {v0[1]:.0%} to {v1[1]:.0%}. It {'narrows' if sp1 < sp0 else 'does not narrow'} the area gap; it can only fix errors that share a direction across all areas.", SEC["B"])
rep.result("exam bias gap before / after recalibration", f"{sp0:.3f} / {sp1:.3f}")

# %% [markdown]
# ## C. What the model learned (two methods that should agree)
# **Permutation importance:** shuffle one column and see how much the exam score drops. **SHAP:** split each prediction into a contribution per column. If both name the same top columns I trust the story more.

# %%
from sklearn.inspection import permutation_importance
n_ex = min(len(ex), 3000); sx = Xe.sample(n_ex, random_state=0); sy = ye[sx.index]
with stage("permutation importance", 400):
    pi = permutation_importance(model, sx, sy, n_repeats=3 if SMOKE else 5, random_state=0, n_jobs=1, scoring="r2")
PI = pd.Series(pi.importances_mean, index=sx.columns).sort_values(); PIs = pd.Series(pi.importances_std, index=sx.columns)[PI.index]
top = PI.tail(20)
fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(top.index, top.values, xerr=np.clip(PIs[top.index].values, 0, None), color="#4c78a8"); ax.set_xlabel("drop in R-squared when the column is shuffled"); ax.set_title("Permutation importance (exam sample)")
rep.fig(fig, "perm_importance", f"Shuffling '{PI.index[-1]}' costs {PI.iloc[-1]:.3f} R-squared, then '{PI.index[-2]}' ({PI.iloc[-2]:.3f}) and '{PI.index[-3]}' ({PI.iloc[-3]:.3f}). {(PI <= 0).sum()} of {len(PI)} columns cost nothing or less.", SEC["C"])
import shap
with stage("shap", 400):
    sh_x = Xe.sample(min(len(Xe), 2000), random_state=1); sv = shap.TreeExplainer(model).shap_values(sh_x)
SH = pd.Series(np.abs(sv).mean(axis=0), index=sh_x.columns).sort_values()
top_s = SH.tail(20)
fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(top_s.index, top_s.values, color="#59a14f"); ax.set_xlabel("average size of the push on log price (SHAP)"); ax.set_title("SHAP importance (2,000 exam rows)")
rep.fig(fig, "shap_importance", f"Largest average push: '{SH.index[-1]}' ({SH.iloc[-1]:.3f} log-price units, about {np.exp(SH.iloc[-1]) - 1:.0%} of a price), then '{SH.index[-2]}' and '{SH.index[-3]}'.", SEC["C"])
both = pd.concat([PI.rename("perm"), SH.rename("shap")], axis=1).dropna(); rho_ps = stats.spearmanr(both["perm"], both["shap"])[0]
top5p, top5s = set(PI.tail(5).index), set(SH.tail(5).index)
fig, ax = plt.subplots(figsize=(5.8, 5)); ax.scatter(both["perm"], both["shap"], color="#b07aa1")
for c in set(PI.tail(6).index) | set(SH.tail(6).index): ax.annotate(c, (both.loc[c, "perm"], both.loc[c, "shap"]), fontsize=7)
ax.set_xlabel("permutation importance"); ax.set_ylabel("mean |SHAP|"); ax.set_title("Do the two methods agree?")
rep.fig(fig, "importance_agreement", f"Rank correlation between the two methods is {rho_ps:.2f}; {len(top5p & top5s)} of the top 5 columns appear in both lists ({', '.join(sorted(top5p & top5s)) or 'none'}).", SEC["C"])
rep.result("permutation vs SHAP rank correlation", float(rho_ps))
grp = {g: SH.reindex([c for c in cols if c in SH.index]).sum() for g, cols in GROUPS.items()}; grp = pd.Series(grp).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.barh(grp.index, grp.values / grp.sum() * 100, color="#4c78a8"); ax.set_xlabel("% of total SHAP size"); ax.set_title("Feature groups")
rep.fig(fig, "shap_groups", f"'{grp.index[-1]}' columns carry {grp.iloc[-1] / grp.sum():.0%} of the model's total push and '{grp.index[0]}' columns {grp.iloc[0] / grp.sum():.0%}.", SEC["C"])

fig, ax = plt.subplots(figsize=(6.5, 4.2)); tc = SH.index[-1]; xv = sh_x[tc].astype(float) if str(sh_x[tc].dtype) != "category" else sh_x[tc].cat.codes
ax.scatter(xv, sv[:, list(sh_x.columns).index(tc)], s=5, alpha=.4, color="#4c78a8"); ax.axhline(0, color="k", lw=.6); ax.set_xlabel(tc); ax.set_ylabel("SHAP value (log price)"); ax.set_title(f"How '{tc}' moves the prediction")
rep.fig(fig, "shap_dependence_top", f"Each dot is one exam listing. The spread of the push for '{tc}' goes from {sv[:, list(sh_x.columns).index(tc)].min():+.2f} to {sv[:, list(sh_x.columns).index(tc)].max():+.2f} log-price units.", SEC["C"])

# partial dependence by hand (4 numeric columns)
fig, axs = plt.subplots(2, 2, figsize=(9, 6.2)); pdcols = [c for c in ["dist_centre_km", "accommodates", "bedrooms", "n_amenities"] if c in Xe.columns]; slopes = {}
sub = Xe.sample(min(len(Xe), 600), random_state=2)
for ax_, c in zip(axs.ravel(), pdcols):
    grid_ = np.unique(np.nanpercentile(Xe[c].astype(float), np.linspace(2, 98, 25))); curve = pdp(model, sub, c, grid_)
    for row in ice(model, sub.sample(min(len(sub), 40), random_state=3), c, grid_)[:40]: ax_.plot(grid_, np.exp(row), color="#9ecae1", lw=.5, alpha=.6)
    ax_.plot(grid_, np.exp(curve), color="#08519c", lw=2); ax_.set_xlabel(c); ax_.set_ylabel("price"); slopes[c] = (grid_[0], np.exp(curve[0]), grid_[-1], np.exp(curve[-1]))
fig.suptitle("Partial dependence (dark line) with 40 single-listing curves (light)")
s_ = slopes.get("dist_centre_km"); sa = slopes.get("accommodates")
rep.fig(fig, "partial_dependence", (f"Moving from {s_[0]:.0f} km to {s_[2]:.0f} km from the centre moves the average prediction from {s_[1]:.0f} to {s_[3]:.0f} pounds. " if s_ else "") + (f"Guests {sa[0]:.0f} to {sa[2]:.0f} moves it from {sa[1]:.0f} to {sa[3]:.0f} pounds." if sa else ""), SEC["C"])

# %% [markdown]
# ## D. Occupancy model on the exam boroughs
# The same rule as notebook 2: facts plus review counts predict the unavailable share of nights 91-365 days ahead. Scored once on exam active listings against the persistence rule.

# %%
def occ_frame(f):
    o = f[(f["availability_365"] > 0) & f["unavail_after90"].notna() & (f["days90"] > 0)].copy(); o["near_unavail"] = o["u90"] / o["days90"]; return o.reset_index(drop=True)
od, oe = occ_frame(dev), occ_frame(d[d["split"] == "exam"])
cols_o = [c for c in GROUPS["structure"] + GROUPS["location"] + GROUPS["host"] + GROUPS["stay_rules"] if c in od.columns] + ["log_price"] + GROUPS["reviews"] + ["number_of_reviews_ltm"]
if len(oe) >= 20:
    Xo, _ = XY(od, cols_o); Xoe, _ = XY(oe, cols_o); yo = od["unavail_after90"].to_numpy(); yoe = oe["unavail_after90"].to_numpy()
    for c in Xoe.columns:
        if str(Xo[c].dtype) == "category": Xoe[c] = pd.Categorical(Xoe[c].astype(object), categories=Xo[c].cat.categories)
    mo = gbm(**bp).fit(Xo, yo); po = mo.predict(Xoe)
    r2 = lambda y_, p_: 1 - ((y_ - p_) ** 2).sum() / ((y_ - y_.mean()) ** 2).sum()
    r_m, r_p, r_g = r2(yoe, po), r2(yoe, oe["near_unavail"].to_numpy()), r2(yoe, np.full(len(yoe), yo.mean()))
    ci_o, _ = cluster_bootstrap(yoe, po, oe["host_id"].to_numpy(), {"r2": r2}, n=BOOT)
    fig, ax = plt.subplots(figsize=(7, 3.4)); ax.barh(["Overall mean", "Persistence rule", "LightGBM + review counts"], [r_g, r_p, r_m], color=["#9ecae1", "#6baed6", "#08519c"]); ax.set_xlabel("R-squared on exam boroughs")
    rep.fig(fig, "exam_occupancy", f"On {len(oe):,} exam active listings the occupancy model scores R-squared {r_m:.2f} (95% range {ci_o['r2'][0]:.2f} to {ci_o['r2'][1]:.2f}) against {r_p:.2f} for the persistence rule and {r_g:.2f} for the overall mean. The target is unavailable nights, which include host blocking.", SEC["D"])
    rep.result("EXAM occupancy R2 / persistence R2", f"{r_m:.3f} / {r_p:.3f}")
else:
    print("too few exam active listings in this run for the occupancy exam"); rep.result("EXAM occupancy", "skipped, too few listings")
print("figures so far:", rep.count())
