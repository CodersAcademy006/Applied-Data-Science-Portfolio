# %% [markdown]
# # Used cars, part 3: the final exam, honest price ranges, and who looks cheap or dear
#
# Notebooks 01 and 02 never touched the newest 15% of listings (the exam) or any car that also sits in it. Now I open them once.
#
# **What this notebook answers**
# 1. How far off is the price model on cars it has never seen, and is that better than the best simple rule? (with bootstrap ranges)
# 2. A single price guess is not enough for a buyer. Can the model give a **range** that really contains the asking price 90% of the time? Two methods: quantile models, and a split-conformal range. Both are checked for **coverage**.
# 3. Where is the model worse: which brands, states, price bands and kinds of listing?
# 4. Which states and regions list cheaper or dearer than the model expects, and is that spread bigger than luck?
# 5. What does the model rely on? Two methods (permutation importance and SHAP) and partial dependence, tied back to the depreciation story.
#
# **Words used here**
# * **Quantile model**: a model trained to predict a chosen point in the price spread, for example the 5th and the 95th percentile of price for cars like this one. Together they form a 90% range.
# * **Split-conformal range**: take the model's usual miss on a set of cars it was not trained on, and add and subtract the 90th percentile of that miss. It is simple and has a coverage promise when the cars are alike.
# * **Coverage**: the share of listings whose real asking price falls inside the range. A 90% range should cover about 90%.
# * **Calibration**: whether the nominal level (the 90% I asked for) equals the real coverage.
# * **Over- and under-priced listing**: asking below the model's guess is a listing that looks cheap for what it is. Above is dear. It does not say the car is a bargain, because the model can miss things a buyer can see.
# * **Permutation importance**: shuffle one column and see how much the error grows. **SHAP**: how much each column pushed one prediction up or down. **Partial dependence**: the model's average price as I sweep one column and keep the rest as they are.
# * **Bootstrap**: re-draw the exam listings with replacement many times and recompute the score. The spread of the results is the luck in the number.

# %%
import os, sys, pathlib, warnings, time, json
if os.environ.get("USEDCARS_SAMPLE") == "1": os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib, shap
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from reportkit import Report, stage
from data import SMOKE, CLEAN, POST_YEAR
from features import add_features, fit_vocab, split_exam, CATS, NUMS
from models import hgb, MedianRule, BandRule, SEED
from nbutil import paths, say, verdict, usd, N
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep"); _, OUT = paths(HERE); rep = Report(OUT); cfg = rep.res
CACHE = OUT / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(CLEAN); dev, exam, cut = split_exam(df)
assert dev.posting_date.max() < cut <= exam.posting_date.min() and not set(dev.grp) & set(exam.grp), "exam cars must be unseen"
vocab = fit_vocab(dev); Xd, yd = add_features(dev, vocab), dev.y; Xe, ye = add_features(exam, vocab), exam.y
params = json.loads(cfg["final params (json)"]); rule_name = cfg["best simple rule"]
RULES = {"A: one number": MedianRule(()), "B: brand": MedianRule((("manufacturer",),)), "C: brand + age band": BandRule((("manufacturer", "age_band"), ("manufacturer",))),
         "D: brand + model + age band": BandRule((("manufacturer", "model_g", "age_band"), ("manufacturer", "age_band"), ("manufacturer",)))}
print(f"dev {len(dev):,} | exam {len(exam):,} (posted {cut.date()} or later, cars unseen) | final settings {params} | rule to beat: {rule_name}")

# %% [markdown]
# ## 1. The final exam (opened once)
# Fit on every dev listing, predict the exam listings, write the numbers down. The fitted model is cached on disk, so a re-run does not refit.

# %%
import hashlib; H = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]; mf = CACHE / f"final_model_{H}.joblib"
with stage("final fit", 900):
    if mf.exists(): model = joblib.load(mf)
    else: model = hgb(**params).fit(Xd, yd); joblib.dump(model, mf)
    rule = RULES[rule_name].fit(Xd, yd)
pm, pr = model.predict(Xe), rule.predict(Xe)          # the one and only look at the exam predictions
yv = ye.values; E = exam.assign(pm=pm, pr=pr, signed=np.exp(pm - yv) - 1, ape=np.abs(np.exp(pm - yv) - 1), ape_r=np.abs(np.exp(pr - yv) - 1), res=yv - pm, pred_price=np.exp(pm))
E = E.join(Xe[["age", "n_missing", "cond_rank"]].rename(columns={"age": "age_y"}))
def sc(ape, dollars): return {"typical": float(np.median(ape)), "mae": float(np.mean(dollars)), "w20": float(np.mean(ape <= .2))}
S_m, S_r = sc(E.ape, np.abs(np.exp(pm) - exam.price)), sc(E.ape_r, np.abs(np.exp(pr) - exam.price))
r2 = 1 - ((yv - pm) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
print("EXAM model:", S_m, "| rule:", S_r, "| R2 on log price:", round(float(r2), 4))
for k, v in (("EXAM typical miss (model)", S_m["typical"]), ("EXAM typical miss (best rule)", S_r["typical"]), ("EXAM average miss in dollars (model)", S_m["mae"]), ("EXAM average miss in dollars (best rule)", S_r["mae"]),
             ("EXAM share within 20% (model)", S_m["w20"]), ("EXAM share within 20% (best rule)", S_r["w20"]), ("EXAM R2 on log price", r2)): rep.result(k, round(float(v), 4))

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8)); hb = ax[0].hexbin(pm, yv, gridsize=50, cmap="Blues", mincnt=1, bins="log"); plt.colorbar(hb, ax=ax[0], label="exam listings (log scale)"); lim = [yv.min(), yv.max()]; ax[0].plot(lim, lim, c="#c0504d"); ax[0].set_xlabel("predicted log price"); ax[0].set_ylabel("actual log price")
ax[1].hist(np.clip(E.signed, -1, 2) * 100, bins=100, alpha=.7, label="model", color="#4c78a8"); ax[1].hist(np.clip(np.exp(pr - yv) - 1, -1, 2) * 100, bins=100, alpha=.5, label=f"best rule ({rule_name[:1]})", color="#f58518"); ax[1].set_xlabel("miss in % of the asking price (clipped to -100%..+200%)"); ax[1].legend(frameon=False)
rep.fig(fig, "exam_predicted_vs_actual", f"On {len(E):,} exam listings the model's typical miss is {100*S_m['typical']:.1f}% and its average miss is {usd(S_m['mae'])}; {100*S_m['w20']:.0f}% land within 20%. The best simple rule gets {100*S_r['typical']:.1f}% typical miss and {usd(S_r['mae'])} average miss.", "6. The final exam")

# %% [markdown]
# ## 2. Is the gain over the rule real? Bootstrap
# I re-draw the exam listings 200 times (30 in the quick test) and recompute the scores for both. The model and rule are scored on the same draw, so the difference per draw is a fair paired comparison.

# %%
rng = np.random.default_rng(SEED); B = N["boot"]; dol_m, dol_r = np.abs(np.exp(pm) - exam.price.values), np.abs(np.exp(pr) - exam.price.values)
boot = []
for _ in range(B):
    ix = rng.integers(0, len(E), len(E)); boot.append((np.median(E.ape.values[ix]), np.median(E.ape_r.values[ix]), dol_m[ix].mean(), dol_r[ix].mean(), (E.ape.values[ix] <= .2).mean(), (E.ape_r.values[ix] <= .2).mean()))
bt = pd.DataFrame(boot, columns=["typ_m", "typ_r", "mae_m", "mae_r", "w_m", "w_r"]); ci = lambda s: (s.quantile(.025), s.quantile(.975))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a_, (m_, r_), t, f in zip(ax, [("typ_m", "typ_r"), ("mae_m", "mae_r"), ("w_m", "w_r")], ["typical miss (%)", "average miss ($)", "within 20% (%)"], [100, 1, 100]):
    for i, (c, col) in enumerate([(m_, "#4c78a8"), (r_, "#f58518")]):
        lo, hi = ci(bt[c]); a_.bar(i, f * bt[c].mean(), color=col, yerr=[[f * (bt[c].mean() - lo)], [f * (hi - bt[c].mean())]], capsize=6)
    a_.set_xticks([0, 1]); a_.set_xticklabels(["model", f"rule {rule_name[:1]}"]); a_.set_ylabel(t)
lo, hi = ci(bt.typ_m)
rep.fig(fig, "bootstrap_ranges", f"Typical miss: model {100*bt.typ_m.mean():.1f}% (95% range {100*lo:.1f} to {100*hi:.1f}), rule {100*bt.typ_r.mean():.1f}% (range {100*ci(bt.typ_r)[0]:.1f} to {100*ci(bt.typ_r)[1]:.1f}). Average miss: model {usd(bt.mae_m.mean())}, rule {usd(bt.mae_r.mean())}. Whiskers are 95% ranges over {B} re-draws.", "6. The final exam")
diff = bt.typ_r - bt.typ_m
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.hist(100 * diff, bins=30, color="#4c78a8"); ax.axvline(0, c="k"); ax.set_xlabel("rule's typical miss minus model's typical miss (percentage points), same re-draw"); ax.set_ylabel("re-draws")
rep.fig(fig, "bootstrap_paired_gain", f"The model beats the rule by {100*diff.mean():.1f} points of typical miss on average (95% range {100*diff.quantile(.025):.1f} to {100*diff.quantile(.975):.1f}). The model is ahead in {100*(diff > 0).mean():.0f}% of re-draws.", "6. The final exam")
rep.result("EXAM gain over best rule, typical miss points (95% range lo)", round(100 * float(diff.quantile(.025)), 3)); rep.result("EXAM gain over best rule, typical miss points (95% range hi)", round(100 * float(diff.quantile(.975)), 3))
rep.result("EXAM typical miss 95% range lo", round(float(lo), 4)); rep.result("EXAM typical miss 95% range hi", round(float(hi), 4))

# %% [markdown]
# ## 3. Bias: does the model lean high or low anywhere?
# **Why:** an average miss of zero can hide a model that is too high for cheap cars and too low for dear ones. I plot the typical signed miss (positive = model above the asking price) against price, age and mileage.

# %%
def curve(ax, x, label, bins=12):
    q = pd.qcut(x, bins, duplicates="drop"); g = E.groupby(q, observed=True).signed.agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75)]); c = E.groupby(q, observed=True)[label].median() if label in E else g.index.map(lambda i: i.mid)
    xs = [i.mid for i in g.index]; ax.plot(xs, 100 * g["median"], marker="o"); ax.fill_between(xs, 100 * g.iloc[:, 1], 100 * g.iloc[:, 2], alpha=.2); ax.axhline(0, c="k", lw=1); return g
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); g1 = curve(ax[0], E.price, "price"); ax[0].set_xscale("log"); ax[0].set_xlabel("asking price ($)"); ax[0].set_ylabel("median miss (%), band = middle half")
g2 = curve(ax[1], E.age_y, "age_y", 10); ax[1].set_xlabel("car age (years)"); g3 = curve(ax[2], E.odometer.fillna(E.odometer.median()), "odometer"); ax[2].set_xlabel("odometer (miles)"); ax[2].xaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
rep.fig(fig, "bias_by_price_age_miles", f"The model runs {100*g1['median'].iloc[0]:+.0f}% high for the cheapest tenth of asking prices and {100*g1['median'].iloc[-1]:+.0f}% for the dearest tenth (positive = model above the ask). By age the median signed miss runs from {100*g2['median'].min():+.0f}% to {100*g2['median'].max():+.0f}%.", "7. Where the model is weaker")
# %% [markdown]
# **Note 3.1.** A model that predicts the middle of the price spread for a group leans high for cheap listings (the cheapest asks in a group are the ones the group guess is above) and low for dear listings. That pattern is a property of any such model. It is a reason to show a range with every guess.
#
# ## 4. Price ranges that cover what they promise
# **Why:** a buyer wants to know "$11,400, give or take what?". I build 90% and 50% ranges two ways and check their real coverage on the exam.
# * **Quantile models**: four models trained to predict the 5th, 25th, 75th and 95th percentile of log price.
# * **Split-conformal**: a model fit on 80% of the dev cars, with the miss measured on the other 20% of cars. The range is the guess plus and minus the matching percentile of that miss.

# %%
ixs = np.random.default_rng(0).permutation(len(Xd))[:min(len(Xd), N["dev"])]
Q = {}
with stage("quantile models", 900):
    for q in (.05, .25, .75, .95):
        f = CACHE / f"q{int(q*100):02d}_{H}.joblib"
        if f.exists(): Q[q] = joblib.load(f)
        else: Q[q] = hgb(**{**params, "loss": "quantile", "quantile": q}).fit(Xd.iloc[ixs], yd.iloc[ixs]); joblib.dump(Q[q], f)
qp = {q: m.predict(Xe) for q, m in Q.items()}
lo90, hi90 = np.minimum(qp[.05], qp[.95]), np.maximum(qp[.05], qp[.95]); lo50, hi50 = np.minimum(qp[.25], qp[.75]), np.maximum(qp[.25], qp[.75])
tr_i, ca_i = next(GroupKFold(5).split(Xd, yd, dev.grp)); tr_i = tr_i[:N["dev"]]
with stage("conformal", 900): m80 = hgb(**params).fit(Xd.iloc[tr_i], yd.iloc[tr_i])
cal = np.abs(yd.iloc[ca_i].values - m80.predict(Xd.iloc[ca_i])); p80 = m80.predict(Xe)
def conf(level):
    k = min(1.0, np.ceil((len(cal) + 1) * level) / len(cal)); w = np.quantile(cal, k); return p80 - w, p80 + w
levels = [.5, .6, .7, .8, .9, .95]; cov_c = [np.mean((lambda l_h: (yv >= l_h[0]) & (yv <= l_h[1]))(conf(l))) for l in levels]
cov_q = {.5: np.mean((yv >= lo50) & (yv <= hi50)), .9: np.mean((yv >= lo90) & (yv <= hi90))}
fig, ax = plt.subplots(figsize=(6.5, 5.5)); ax.plot([.4, 1], [.4, 1], "k--", label="perfect"); ax.plot(levels, cov_c, marker="o", label="split-conformal"); ax.scatter(list(cov_q), list(cov_q.values()), c="#c0504d", s=70, label="quantile models", zorder=3)
ax.set_xlabel("range level I asked for"); ax.set_ylabel("share of exam listings actually inside"); ax.legend(frameon=False)
rep.fig(fig, "interval_calibration", f"Asked for 90%, the quantile range covers {100*cov_q[.9]:.1f}% and the conformal range {100*cov_c[4]:.1f}%. Asked for 50%, the quantile range covers {100*cov_q[.5]:.1f}% and the conformal range {100*cov_c[0]:.1f}%. A point on the dashed line is a range that keeps its promise.", "8. Price ranges and their coverage")
for k, v in (("EXAM coverage of 90% range, quantile models", cov_q[.9]), ("EXAM coverage of 50% range, quantile models", cov_q[.5]), ("EXAM coverage of 90% range, conformal", cov_c[4])): rep.result(k, round(float(v), 4))

# %%
l9, h9 = conf(.9); inside_q = (yv >= lo90) & (yv <= hi90); inside_c = (yv >= l9) & (yv <= h9)
E["in_q"], E["in_c"], E["wq"], E["wc"] = inside_q, inside_c, np.exp(hi90 - lo90) - 1, np.exp(h9 - l9) - 1
E["pband"] = pd.qcut(E.price, 6, duplicates="drop"); E["aband"] = pd.cut(E.age_y, [-1, 2, 5, 8, 12, 40], labels=["0-2", "3-5", "6-8", "9-12", "13-40"])
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for a_, col, t in zip(ax, ["pband", "aband"], ["asking price band ($)", "car age band (years)"]):
    g = E.groupby(col, observed=True)[["in_q", "in_c"]].mean() * 100; x = np.arange(len(g)); a_.bar(x - .2, g.in_q, .4, label="quantile models"); a_.bar(x + .2, g.in_c, .4, label="split-conformal"); a_.axhline(90, c="k", ls="--"); a_.set_xticks(x); a_.set_xticklabels([f"{int(i.left):,}-{int(i.right):,}" if hasattr(i, "left") else str(i) for i in g.index], rotation=25, ha="right", fontsize=8); a_.set_xlabel(t); a_.set_ylabel("% of listings inside the 90% range"); a_.set_ylim(0, 118); a_.legend(frameon=False, ncol=2, loc="upper center")
gp = E.groupby("pband", observed=True)[["in_q", "in_c"]].mean() * 100
rep.fig(fig, "coverage_by_price_and_age", f"Coverage of the 90% range changes with the price band: quantile models run from {gp.in_q.min():.0f}% to {gp.in_q.max():.0f}% and conformal from {gp.in_c.min():.0f}% to {gp.in_c.max():.0f}%. The conformal range uses one width for everyone.", "8. Price ranges and their coverage")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].scatter(E.pred_price, 100 * E.wq, s=3, alpha=.25, label="quantile models"); ax[0].scatter(E.pred_price, 100 * E.wc, s=3, alpha=.25, label="split-conformal"); ax[0].set_xscale("log"); ax[0].set_ylim(0, 100 * np.quantile(np.r_[E.wq, E.wc], .995)); ax[0].set_xlabel("predicted price ($); axis cuts off the top 0.5% of widths"); ax[0].set_ylabel("range width, % of price guess"); ax[0].legend(frameon=False, markerscale=4)
smp = E.sample(min(120, len(E)), random_state=1).sort_values("pred_price"); lo_s, hi_s = np.exp(lo90[E.index.get_indexer(smp.index)]), np.exp(hi90[E.index.get_indexer(smp.index)])
xx = np.arange(len(smp)); ax[1].fill_between(xx, lo_s, hi_s, alpha=.25, color="#4c78a8", label="90% quantile range"); ax[1].plot(xx, smp.pred_price, c="#4c78a8", lw=1); ax[1].scatter(xx, smp.price, c=np.where(smp.in_q, "#54a24b", "#c0504d"), s=14, zorder=3); ax[1].set_yscale("log"); ax[1].set_xlabel("120 random exam listings, cheapest guess to dearest"); ax[1].set_ylabel("price ($)")
rep.fig(fig, "interval_width_and_examples", f"The median 90% quantile range spans {100*E.wq.median():.0f}% of the price guess (conformal: {100*E.wc.median():.0f}%). In the right panel {100*smp.in_q.mean():.0f}% of the 120 sampled asks (green) fall inside the band and the rest (red) fall outside.", "8. Price ranges and their coverage")
verdict("The 90% quantile range covers between 85% and 95% of exam listings.", .85 <= cov_q[.9] <= .95, f"It covers {100*cov_q[.9]:.1f}%. The conformal range covers {100*cov_c[4]:.1f}%.")

# %% [markdown]
# ## 5. Where the model is weaker: brand, age, price and listing quality
# Typical miss (the middle of the percent errors) and bias (the middle of the signed miss) for each group with at least 30 exam listings (5 in the quick test).

# %%
MIN = 5 if SMOKE else 30
def by(col, order=None, top=None):
    g = E.groupby(col, observed=True).agg(n=("ape", "size"), miss=("ape", "median"), bias=("signed", "median")); g = g[g.n >= MIN]
    if top: g = g.sort_values("n", ascending=False).head(top)
    return g.loc[[o for o in order if o in g.index]] if order is not None else g.sort_values("miss")
def two(g, name, section, xlabel, horizontal=True):
    fig, ax = plt.subplots(1, 2, figsize=(13, max(3.6, .3 * len(g)))); lab = [str(i) for i in g.index]
    ax[0].barh(lab, 100 * g.miss, color="#4c78a8"); ax[0].set_xlabel("typical miss (%)"); ax[1].barh(lab, 100 * g.bias, color=["#c0504d" if v > 0 else "#54a24b" for v in g.bias]); ax[1].axvline(0, c="k", lw=1); ax[1].set_xlabel("median signed miss (%), positive = model above the ask")
    for a_ in ax: a_.invert_yaxis(); a_.set_ylabel(xlabel)
    return fig
gb = by("manufacturer", top=14)
rep.fig(two(gb, "brand", "", "brand"), "error_by_brand", f"Among the {len(gb)} biggest brands the typical miss runs from {100*gb.miss.min():.1f}% ('{gb.miss.idxmin()}') to {100*gb.miss.max():.1f}% ('{gb.miss.idxmax()}'). Bias runs from {100*gb.bias.min():+.1f}% to {100*gb.bias.max():+.1f}%.", "7. Where the model is weaker")
ga = by("aband", order=list(E.aband.cat.categories)); ga.index = [f"{int(i.left)+1}-{int(i.right)} yrs" for i in ga.index]
rep.fig(two(ga, "age", "", "age band"), "error_by_age_band", f"The typical miss is {100*ga.miss.iloc[0]:.1f}% for the youngest band and {100*ga.miss.iloc[-1]:.1f}% for the oldest. The hardest band is '{ga.miss.idxmax()}' at {100*ga.miss.max():.1f}%.", "7. Where the model is weaker")
gp2 = by("pband", order=list(E.pband.cat.categories)); gp2.index = [f"${int(i.left):,}-{int(i.right):,}" for i in gp2.index]
rep.fig(two(gp2, "price", "", "asking price band"), "error_by_price_band", f"Typical miss by price band runs from {100*gp2.miss.min():.1f}% to {100*gp2.miss.max():.1f}%. In '{gp2.index[0]}' the bias is {100*gp2.bias.iloc[0]:+.0f}% and in '{gp2.index[-1]}' {100*gp2.bias.iloc[-1]:+.0f}%.", "7. Where the model is weaker")
E["miss_fields"] = pd.cut(E.n_missing, [-1, 1, 3, 5, 20], labels=["0-1 blank", "2-3 blank", "4-5 blank", "6+ blank"])
gm_ = by("miss_fields", order=["0-1 blank", "2-3 blank", "4-5 blank", "6+ blank"])
rep.fig(two(gm_, "missing", "", "optional fields left blank"), "error_by_completeness", f"Listings with {gm_.index[0]} have a typical miss of {100*gm_.miss.iloc[0]:.1f}% and with {gm_.index[-1]} {100*gm_.miss.iloc[-1]:.1f}%. " + ("Sparse listings are harder." if gm_.miss.iloc[-1] > gm_.miss.iloc[0] + .01 else "Listings with many blanks are about as easy as complete ones."), "7. Where the model is weaker")

# %% [markdown]
# ## 6. Maps: where do listings look cheap or dear, and where is the model weaker?
# One dot per state, placed at the median location of its exam listings. Colour shows the median signed miss (positive = the model guesses above the ask, so the state's listings look cheap for what they are). Size is the number of exam listings.

# %%
gs_ = E.groupby("state").agg(n=("ape", "size"), miss=("ape", "median"), bias=("signed", "median"), lat=("lat", "median"), lon=("long", "median")).dropna(); gs_ = gs_[gs_.n >= MIN]; gs_ = gs_.drop(index=[k for k in ("ak", "hi") if k in gs_.index])  # cleaning blanks their pins (outside the lower 48), so the few left sit in the wrong place
for col, t, cm_, name, cap in (("bias", "median signed miss (%)", "RdBu_r", "map_state_bias", f"States run from {100*gs_.bias.min():+.1f}% ('{gs_.bias.idxmin()}') to {100*gs_.bias.max():+.1f}% ('{gs_.bias.idxmax()}') in median signed miss. Red states list cheaper than the model expects, blue states dearer. Alaska and Hawaii are left off because cleaning blanks their map pins."),
                              ("miss", "typical miss (%)", "viridis", "map_state_miss", f"The typical miss by state runs from {100*gs_.miss.min():.1f}% ('{gs_.miss.idxmin()}') to {100*gs_.miss.max():.1f}% ('{gs_.miss.idxmax()}'). Small states have few exam listings, so their dots are noisier. Alaska and Hawaii are left off because cleaning blanks their map pins.")):
    fig, ax = plt.subplots(figsize=(11, 6)); v = 100 * gs_[col]; lim = np.abs(v).max() if col == "bias" else None
    sc_ = ax.scatter(gs_.lon, gs_.lat, s=40 + 700 * gs_.n / gs_.n.max(), c=v, cmap=cm_, vmin=-lim if lim else None, vmax=lim, edgecolor="k", lw=.5); plt.colorbar(sc_, label=t); [ax.annotate(s, (r.lon, r.lat), ha="center", va="center", fontsize=7) for s, r in gs_.iterrows()]
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.grid(False)
    rep.fig(fig, name, cap, "9. Maps and regions")
rep.fig(two(gs_.sort_values("bias").tail(15), "state", "", "state"), "error_by_state_bars", f"Among states with enough listings, the typical miss ranges from {100*gs_.miss.min():.1f}% to {100*gs_.miss.max():.1f}%. The bars show the 15 states with the most positive bias, for a closer read than the map.", "9. Maps and regions")

# %% [markdown]
# ## 7. Over- and under-priced regions: signal or luck?
# **Question:** do some regions ask less than the model expects for the same kind of car? **Check against luck:** if region meant nothing, shuffling the regions among the listings would produce just as much spread between region averages. I shuffle 500 times (50 in the quick test) and see where the real spread falls.

# %%
rg = E.groupby("region").res.agg(["mean", "std", "size"]); rg = rg[rg["size"] >= (5 if SMOKE else 25)]; rg["se"] = rg["std"] / np.sqrt(rg["size"]); rg["pct"] = 100 * (np.exp(rg["mean"]) - 1)
pick = pd.concat([rg.sort_values("mean").head(10), rg.sort_values("mean").tail(10)]).drop_duplicates()
fig, ax = plt.subplots(figsize=(9, max(4, .3 * len(pick)))); ax.barh(pick.index, 100 * (np.exp(pick["mean"]) - 1), xerr=100 * 1.96 * pick.se, color=["#c0504d" if v < 0 else "#4c78a8" for v in pick["mean"]], capsize=2); ax.axvline(0, c="k", lw=1); ax.invert_yaxis(); ax.set_xlabel("typical gap between the ask and the model guess (%), whiskers = 95% range")
rep.fig(fig, "region_over_under", f"Across {len(rg)} regions with enough listings, average asks run from {rg.pct.min():+.1f}% ('{rg.pct.idxmin()}') to {rg.pct.max():+.1f}% ('{rg.pct.idxmax()}') of the model guess. Negative = asking below what the model expects. {int(((rg['mean'] - 1.96*rg.se > 0) | (rg['mean'] + 1.96*rg.se < 0)).sum())} regions have a 95% range that excludes zero.", "9. Maps and regions")
Rr = E[E.region.isin(rg.index)]; obs = Rr.groupby("region").res.mean().std(); rr = np.random.default_rng(1); null = []
for _ in range(50 if SMOKE else 500): null.append(pd.Series(rr.permutation(Rr.res.values), index=Rr.region.values).groupby(level=0).mean().std())
pval = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.hist(null, bins=30, color="#9aa", label="shuffled regions"); ax.axvline(obs, c="#c0504d", lw=2, label="real regions"); ax.set_xlabel("spread (std) between region averages of the gap"); ax.legend(frameon=False)
rep.fig(fig, "region_spread_vs_luck", f"The real spread between region averages is {obs:.3f} and shuffled regions give {np.mean(null):.3f} on average (largest {np.max(null):.3f}). The share of shuffles at least as large as the real one is {pval:.3f}, so " + ("regions differ by more than luck." if pval < .05 else "the region spread is within what luck produces."), "9. Maps and regions")
rep.result("region spread p-value (shuffle test)", round(float(pval), 4))

# %% [markdown]
# ## 8. The worst misses
# **Why:** averages hide the odd cases. I read the biggest misses and ask what they have in common.

# %%
E["abs_log"] = np.abs(E.res); worst = E.nlargest(12, "abs_log")[["region", "year", "manufacturer", "model", "odometer", "price", "pred_price", "title_status", "condition"]].assign(pred_price=lambda d: d.pred_price.round(0)); worst
# %%
top1 = E[E.abs_log >= E.abs_log.quantile(.99)]; cheap_share = (top1.price < 2000).mean(); base_cheap = (E.price < 2000).mean()
big = (E.ape > .5).groupby(E.pband, observed=True).mean() * 100; bl_ = f"${int(big.idxmax().left):,}-{int(big.idxmax().right):,}"
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); ax[0].bar([f"${int(i.left):,}-{int(i.right):,}" for i in big.index], big.values, color="#c0504d"); ax[0].set_ylabel("% of listings missed by more than 50%"); plt.setp(ax[0].get_xticklabels(), rotation=25, ha="right", fontsize=8)
ax[1].scatter(E.pred_price, E.price, s=3, alpha=.25); mx = max(E.price.max(), E.pred_price.max()); ax[1].plot([500, mx], [500, mx], c="#c0504d"); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("model guess ($)"); ax[1].set_ylabel("asking price ($)")
verdict("The worst 1% of misses are mostly very cheap asks (under $2,000) where the seller likely typed a fee or down payment.", cheap_share > 2 * base_cheap, f"{100*cheap_share:.0f}% of the worst 1% are under $2,000 against {100*base_cheap:.0f}% of all exam listings.")
rep.fig(fig, "worst_misses", f"{100*(E.ape > .5).mean():.1f}% of exam listings are missed by more than 50% and the share is highest in the '{bl_}' band ({big.max():.1f}%). Points far below the red line are asks far under the guess. The worst 1% are {'dominated by' if cheap_share > 2 * base_cheap else 'not dominated by'} asks under $2,000.", "10. Mistakes")

# %% [markdown]
# ## 9. What does the model rely on? Two methods
# **Why two:** each method can mislead alone. Permutation importance asks "what breaks if I scramble this column". SHAP asks "what did this column add to each prediction". If they rank columns the same way, I trust the ranking more.

# %%
ixp = np.random.default_rng(2).permutation(len(Xe))[:N["perm"]]
with stage("permutation importance", 900): pi = permutation_importance(model, Xe.iloc[ixp], ye.iloc[ixp], scoring="neg_mean_absolute_error", n_repeats=3, random_state=0, n_jobs=1)
pim = pd.Series(pi.importances_mean, index=Xe.columns).sort_values(); pis = pd.Series(pi.importances_std, index=Xe.columns).reindex(pim.index)
fig, ax = plt.subplots(figsize=(8, 7)); ax.barh(pim.index, pim.values, xerr=pis.values, color="#4c78a8", capsize=2); ax.set_xlabel("increase in average log-price error when the column is shuffled")
rep.fig(fig, "permutation_importance", f"Shuffling '{pim.index[-1]}' hurts most (+{pim.iloc[-1]:.3f} in log error), then '{pim.index[-2]}' (+{pim.iloc[-2]:.3f}) and '{pim.index[-3]}' (+{pim.iloc[-3]:.3f}). {int((pim < pis).sum())} columns have an effect smaller than their own spread.", "11. What the model relies on")

# %%
pre, est = model[0], model[-1]; names = list(pre.get_feature_names_out()); ixs_ = np.random.default_rng(3).permutation(len(Xe))[:N["shap"]]
Zs = pre.transform(Xe.iloc[ixs_]); Zbg = pre.transform(Xd.sample(30, random_state=0))
with stage("shap", 900):
    ex_ = shap.Explainer(est.predict, Zbg, algorithm="permutation", seed=0); sv = ex_(Zs, max_evals=2 * len(names) + 1)
msh = pd.Series(np.abs(sv.values).mean(0), index=names).sort_values()
plt.figure(figsize=(8, 7)); shap.summary_plot(sv.values, Zs, feature_names=names, show=False, max_display=15); fig = plt.gcf()
rep.fig(fig, "shap_summary", f"Each dot is one exam listing. The top columns by average push are '{msh.index[-1]}' ({msh.iloc[-1]:.3f} log points), '{msh.index[-2]}' ({msh.iloc[-2]:.3f}) and '{msh.index[-3]}' ({msh.iloc[-3]:.3f}). Colour shows the column's value (red = high); category columns are coded as numbers, so colour on those is not meaningful.", "11. What the model relies on")
fig, ax = plt.subplots(figsize=(8, 7)); ax.barh(msh.index, msh.values, color="#f58518"); ax.set_xlabel("average absolute SHAP value (log-price points)")
rep.fig(fig, "shap_bar", f"The top 3 columns carry {100*msh.tail(3).sum()/msh.sum():.0f}% of all average push; the bottom 5 carry {100*msh.head(5).sum()/msh.sum():.1f}%.", "11. What the model relies on")
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); ia, io = names.index("age"), names.index("odometer")
ax[0].scatter(Zs[:, ia], sv.values[:, ia], s=4, alpha=.4); ax[0].set_xlabel("car age (years)"); ax[0].set_ylabel("SHAP value for age (log-price points)")
ax[1].scatter(Zs[:, io], sv.values[:, io], s=4, alpha=.4, color="#f58518"); ax[1].set_xlabel("odometer (miles)"); ax[1].set_ylabel("SHAP value for odometer")
a0 = pd.Series(sv.values[:, ia]).groupby(pd.Series(Zs[:, ia]).round()).mean()
rep.fig(fig, "shap_dependence_age_odometer", f"Age pushes the guess by {a0.iloc[0]:+.2f} log points at the youngest age and {a0.iloc[-1]:+.2f} at {a0.index[-1]:.0f} years, an average gap of {100*(1-np.exp(a0.iloc[-1]-a0.iloc[0])):.0f}% of price. The vertical spread at one age is other columns acting together.", "11. What the model relies on")
common = pim.index.intersection(msh.index); rho = spearmanr(pim.reindex(common), msh.reindex(common)).statistic
fig, ax = plt.subplots(figsize=(6, 5.5)); ax.scatter(pim.reindex(common), msh.reindex(common), s=40); [ax.annotate(c, (pim[c], msh[c]), fontsize=7, xytext=(3, 3), textcoords="offset points") for c in common]; ax.set_xlabel("permutation importance"); ax.set_ylabel("average |SHAP|")
rep.fig(fig, "importance_agreement", f"The two methods rank the {len(common)} columns with a rank correlation of {rho:.2f}. The top column is '{pim.index[-1]}' by permutation and '{msh.index[-1]}' by SHAP.", "11. What the model relies on")
rep.result("importance agreement (rank correlation permutation vs SHAP)", round(float(rho), 3)); rep.result("top column by permutation importance", pim.index[-1]); rep.result("top column by SHAP", msh.index[-1])

# %% [markdown]
# ## 10. Partial dependence: the model's own depreciation curve
# **Why:** back in notebook 02 I measured depreciation straight from the data. If the model learned the same thing, its partial dependence on age should fall at a similar rate. If the two disagree, something else (brand mix, mileage) is mixed into one of them.

# %%
Xp = Xe.sample(min(400, len(Xe)), random_state=4)
def pdp(col, grid):
    out = []
    for g in grid: out.append(model.predict(Xp.assign(**{col: g})))
    return np.array(out).T                       # rows = listings, columns = grid points (ICE)
ga_ = np.arange(0, 21); ice_a = pdp("age", ga_); go_ = np.linspace(1000, Xe.odometer.quantile(.98), 25); ice_o = pdp("odometer", go_)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for r in ice_a[:60]: ax[0].plot(ga_, np.exp(r), c="gray", alpha=.15, lw=.8)
ax[0].plot(ga_, np.exp(ice_a.mean(0)), c="#c0504d", lw=3); ax[0].set_yscale("log"); ax[0].set_xlabel("car age (years)"); ax[0].set_ylabel("model price ($, log scale)")
for r in ice_o[:60]: ax[1].plot(go_ / 1000, np.exp(r), c="gray", alpha=.15, lw=.8)
ax[1].plot(go_ / 1000, np.exp(ice_o.mean(0)), c="#c0504d", lw=3); ax[1].set_yscale("log"); ax[1].set_xlabel("odometer (thousand miles)")
rep.fig(fig, "partial_dependence_age_odometer", f"Averaged over 400 exam listings, the model's price falls from {usd(np.exp(ice_a.mean(0))[0])} at age 0 to {usd(np.exp(ice_a.mean(0))[10])} at age 10, and from {usd(np.exp(ice_o.mean(0))[0])} at 0 miles to {usd(np.exp(ice_o.mean(0))[-1])} at {go_[-1]/1000:.0f}k miles. Grey lines are single listings. " + ("They run roughly parallel, so the loss is close to the same percent for every car." if np.std(ice_a[:, 10] - ice_a[:, 0]) < .2 else "They fan out, so the loss differs from car to car."), "12. The model's depreciation curve")
a1 = np.arange(1, 16); sl = np.polyfit(a1, ice_a.mean(0)[a1], 1)[0]; model_loss = 1 - np.exp(sl); raw_loss = cfg["yearly value loss (%, steady-percent fit, ages 1-15)"] / 100
dm = dev.assign(age=(POST_YEAR - dev.year).clip(lower=0)).groupby("age").price.median()
fig, ax = plt.subplots(figsize=(8, 4.5)); ax.plot(ga_, np.exp(ice_a.mean(0)), c="#c0504d", lw=2.5, label=f"model (partial dependence): {100*model_loss:.1f}% a year"); a2 = dm.index[dm.index <= 20]; ax.plot(a2, dm.loc[a2], "o", c="#4c78a8", label=f"raw median of dev listings: {100*raw_loss:.1f}% a year (fit)"); ax.set_yscale("log"); ax.set_xlabel("car age (years)"); ax.set_ylabel("price ($, log scale)"); ax.legend(frameon=False)
rep.fig(fig, "model_vs_raw_depreciation", f"The model's own curve loses {100*model_loss:.1f}% a year (ages 1 to 15) against {100*raw_loss:.1f}% for the raw medians in notebook 02. " + ("They agree within 3 points." if abs(model_loss - raw_loss) < .03 else "They differ by more than 3 points; a likely reason is that raw medians mix brand and mileage into age while the model holds those fixed."), "12. The model's depreciation curve")
rep.result("depreciation per year, model partial dependence (%)", round(100 * float(model_loss), 2))

# %% [markdown]
# ## What this means, and what to be careful about
# See `README.md` for the result table and the limits. In short: asking prices are claims that never became sales. Ranges need their coverage checked by group. Region gaps describe listings and prove nothing about bargains.

# %%
print("figures:", rep.count())
