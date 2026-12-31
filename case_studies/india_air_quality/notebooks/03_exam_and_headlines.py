# %% [markdown]
# # India air quality, part 3: the sealed exam, then the two headlines with their uncertainty
#
# Everything about the fill model was fixed in part 2 (see `reports/finalists.json`). Now 2020 is opened once: readings from 2020 are hidden in real-length blocks and rebuilt by a model that learned only from 2015 to 2019. Then the model fills the real holes and I redo the ranking and the lockdown comparison, carrying the fill error along.
#
# Parts 0 and 1 did describe the raw 2020 readings. No model setting came from them.
#
# **Words used here**
# * **Bootstrap**: redraw whole stations many times and recompute the score, to see how much it depends on which stations are in the test.
# * **80% range**: a low and a high value that should hold the truth 8 times in 10. **Coverage** is how often it really does.
# * **Conformal widening**: stretch the range by however much it fell short on an earlier year.
# * **Permutation importance**: shuffle one clue and see how much worse the model gets. **Partial dependence**: change one clue for every row and watch the average answer.
#
# **Guess H8:** on the exam the 80% range holds between 75% and 85% of hidden readings.
# **Guess H9:** the exam miss is at most 1.15 times the 2019 miss.
# %%
import sys, pathlib, json, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from aq import *

rep = Report(ROOT)
st, sd, cd = load()
w, alive, city = wide(sd)


def new(wd=8, h=4.2, r=1, c=1, **kw):
    return plt.subplots(r, c, figsize=(wd, h), layout="constrained", **kw)


def barh(ax, s, label="", color="C0"):
    ax.barh([str(i) for i in s.index], s.values, color=color)
    ax.invert_yaxis()
    ax.set_xlabel(label)


final = json.loads((REPORTS / "finalists.json").read_text())
KW = dict(max_leaf_nodes=final["max_leaf_nodes"], learning_rate=final["learning_rate"])


def base_of(X):
    return rule_predictions(X)["city average plus station habit"].to_numpy()


def train(end, **kw):
    end = pd.Timestamp(end)
    lengths = gap_table(w.loc[:end], alive.loc[:end]).length.to_numpy()
    X, m = training_rows(w, alive, city, lengths, w.index[0], end)
    return fit_hgb(X[FEATURES], m.y - base_of(X), **{**KW, **kw}), X, m, lengths


def hidden_test(lo, hi, lengths, seed, clim_until):
    last = pd.Timestamp(hi)
    hide = make_mask(w.loc[:last], lengths, pd.Timestamp(lo), last, frac=0.2, seed=seed)
    return features(w.loc[:last], alive.loc[:last], city, hide, clim_until=pd.Timestamp(clim_until))


model, Xtr, mtr, lengths = train("2019-12-31")
X, meta = hidden_test("2020-01-01", "2020-07-01", lengths, seed=99, clim_until="2020-01-01")
pred = model.predict(X[FEATURES]) + base_of(X)
P = {**{k: np.asarray(v) for k, v in rule_predictions(X).items()}, "model": pred}
err = {k: np.abs(np.expm1(meta.y) - np.expm1(v)).to_numpy() for k, v in P.items()}
len(meta), meta.StationId.nunique()

# %% [markdown]
# ## 1. The exam score

# %%
S = "6. Sealed exam"
E = pd.Series({k: v.mean() for k, v in err.items()}).sort_values()
ci = {k: boot_ci(v, meta.StationId) for k, v in err.items()}
fig, ax = new(8, 3.8)
ax.barh(E.index, E.values, xerr=[[E[k] - ci[k][0] for k in E.index], [ci[k][1] - E[k] for k in E.index]], capsize=3); ax.invert_yaxis(); ax.set_xlabel("average miss on hidden 2020 readings (ug/m3), 95% range over stations")
br = final["best_rule"]
rep.fig(fig, "exam_scores", f"On {len(meta):,} hidden 2020 readings the model misses by {E['model']:.1f} ug/m3 (range {ci['model'][0]:.1f} to {ci['model'][1]:.1f}) and the best rule from development by {E[br]:.1f} (range {ci[br][0]:.1f} to {ci[br][1]:.1f}).", S)
rep.result("EXAM rows", int(len(meta)))
rep.result("EXAM model MAE", float(E["model"])); rep.result("EXAM model MAE low", ci["model"][0]); rep.result("EXAM model MAE high", ci["model"][1])
rep.result("EXAM best rule MAE", float(E[br]))

# %%
d = err[br] - err["model"]
lo_, hi_ = boot_ci(d, meta.StationId)
rng = np.random.default_rng(0)
g = pd.DataFrame({"d": d, "s": meta.StationId}).groupby("s").d.agg(["sum", "count"]).to_numpy()
pick = rng.integers(0, len(g), (2000, len(g))); bs = g[pick, 0].sum(1) / g[pick, 1].sum(1)
fig, ax = new(8, 3.2)
ax.hist(bs, bins=50); ax.axvline(0, color="k"); ax.set_xlabel("best rule miss minus model miss (ug/m3)")
rep.fig(fig, "exam_gain_bootstrap", f"The model is ahead of the rule by {d.mean():+.2f} ug/m3 (95% range {lo_:+.2f} to {hi_:+.2f}), so the gain is {'clear of zero' if lo_ > 0 else 'within noise'}.", S)
rep.result("EXAM gain over best rule", float(d.mean())); rep.result("EXAM gain low", lo_); rep.result("EXAM gain high", hi_)

# %%
val = rep.res["validation model MAE"]
m19, X19, meta19tr, l18 = train("2018-12-31")
Xv, mv = hidden_test("2019-01-01", "2019-12-31", l18, seed=7, clim_until="2019-01-01")
pv = m19.predict(Xv[FEATURES]) + base_of(Xv)
v19 = mae(mv.y, pv)
ratio_mae = E["model"] / v19
rel = {"2019 (practice)": 100 * v19 / np.expm1(mv.y).mean(), "2020 (exam)": 100 * E["model"] / np.expm1(meta.y).mean()}
fig, ax = new(9, 3.4, 1, 2)
ax[0].bar(["2019 (practice)", "2020 (exam)"], [v19, E["model"]]); ax[0].set_ylabel("average miss (ug/m3)")
ax[1].bar(list(rel), list(rel.values())); ax[1].set_ylabel("miss as % of the average level")
rep.fig(fig, "exam_vs_practice", f"The exam miss is {ratio_mae:.2f} times the 2019 miss in ug/m3, while as a share of the average level it goes from {rel['2019 (practice)']:.0f}% to {rel['2020 (exam)']:.0f}%. Cleaner 2020 air makes the raw number smaller.", S)
ratio_rel = rel["2020 (exam)"] / rel["2019 (practice)"]
rep.result("H9 exam over practice", float(ratio_mae)); rep.result("H9 exam over practice, share of level", float(ratio_rel))
rep.result("H9 verdict", "held" if max(ratio_mae, ratio_rel) <= 1.15 else ("split: held in ug/m3, failed as a share of the level" if ratio_mae <= 1.15 else "failed"))

# %% [markdown]
# ## 2. Honest ranges around a filled value

# %%
S = "7. Ranges and calibration"
ql, qh = [fit_hgb(X19[FEATURES], meta19tr.y - base_of(X19), loss="quantile", quantile=q, **KW) for q in (0.1, 0.9)]
lo_v, hi_v = ql.predict(Xv[FEATURES]) + base_of(Xv), qh.predict(Xv[FEATURES]) + base_of(Xv)
widen = float(np.quantile(np.maximum(lo_v - mv.y, mv.y - hi_v), 0.8))
Ql, Qh = [fit_hgb(Xtr[FEATURES], mtr.y - base_of(Xtr), loss="quantile", quantile=q, **KW) for q in (0.1, 0.9)]
lo_e, hi_e = Ql.predict(X[FEATURES]) + base_of(X), Qh.predict(X[FEATURES]) + base_of(X)
cov_raw = float(((meta.y >= lo_e) & (meta.y <= hi_e)).mean())
lo_c, hi_c = lo_e - widen, hi_e + widen
inside = ((meta.y >= lo_c) & (meta.y <= hi_c)).to_numpy()
fig, ax = new(7, 3.4)
ax.bar(["as trained", "after widening on 2019"], [100 * cov_raw, 100 * inside.mean()]); ax.axhline(80, color="k", ls="--"); ax.set_ylabel("hidden readings inside the 80% range (%)")
rep.fig(fig, "coverage", f"The range as trained holds {cov_raw:.0%} of hidden 2020 readings and {inside.mean():.0%} after widening, against a target of 80%.", S)
rep.result("H8 exam coverage (%)", float(100 * inside.mean())); rep.result("H8 verdict", "held" if 0.75 <= inside.mean() <= 0.85 else "failed")

# %%
bins, labs = [0, 1, 3, 7, 14, 30, 10**5], ["1", "2-3", "4-7", "8-14", "15-30", "31+"]
gl = pd.cut(meta.gap, bins, labels=labs)
wdt = pd.Series(np.expm1(hi_c) - np.expm1(lo_c)).groupby(gl, observed=False).median()
cv = pd.Series(inside).groupby(gl, observed=False).mean() * 100
fig, ax = new(10, 3.4, 1, 2)
ax[0].bar(labs, wdt.to_numpy()); ax[0].set_ylabel("median width of range (ug/m3)"); ax[0].set_xlabel("block length (days)")
ax[1].plot(labs, cv.to_numpy(), marker="o"); ax[1].axhline(80, color="k", ls="--"); ax[1].set_ylabel("coverage (%)"); ax[1].set_xlabel("block length (days)")
rep.fig(fig, "range_by_gap", f"Range width goes from {wdt.iloc[0]:.0f} ug/m3 for 1-day holes to {wdt.iloc[-1]:.0f} for month-plus ones, with coverage between {cv.min():.0f}% and {cv.max():.0f}%.", S)

# %%
q = pd.qcut(pred, 10, labels=False)
cal = pd.DataFrame({"filled": np.expm1(pred), "true": np.expm1(meta.y), "q": q}).groupby("q").median()
fig, ax = new(5.5, 4.5)
ax.plot(cal.filled, cal.true, marker="o"); m_ = cal.max().max(); ax.plot([0, m_], [0, m_], "k--", lw=.8); ax.set_xlabel("median filled value in tenth"); ax.set_ylabel("median hidden value")
bias = float(np.median(np.expm1(pred) - np.expm1(meta.y)))
rep.fig(fig, "calibration_deciles", f"Across tenths of the filled value the true median stays within {np.max(np.abs(cal.filled - cal['true'])):.1f} ug/m3 of the filled one; the overall median bias is {bias:+.1f}.", S)

# %%
resid = meta.y - pred
fig, ax = new(8, 3.4)
ax.hist(resid, bins=80); ax.set_xlabel("true minus filled, log scale")
rep.fig(fig, "residuals", f"Half of hidden readings are within {100*(np.exp(np.median(np.abs(resid)))-1):.0f}% of the filled value and 1 in 10 is off by more than {100*(np.exp(np.quantile(np.abs(resid), .9))-1):.0f}%.", S)

# %% [markdown]
# ## 3. Where does it fail?

# %%
S = "8. Where the fill fails"
tab = meta.assign(err=err["model"], rule=err[br], month=pd.Categorical(meta.Date.dt.strftime("%b"), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul"], ordered=True), level=pd.cut(np.expm1(meta.y), [0, 30, 60, 90, 120, 250, 2000], labels=["0-30", "30-60", "60-90", "90-120", "120-250", "250+"]),
                  period=np.where(meta.Date >= LOCK, "lockdown months", "pre-lockdown weeks"), neigh=np.where(X.n_city > 0, "neighbour reporting", "no neighbour"), gapl=gl)
for key, name, lab, kind in [("City", "exam_by_city", "city", "h"), ("month", "exam_by_month", "month", "v"), ("gapl", "exam_by_gap", "block length (days)", "v"), ("level", "exam_by_level", "true PM2.5 band", "v"), ("period", "exam_by_period", "period", "v"), ("neigh", "exam_by_neighbour", "other station in the city today", "v")]:
    g = tab.groupby(key, observed=True)[["err", "rule"]].mean().rename(columns={"err": "model", "rule": "best rule"})
    if kind == "h":
        g = g.sort_values("model")
        fig, ax = new(8, 7); g.plot.barh(ax=ax); ax.set_xlabel("average miss (ug/m3)"); ax.set_ylabel("")
    else:
        fig, ax = new(8, 3.4); g.plot.bar(ax=ax, rot=0); ax.set_ylabel("average miss (ug/m3)"); ax.set_xlabel(lab)
    rep.fig(fig, name, f"By {lab.split(' (')[0]}, the model misses least at {g.model.idxmin()} ({g.model.min():.1f}) and most at {g.model.idxmax()} ({g.model.max():.1f} ug/m3); it beats the rule in {(g.model < g['best rule']).sum()} of {len(g)} groups.", S)

# %%
lvl = tab.assign(signed=np.expm1(pred) - np.expm1(meta.y)).groupby("level", observed=True).signed.mean()
fig, ax = new(8, 3.2)
ax.bar(lvl.index.astype(str), lvl.values); ax.axhline(0, color="k", lw=.8); ax.set_ylabel("filled minus true (ug/m3)"); ax.set_xlabel("true PM2.5 band")
rep.fig(fig, "bias_by_level", f"Clean days are filled {lvl.iloc[0]:+.1f} ug/m3 off and the dirtiest band {lvl.iloc[-1]:+.0f}: filled values flatten the peaks.", S)

# %% [markdown]
# ## 4. What the model leans on (two ways)

# %%
S = "9. Interpretation"
rng = np.random.default_rng(1)
imp = {}
for f_ in FEATURES:
    vals = []
    for _ in range(3):
        Z = X.copy(); Z[f_] = rng.permutation(Z[f_].to_numpy())
        vals.append(mae(meta.y, model.predict(Z[FEATURES]) + base_of(X)))
    imp[f_] = np.mean(vals) - E["model"]
imp = pd.Series(imp).sort_values(ascending=False)
fig, ax = new(8, 4.6)
barh(ax, imp, "extra miss when shuffled (ug/m3)")
rep.fig(fig, "permutation_importance", f"Shuffling '{imp.index[0]}' raises the miss most ({imp.iloc[0]:+.2f}), then '{imp.index[1]}' ({imp.iloc[1]:+.2f}). This measures the correction only; the city-plus-habit starting value is held fixed.", S)

# %%
sample = X.sample(min(2000, len(X)), random_state=0)
for f_ in imp.index[:3]:
    grid = np.nanquantile(sample[f_], np.linspace(.03, .97, 15))
    pdv = []
    for v in grid:
        Z = sample.copy(); Z[f_] = v
        pdv.append(model.predict(Z[FEATURES]).mean())
    pct = 100 * (np.exp(np.array(pdv)) - 1)
    fig, ax = new(7, 3.2)
    ax.plot(grid, pct, marker="o"); ax.set_xlabel(f_); ax.set_ylabel("average correction (%)")
    rep.fig(fig, f"partial_dependence_{f_}", f"Moving '{f_}' from {grid[0]:.2f} to {grid[-1]:.2f} moves the average correction from {pct[0]:+.1f}% to {pct[-1]:+.1f}%.", S)

# %% [markdown]
# ## 5. Headline one, with the holes filled
# Every real hole (inside a station's lifetime) is filled. Then I redraw the filled values 300 times using real past misses, one shared miss per gap, so a long outage is wrong all together and errors do not cancel out.

# %%
S = "10. Ranking with uncertainty"
XF, mf = features(w, alive, city, None, clim_until=EXAM_START)
fill_log = model.predict(XF[FEATURES]) + base_of(XF)
filled = w.copy()
arr = filled.to_numpy(copy=True)
arr[mf.r, mf.c] = np.expm1(fill_log)
filled = pd.DataFrame(arr, index=w.index, columns=w.columns)

T = city_rules(w, alive, city, cd, filled=filled)
fig, ax = new(8, 6.5)
cmpv = T[["all station-days", "holes filled by model"]].dropna().sort_values("all station-days", ascending=False)
cmpv.plot.barh(ax=ax); ax.invert_yaxis(); ax.set_xlabel("2019 PM2.5 (ug/m3)"); ax.set_ylabel("")
delta = cmpv.iloc[:, 1] - cmpv.iloc[:, 0]
rk = int((cmpv.iloc[:, 0].rank() != cmpv.iloc[:, 1].rank()).sum())
rep.fig(fig, "filled_vs_observed_2019", f"Filling the 2019 holes moves a city by at most {delta.abs().max():.1f} ug/m3 ({delta.abs().idxmax()}) and changes the rank of {rk} of {len(cmpv)} cities.", S)
rep.result("cities ranked 2019", int(len(cmpv))); rep.result("largest shift from filling (ug/m3)", float(delta.abs().max()))

# %%
rmeta = mv.assign(res=mv.y - pv, nb=(Xv.n_city > 0).to_numpy(), gl=pd.cut(mv.gap, [0, 3, 14, 10**5], labels=False))
bank = {k: g.res.to_numpy() for k, g in rmeta.groupby(["nb", "gl"])}
hole = np.zeros(w.shape, bool); hole[mf.r, mf.c] = True
yi = np.flatnonzero(w.index.year == 2019)
cells = []
for j in range(w.shape[1]):
    for a_, n_ in zip(*runs(hole[yi, j])):
        cells.append((yi[a_:a_ + n_], j, n_))
nb_grid = np.zeros(w.shape, bool); nb_grid[mf.r, mf.c] = (XF.n_city > 0).to_numpy()
obs19 = w.iloc[yi].to_numpy()
rows_ = yi
cities19 = cmpv.index
colset = {c: np.flatnonzero(city.to_numpy() == c) for c in cities19}
alive19 = alive.iloc[yi].to_numpy()
base_f = filled.iloc[yi].to_numpy()
rng = np.random.default_rng(3)
draws = []
keys = [bank[(bool(nb_grid[r[0], j]), min(int(np.searchsorted([3, 14], n)), 2))] for r, j, n in cells]
for _ in range(300):
    z = base_f.copy()
    for (r, j, n), pool in zip(cells, keys):
        z[r - yi[0], j] = np.maximum(np.expm1(np.log1p(z[r - yi[0], j]) + rng.choice(pool)), 0)
    z = np.where(alive19, z, np.nan)
    draws.append([np.nanmean(z[:, colset[c]]) for c in cities19])
D = pd.DataFrame(draws, columns=cities19)
ranks = D.rank(axis=1, ascending=False)

fig, ax = new(8, 6.5)
order = D.median().sort_values(ascending=False).index
ax.boxplot([D[c] for c in order], vert=False, showfliers=False); ax.set_yticks(range(1, len(order) + 1), order); ax.invert_yaxis(); ax.set_xlabel("2019 PM2.5 with filled holes redrawn (ug/m3)")
wd_ = D.quantile(.95) - D.quantile(.05)
rep.fig(fig, "city_value_draws", f"Fill error alone gives a 90% spread of up to {wd_.max():.1f} ug/m3 ({wd_.idxmax()}), median {wd_.median():.2f} across cities.", S)

# %%
pm = pd.DataFrame({k: (ranks == k).mean() for k in range(1, len(order) + 1)}).loc[order]
fig, ax = new(8, 7)
im = ax.imshow(pm.to_numpy(), cmap="viridis", vmin=0, vmax=1); ax.set_yticks(range(len(order)), order); ax.set_xticks(range(len(order)), range(1, len(order) + 1), fontsize=7); ax.set_xlabel("rank (1 is dirtiest)"); ax.grid(False)
fig.colorbar(im, ax=ax, label="share of draws")
sure = int((pm.max(axis=1) >= 0.95).sum())
rep.fig(fig, "rank_probability", f"{sure} of {len(order)} cities keep one rank in at least 95% of draws; the least settled is {pm.max(axis=1).idxmin()} (top rank share {pm.max(axis=1).min():.0%}).", S)
rep.result("cities with a settled rank", sure)

# %% [markdown]
# ### Tipping points and worst cases
# The draws assume the missing days behave like days the model has practised on. That cannot be checked. So two further tests drop that assumption.
# * **Tipping point:** for two neighbouring cities in the ranking, how wrong would the filled values have to be (all of the upper city's too high by a factor, all of the lower city's too low by the same factor) before they swap?
# * **Worst case:** set every missing value to that station's cleanest usual level (5th percentile for that month), then to its dirtiest (95th). No model is involved.

# %%
def parts(c):
    cols = colset[c]
    o, f, al = obs19[:, cols], base_f[:, cols], alive19[:, cols]
    miss_ = al & np.isnan(o)
    return np.nansum(o), f[miss_].sum(), al.sum()


tips = {}
for a_, b_ in zip(order[:-1], order[1:]):
    (oa, fa, na), (ob, fb, nb_) = parts(a_), parts(b_)
    tip = np.inf
    for k in np.arange(1, 5.001, 0.02):
        if (oa + fa / k) / na <= (ob + fb * k) / nb_:
            tip = k
            break
    tips[f"{a_} / {b_}"] = tip
tips = pd.Series(tips)
fig, ax = new(8, 7)
barh(ax, tips.replace(np.inf, 5).sort_values(), "factor needed to swap (5 means it takes 5 or more)")
rep.fig(fig, "tipping_points", f"{int((tips <= 1.25).sum())} of {len(tips)} neighbouring pairs swap if the filled values are off by 25% or less; {int(np.isinf(tips).sum())} need a factor above 5.", S)
rep.result("adjacent pairs that flip within 25%", int((tips <= 1.25).sum()))

# %%
L19 = w.copy()
past = w.loc[:"2019-12-31"]
bounds = {}
for name_, qq in [("low", .05), ("high", .95)]:
    qm = past.groupby(past.index.month).quantile(qq)
    qm = qm.fillna(past.quantile(qq)).fillna(past.stack().quantile(qq))
    z = w.iloc[yi].fillna(pd.DataFrame(qm.loc[w.index[yi].month].to_numpy(), index=w.index[yi], columns=w.columns))
    bounds[name_] = pooled(z, city, alive.iloc[yi])
B = pd.DataFrame(bounds).loc[order]
fig, ax = new(8, 6.5)
y_ = np.arange(len(B))
ax.hlines(y_, B.low, B.high, lw=4); ax.plot(cmpv.loc[order, "all station-days"], y_, "ko", ms=4); ax.set_yticks(y_, B.index); ax.invert_yaxis(); ax.set_xlabel("2019 PM2.5 (ug/m3): any value on the bar is possible")
rep.fig(fig, "worst_case_bounds", f"Without trusting any model, the widest city is {(B.high - B.low).idxmax()} ({B.low[(B.high - B.low).idxmax()]:.0f} to {B.high[(B.high - B.low).idxmax()]:.0f} ug/m3) and the narrowest {(B.high - B.low).idxmin()}. The dot (observed days only) sits outside the bar for {int(((cmpv.loc[order, 'all station-days'] < B.low) | (cmpv.loc[order, 'all station-days'] > B.high)).sum())} cities, which means the empty days usually read very differently from the recorded ones.", S)

# %%
n_ = len(order)
M_ = np.array([[1 if B.low[a_] > B.high[b_] else (-1 if B.high[a_] < B.low[b_] else 0) for b_ in order] for a_ in order])
fig, ax = new(8, 7.5)
ax.imshow(M_, cmap="coolwarm", vmin=-1.6, vmax=1.6); ax.set_xticks(range(n_), order, rotation=90, fontsize=7); ax.set_yticks(range(n_), order, fontsize=7); ax.grid(False)
und = (M_[np.triu_indices(n_, 1)] == 0).mean()
rep.fig(fig, "orderable_pairs", f"Red means the row city is dirtier whatever the missing days held, blue cleaner, grey cannot be ordered: {und:.0%} of {n_*(n_-1)//2} pairs cannot be ordered.", S)
rep.result("pairs that cannot be ordered (%)", float(100 * und))

# %% [markdown]
# ## 6. Headline two, with the holes filled

# %%
S = "11. Lockdown with uncertainty"
spec = lockdown_specs(w, city, cd, filled=filled, alive=alive)
m_s = spec[(spec.source.str.startswith("same")) & (spec.statistic == "mean") & (spec.coverage == 0.5) & (spec.baseline == "2019")]
pv_ = m_s.pivot_table(index="City", columns="source", values="change").dropna()
fig, ax = new(8, 6)
pv_.sort_values(pv_.columns[0]).plot.barh(ax=ax); ax.set_xlabel("PM2.5 change, 2019 to 2020 window (%)"); ax.set_ylabel("")
dd = (pv_.iloc[:, 0] - pv_.iloc[:, 1]).abs()
rep.fig(fig, "lockdown_filled_vs_gaps", f"With the same stations, filling the holes changes a city's lockdown estimate by a median {dd.median():.1f} points and at most {dd.max():.1f} ({dd.idxmax()}).", S)

# %%
ok = (w.loc[window(2019)].count() >= 34) & (w.loc[window(2020)].count() >= 34)
cols = ok[ok].index
rng = np.random.default_rng(5)
ci_ = {}
for c in sorted(city[cols].unique()):
    cc = [s for s in cols if city[s] == c]
    a_ = filled.loc[window(2019), cc].mean(axis=1).to_numpy(); b_ = filled.loc[window(2020), cc].mean(axis=1).to_numpy()
    wa = [a_[i:i + 7] for i in range(0, len(a_), 7)]; wb = [b_[i:i + 7] for i in range(0, len(b_), 7)]
    sim = [100 * (np.nanmean(np.concatenate([wb[i] for i in rng.integers(0, len(wb), len(wb))])) / np.nanmean(np.concatenate([wa[i] for i in rng.integers(0, len(wa), len(wa))])) - 1) for _ in range(1000)]
    ci_[c] = (100 * (np.nanmean(b_) / np.nanmean(a_) - 1), *np.percentile(sim, [2.5, 97.5]), len(cc))
C = pd.DataFrame(ci_, index=["change", "low", "high", "stations"]).T.sort_values("change")
fig, ax = new(8, 6.5)
y_ = np.arange(len(C))
ax.hlines(y_, C.low, C.high, lw=3); ax.plot(C.change, y_, "ko", ms=4); ax.axvline(0, color="k", lw=.8); ax.set_yticks(y_, [f"{c} ({int(n)})" for c, n in zip(C.index, C.stations)]); ax.set_xlabel("PM2.5 change (%), 95% range from redrawing weeks; (stations used)")
clear = int((C.high < 0).sum())
rep.fig(fig, "lockdown_ranges", f"Using the same stations in both years, {clear} of {len(C)} cities have a drop whose range stays below zero; {int((C.low > 0).sum())} rose for certain and the rest are unclear.", S)
rep.result("lockdown cities tested", int(len(C))); rep.result("lockdown cities with a clear drop", clear)
rep.result("lockdown median change, same stations (%)", float(C.change.median()))

# %%
cnt = spec.groupby("City").change.apply(lambda s: (s < 0).mean() * 100)
cnt = cnt[spec.groupby("City").change.size() >= 30].sort_values(ascending=False)
fig, ax = new(8, 6)
barh(ax, cnt, "specifications that show a drop (%)")
rep.fig(fig, "sign_agreement", f"{int((cnt == 100).sum())} of {len(cnt)} cities show a drop under every specification; {cnt.index[-1]} shows one in only {cnt.iloc[-1]:.0f}%.", S)
rep.result("cities with a drop in every specification", int((cnt == 100).sum()))

# %% [markdown]
# ## 7. A second pollutant
# NO2 comes mostly from traffic, so a lockdown should show up in it. It is also missing in different places.

# %%
wn = wide(sd, "NO2")[0]
sn = lockdown_specs(wn, city, cd, pol="NO2")
gn = sn.groupby("City").change.agg(["median", "min", "max", "size"]); gn = gn[gn["size"] >= 20].sort_values("median")
fig, ax = new(8, 6.5)
y_ = np.arange(len(gn))
ax.hlines(y_, gn["min"], gn["max"], lw=3, color="C2"); ax.plot(gn["median"], y_, "ko", ms=4); ax.axvline(0, color="k", lw=.8); ax.set_yticks(y_, gn.index); ax.invert_yaxis(); ax.set_xlabel("NO2 change across specifications (%), axis cut at 150"); ax.set_xlim(-100, 150)
rep.fig(fig, "no2_spec_range", f"For NO2 the median city changes by {gn['median'].median():+.0f}% and the typical span across specifications is {(gn['max']-gn['min']).median():.0f} points. The axis is cut at 150%; {gn['max'].idxmax()} reaches {gn['max'].max():+,.0f}% under one specification with very few readings.", S)
rep.result("NO2 median city change (%)", float(gn["median"].median()))

# %%
pmed = spec[~spec.source.str.endswith("filled")].groupby("City").change.median()
j_ = pd.concat([pmed, gn["median"]], axis=1, keys=["pm", "no2"]).dropna()
fig, ax = new(6, 5)
ax.scatter(j_.no2, j_.pm)
for c, r in j_.iterrows():
    ax.annotate(c, (r.no2, r.pm), fontsize=7)
ax.set_xlabel("NO2 change (%)"); ax.set_ylabel("PM2.5 change (%)")
rep.fig(fig, "pm_vs_no2", f"Across {len(j_)} cities the NO2 and PM2.5 changes have a rank correlation of {j_.pm.corr(j_.no2, method='spearman'):+.2f}.", S)
{k: v for k, v in rep.res.items() if k.startswith(("EXAM", "H", "lockdown", "cities", "pairs"))}
