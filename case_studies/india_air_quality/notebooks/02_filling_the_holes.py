# %% [markdown]
# # India air quality, part 2: how well can a hole be filled?
#
# Part 1 showed the holes. To say what they do to the headlines I need to know how good a filled-in value can be. A missing reading has no true value to compare with, so I **hide readings that exist** and try to get them back.
#
# **The test**
# * Hidden blocks copy the lengths of real gaps (cut at 60 days), because real outages come in runs.
# * Three development years, each scored by a model that learned only from earlier years: 2017, 2018, 2019.
# * 2020 is kept sealed for part 3.
# * Score: **MAE**, the average size of the miss in ug/m3. Lower is better.
#
# Simple rules go first. A model earns its place only if it beats the best rule.
#
# **Guess H6:** hiding single random days (the common shortcut) makes the error look at least 20% smaller than hiding real-length blocks.
# **Guess H7:** boosted trees beat the best simple rule by at least 5%.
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


from sklearn.linear_model import Ridge
dev_w, dev_alive = w.loc[:"2019-12-31"], alive.loc[:"2019-12-31"]
YEARS = [2017, 2018, 2019]


def real_lengths(before):
    return gap_table(w.loc[:before], alive.loc[:before]).length.to_numpy()


def fold(year, single=False, seed=7):
    """Training rows from years before `year`; test rows hidden inside `year`."""
    end = pd.Timestamp(year - 1, 12, 31)
    lengths = real_lengths(end)
    Xtr, mtr = training_rows(w, alive, city, lengths, w.index[0], end)
    last = pd.Timestamp(year, 12, 31)
    hide = make_mask(w.loc[:last], lengths, pd.Timestamp(year, 1, 1), last, frac=0.2, seed=seed, single=single)
    Xte, mte = features(w.loc[:last], alive.loc[:last], city, hide, clim_until=pd.Timestamp(year, 1, 1))
    return Xtr, mtr, Xte, mte


folds = {y: fold(y) for y in YEARS}
{y: (len(f[0]), len(f[2])) for y, f in folds.items()}

# %% [markdown]
# ## 1. What a hidden block looks like

# %%
S = "4. The hide-and-fill test"
last = pd.Timestamp("2019-12-31")
hide = make_mask(dev_w, real_lengths("2018-12-31"), pd.Timestamp("2019-01-01"), last, frac=0.2, seed=7)
s = "DL001" if "DL001" in w else w.columns[0]
j = list(w.columns).index(s)
fig, ax = new(10, 3.4)
x = dev_w.loc["2019", s]; h = pd.Series(hide[:, j], index=dev_w.index).loc["2019"]
ax.plot(x.index, x.where(~h), color="0.4", label="kept"); ax.plot(x.index, x.where(h), color="C3", label="hidden, to be filled"); ax.legend(); ax.set_ylabel(f"PM2.5 at {s}")
rep.fig(fig, "hidden_blocks_example", f"Station {s} in 2019: {int(h.sum())} readings are hidden in blocks and must be rebuilt from what is left.", S)

# %%
a = pd.Series(np.minimum(real_lengths("2018-12-31"), 60))
hb = pd.Series(np.concatenate([runs(hide[:, k])[1] for k in range(hide.shape[1])]))
fig, ax = new(8, 3.4)
for x, lab in [(a, "real gaps before 2019 (cut at 60)"), (hb, "hidden blocks in 2019")]:
    ax.plot(np.sort(x), np.linspace(0, 1, len(x)), label=lab)
ax.set_xscale("log"); ax.set_xlabel("block length (days)"); ax.set_ylabel("share of blocks at or below"); ax.legend()
in_long = hb[hb >= 7].sum() / hb.sum()
rep.fig(fig, "block_lengths", f"The median real gap is {a.median():.0f} days and the median hidden block {hb.median():.0f}; {in_long:.0%} of hidden readings sit in blocks of 7 days or more. Blocks can end early where a real hole already was, and blocks placed side by side join into longer ones.", S)

# %% [markdown]
# ## 2. Simple rules

# %%
rules = {}
for y, (_, _, Xte, mte) in folds.items():
    for k, p in rule_predictions(Xte).items():
        rules[(k, y)] = mae(mte.y, p)
R = pd.Series(rules).unstack()
fig, ax = new(8, 3.8)
R.mean(1).sort_values().plot.barh(ax=ax); ax.invert_yaxis(); ax.set_xlabel("average miss, mean of 3 years (ug/m3)"); ax.set_ylabel("")
best_rule = R.mean(1).idxmin()
rep.fig(fig, "rules", f"The best simple rule is '{best_rule}' with an average miss of {R.mean(1).min():.1f} ug/m3; '{R.mean(1).idxmax()}' misses by {R.mean(1).max():.1f}.", S)
rep.result("best simple rule", best_rule)
rep.result("validation best rule MAE", float(R.mean(1).min()))

# %% [markdown]
# ## 3. Models
# Two choices are compared: a straight-line model (ridge) and boosted trees. Each can predict the reading directly, or predict only the **correction** to the "city average plus station habit" rule.

# %%
def base_of(X):
    return rule_predictions(X)["city average plus station habit"].to_numpy()


def ridge_table(X, fill):
    return pd.concat([X.fillna(fill), X.isna().add_suffix("_missing").astype(float)], axis=1)


def run(kind, Xtr, mtr, Xte, correction, cols=FEATURES, **kw):
    base_tr = base_of(Xtr) if correction else 0.0
    base_te = base_of(Xte) if correction else 0.0
    if kind == "ridge":
        fill = Xtr[cols].median()
        A, B = ridge_table(Xtr[cols], fill), ridge_table(Xte[cols], fill)
        sc = (A.mean(), A.std().replace(0, 1))
        m = Ridge(alpha=1.0).fit((A - sc[0]) / sc[1], mtr.y - base_tr)
        return m.predict((B - sc[0]) / sc[1]) + base_te
    return fit_hgb(Xtr[cols], mtr.y - base_tr, **kw).predict(Xte[cols]) + base_te


res, preds = {}, {}
for kind in ["ridge", "hgb"]:
    for corr in [False, True]:
        name = ("boosted trees" if kind == "hgb" else "ridge") + (", correction" if corr else ", direct")
        for y, (Xtr, mtr, Xte, mte) in folds.items():
            preds[(name, y)] = run(kind, Xtr, mtr, Xte, corr)
            res[(name, y)] = mae(mte.y, preds[(name, y)])
M = pd.Series(res).unstack()
M

# %%
allm = pd.concat([R, M])
fig, ax = new(8, 4.6)
allm.mean(1).sort_values().plot.barh(ax=ax, color=["C1" if i in M.index else "C0" for i in allm.mean(1).sort_values().index]); ax.invert_yaxis(); ax.set_xlabel("average miss (ug/m3)"); ax.set_ylabel("")
gain = 100 * (1 - M.mean(1).min() / R.mean(1).min())
rep.fig(fig, "models_vs_rules", f"'{M.mean(1).idxmin()}' misses by {M.mean(1).min():.1f} ug/m3, {gain:.0f}% less than the best rule.", S)

# %%
fig, ax = new(8, 3.8)
allm.loc[[best_rule, "station month average", M.mean(1).idxmin()]].T.plot(ax=ax, marker="o"); ax.set_xticks(YEARS); ax.set_ylabel("average miss (ug/m3)"); ax.set_xlabel("year scored")
w_ = M.mean(1).idxmin()
rep.fig(fig, "fold_by_year", f"The model beats the best rule in {int((M.loc[w_] < R.loc[best_rule]).sum())} of 3 years; its miss moves from {M.loc[w_].max():.1f} to {M.loc[w_].min():.1f} across years.", S)

# %% [markdown]
# ## 4. The single-day shortcut
# **Why:** hiding random single days leaves yesterday and tomorrow in place, which is far easier than a real outage.

# %%
S = "5. Experiments"
Xs_tr, ms_tr, Xs, ms = fold(2019, single=True)
Xtr, mtr, Xte, mte = folds[2019]
name = M.mean(1).idxmin(); kind = "hgb" if name.startswith("boosted") else "ridge"; corr = name.endswith("correction")
p_single = run(kind, Xtr, mtr, Xs, corr)
comp = pd.DataFrame({"real-length blocks": {**{k: mae(mte.y, p) for k, p in rule_predictions(Xte).items()}, "model": mae(mte.y, preds[(name, 2019)])},
                     "single random days": {**{k: mae(ms.y, p) for k, p in rule_predictions(Xs).items()}, "model": mae(ms.y, p_single)}})
fig, ax = new(9, 4)
comp.plot.barh(ax=ax); ax.invert_yaxis(); ax.set_xlabel("average miss on 2019 (ug/m3)")
infl = 100 * (1 - comp.loc["model", "single random days"] / comp.loc["model", "real-length blocks"])
rep.fig(fig, "single_day_shortcut", f"With single hidden days the model's miss looks {infl:.0f}% smaller ({comp.loc['model', 'single random days']:.1f} against {comp.loc['model', 'real-length blocks']:.1f}); straight-line filling looks {100*(1-comp.loc['straight line across gap','single random days']/comp.loc['straight line across gap','real-length blocks']):.0f}% smaller.", S)
rep.result("H6 error looks smaller with single days (%)", float(infl))
rep.result("H6 verdict", "held" if infl >= 20 else "failed")

# %%
bins, labs = [0, 1, 3, 7, 14, 30, 10**5], ["1", "2-3", "4-7", "8-14", "15-30", "31+"]
gl = pd.cut(mte.gap, bins, labels=labs)
P = {**rule_predictions(Xte), "model": pd.Series(preds[(name, 2019)])}
G = pd.DataFrame({k: [mae(mte.y[gl == l], np.asarray(p)[gl == l]) for l in labs] for k, p in P.items()}, index=labs)
fig, ax = new(9, 4)
G.plot(ax=ax, marker="o", legend=False); fig.legend(loc="outside right upper", fontsize=8); ax.set_xlabel("length of the hidden block (days)"); ax.set_ylabel("average miss (ug/m3)"); ax.legend(fontsize=8)
rep.fig(fig, "error_by_gap", f"Straight-line filling goes from {G['straight line across gap'].iloc[0]:.1f} ug/m3 on 1-day holes to {G['straight line across gap'].iloc[-1]:.1f} on month-plus ones; the model goes from {G.model.iloc[0]:.1f} to {G.model.iloc[-1]:.1f}.", S)

# %%
has = np.where(Xte.n_city > 0, "neighbour reporting", "no neighbour")
N = pd.DataFrame({k: pd.Series(np.abs(np.expm1(mte.y) - np.expm1(np.asarray(p)))).groupby(has).mean() for k, p in P.items()})
fig, ax = new(9, 3.6)
N.T.plot.barh(ax=ax); ax.invert_yaxis(); ax.set_xlabel("average miss (ug/m3)")
rep.fig(fig, "neighbours_matter", f"With another station of the city reporting, the model misses by {N.loc['neighbour reporting', 'model']:.1f} ug/m3; with none, by {N.loc['no neighbour', 'model']:.1f} ({int((has == 'no neighbour').sum()):,} of {len(has):,} hidden readings have no neighbour).", S)

# %%
drops = {"city today and city habit": ["city_today", "city_plus_offset", "offset", "n_city"], "readings around the gap": ["prev", "next", "interp", "days_since", "days_until"],
         "other cities today": ["national_today"], "calendar": ["doy_sin", "doy_cos", "weekday"], "station month average": ["station_month"]}
full = mae(mte.y, preds[(name, 2019)])
D = pd.Series({k: mae(mte.y, run(kind, Xtr, mtr, Xte, corr, cols=[c for c in FEATURES if c not in v])) - full for k, v in drops.items()}).sort_values(ascending=False)
fig, ax = new(8, 3.4)
barh(ax, D, "extra miss when this group is removed (ug/m3)")
rep.fig(fig, "ablation", f"Removing {D.index[0]} costs {D.iloc[0]:+.2f} ug/m3, the largest of any group; removing {D.index[-1]} costs {D.iloc[-1]:+.2f}.", S)

# %%
grid = {(leaf, lr): mae(mte.y, run("hgb", Xtr, mtr, Xte, True, max_leaf_nodes=leaf, learning_rate=lr)) for leaf in [15, 31, 63] for lr in [0.03, 0.06, 0.12]}
Gd = pd.Series(grid).unstack()
fig, ax = new(6, 4)
im = ax.imshow(Gd.to_numpy(), cmap="viridis_r")
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{Gd.iat[i, j]:.2f}", ha="center", va="center", color="black", bbox=dict(fc="white", alpha=.8, lw=0))
ax.set_xticks(range(3), Gd.columns); ax.set_yticks(range(3), Gd.index); ax.set_xlabel("learning rate"); ax.set_ylabel("leaves per tree"); ax.grid(False)
leaf, lr = min(grid, key=grid.get)
rep.fig(fig, "tuning_grid", f"On 2019 the grid spans {Gd.min().min():.2f} to {Gd.max().max():.2f} ug/m3; the best cell is {leaf} leaves at learning rate {lr}. The spread is small, so tuning matters little here.", S)

# %%
rng = np.random.default_rng(0)
sizes = [0.03, 0.1, 0.3, 1.0]
curve = []
for f_ in sizes:
    i = rng.choice(len(Xtr), int(f_ * len(Xtr)), replace=False)
    curve.append(mae(mte.y, run("hgb", Xtr.iloc[i], mtr.iloc[i], Xte, True, max_leaf_nodes=leaf, learning_rate=lr)))
fig, ax = new(8, 3.4)
ax.plot([int(f_ * len(Xtr)) for f_ in sizes], curve, marker="o"); ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("average miss on 2019 (ug/m3)")
rep.fig(fig, "learning_curve", f"Going from {int(.3*len(Xtr)):,} to {len(Xtr):,} training rows changes the miss by {curve[-1]-curve[-2]:+.2f} ug/m3, so more rows of the same kind would add little.", S)

# %% [markdown]
# ## 5. Lock the choice
# The settings below are fixed now, before 2020 is opened.

# %%
tuned = np.mean([mae(f[3].y, run("hgb", f[0], f[1], f[2], True, max_leaf_nodes=leaf, learning_rate=lr)) for f in folds.values()])
final = {"kind": "hgb", "correction": True, "max_leaf_nodes": int(leaf), "learning_rate": float(lr), "best_rule": best_rule}
if tuned > M.mean(1).min():
    final = {"kind": kind, "correction": bool(corr), "max_leaf_nodes": 31, "learning_rate": 0.06, "best_rule": best_rule}
val = float(min(tuned, M.mean(1).min()))
(REPORTS / "finalists.json").write_text(json.dumps(final, indent=1))
rep.result("validation model MAE", val)
g7 = 100 * (1 - val / R.mean(1).min())
rep.result("H7 gain over best rule (%)", float(g7))
rep.result("H7 verdict", "held" if g7 >= 5 else "failed")

# %%
p = np.expm1(preds[(name, 2019)]); t = np.expm1(mte.y)
fig, ax = new(5.5, 5)
ax.hexbin(t, p, gridsize=60, bins="log", extent=(0, 300, 0, 300)); ax.plot([0, 300], [0, 300], "k--", lw=.8); ax.set_xlabel("hidden value"); ax.set_ylabel("filled value")
hi_ = t > 150
rep.fig(fig, "filled_vs_true_dev", f"On 2019, readings above 150 ug/m3 are filled {np.mean(p[hi_] - t[hi_]):+.0f} ug/m3 off on average: the model pulls extreme days toward the middle.", S)
final
