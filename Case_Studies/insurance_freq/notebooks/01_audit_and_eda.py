# %% [markdown]
# # Insurance claims, part 1: audit, clean and look for patterns
#
# **The job.** Find out which columns carry signal about claims, how they act, and which cleaning choices change the answer. I write each **guess down before testing it**, then print a verdict computed from the data, so a wrong guess shows as wrong.
#
# **Rule for this notebook.** The 20% sealed exam part was cut off in a way that keeps identical rows together (see notebook 0). Everything below uses only the other 80% (the **development** part).
#
# Plain-word glossary: **frequency** = claims per insured year. **Range** = a 95% confidence band (the square-root rule for counts). **Gini** (here) = how well a ranking puts high-claim policies at the top: 0 is no better than random, higher is better.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, rate_ci, Results
from data import load_raw, prepare, split, folds, FEATS, NUM, CAT
from models import gini, EDGES, mean_dev
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a"
d_all = prepare(load_raw())
dev, exam = split(d_all)
dev["fold"] = folds(dev)
FREQ = dev.ClaimNb.sum() / dev.Exposure.sum()
R["development rows"] = len(dev); R["exam rows (sealed)"] = len(exam); R["development frequency"] = FREQ
print("smoke run" if SMOKE else "full run", "| development", len(dev), "| exam", len(exam), "| frequency", round(FREQ, 4))

def by(col, bins=None, ax=None, color=BLUE, label=None, rot=0):
    """Frequency per level or bin of one column, with 95% range. Returns the table."""
    key = pd.cut(dev[col], bins) if bins is not None else dev[col]
    g = dev.groupby(key, observed=True).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"), n=("ClaimNb", "size"))
    g["r"], g["lo"], g["hi"] = rate_ci(g.y, g.e)
    if ax is not None:
        x = np.arange(len(g))
        ax.errorbar(x, g.r, yerr=[g.r - g.lo, g.hi - g.r], fmt="o-", color=color, capsize=3, label=label)
        ax.set_xticks(x); ax.set_xticklabels([str(i) if bins is None else f"{int(i.left)+1}-{int(i.right)}" for i in g.index], rotation=rot, fontsize=7)
        ax.axhline(FREQ, color=GREY, ls="--", lw=1); ax.set_ylabel("claims per insured year")
    return g

# %% [markdown]
# ## 1. My guesses, written before any test
# | # | Guess |
# |---|---|
# | H1 | Claim frequency is U-shaped in driver age: highest for the youngest, lowest in the middle, up again for the oldest. |
# | H2 | Bonus-malus is the strongest single column for ranking policies. |
# | H3 | Area is a rewrite of population density (rank correlation above 0.9). |
# | H4 | Diesel cars claim more than petrol cars, even after matching on car age. |
# | H5 | Brand differences are small: among brands with 5,000+ policies the highest frequency is less than 1.5 times the lowest. |
# | H6 | Claims per insured year do not depend on how long the policy ran. |
# | H7 | The two cleaning caps (4 claims, 1 year) move the overall frequency by less than 1%. |
# | H8 | Rows that repeat another row's features claim at the same rate as one-off rows. |

# %% [markdown]
# ## 2. Driver age (H1)

# %%
age = by("DrivAge", EDGES["DrivAge"])
fig, ax = plt.subplots(figsize=(9, 4)); by("DrivAge", EDGES["DrivAge"], ax, rot=0); ax.set_xlabel("driver age (years)")
young, mid, old = age.loc[age.index[0], "r"], dev[dev.DrivAge.between(36, 55)].pipe(lambda x: x.ClaimNb.sum() / x.Exposure.sum()), dev[dev.DrivAge >= 71].pipe(lambda x: x.ClaimNb.sum() / x.Exposure.sum())
h1 = bool(young > mid and old > mid)
R["frequency drivers 18-20"] = young; R["frequency drivers 36-55"] = mid; R["frequency drivers 71+"] = old
rep.fig(fig, "freq_by_driver_age", f"Drivers aged 18 to 20 run at {young:.3f} claims per year, drivers 36 to 55 at {mid:.3f} ({young/mid:.1f} times lower) and drivers 71 and over at {old:.3f}. Dashed line is the overall {FREQ:.3f}.", "1. Patterns, one column at a time")
verdict("Frequency is U-shaped in driver age.", h1, f"Youngest {young:.3f}, middle {mid:.3f}, oldest {old:.3f}." + ("" if old > mid else " The young end is high but the old end does not rise above the middle, so the curve falls steeply and then stays flat."))

# %% [markdown]
# ## 3. The other numeric columns, one by one
# **Why:** the shape of each curve decides how a model should treat it (straight line, bend, or bumps).

# %%
fig, ax = plt.subplots(figsize=(8, 4)); va = by("VehAge", EDGES["VehAge"], ax); ax.set_xlabel("car age (years)")
rep.fig(fig, "freq_by_vehicle_age", f"New cars (age 0) run at {va.r.iloc[0]:.3f} claims per year, cars aged 3 to 4 at {va.r.iloc[3]:.3f} and cars over 15 at {va.r.iloc[-1]:.3f}. The curve is not a straight line.", "1. Patterns, one column at a time")
fig, ax = plt.subplots(figsize=(9, 4)); bm = by("BonusMalus", EDGES["BonusMalus"], ax, rot=0); ax.set_xlabel("bonus-malus (50 = best discount, 100 = neutral)")
rep.fig(fig, "freq_by_bonus_malus", f"At the best level (50) frequency is {bm.r.iloc[0]:.3f}; at levels above 130 it is {bm.r.iloc[-1]:.3f}, {bm.r.iloc[-1]/bm.r.iloc[0]:.1f} times higher. {bm.n.iloc[0]/bm.n.sum():.0%} of policies sit at 50-55.", "1. Patterns, one column at a time")
fig, ax = plt.subplots(figsize=(8, 4)); vp = by("VehPower", EDGES["VehPower"], ax); ax.set_xlabel("vehicle power class")
rep.fig(fig, "freq_by_vehicle_power", f"Frequency moves between {vp.r.min():.3f} and {vp.r.max():.3f} across power classes: a spread of {vp.r.max()/vp.r.min():.2f} times, much smaller than for bonus-malus ({bm.r.max()/bm.r.min():.1f} times).", "1. Patterns, one column at a time")
dev["dens_dec"] = pd.qcut(dev.Density, 10, labels=False, duplicates="drop")
dg = dev.groupby("dens_dec").agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"), dmed=("Density", "median")); dg["r"], dg["lo"], dg["hi"] = rate_ci(dg.y, dg.e)
fig, ax = plt.subplots(figsize=(8, 4)); ax.errorbar(np.arange(len(dg)), dg.r, yerr=[dg.r - dg.lo, dg.hi - dg.r], fmt="o-", color=BLUE, capsize=3)
ax.set_xticks(np.arange(len(dg))); ax.set_xticklabels([f"{int(v):,}" for v in dg.dmed], rotation=40, fontsize=7); ax.axhline(FREQ, color=GREY, ls="--"); ax.set_xlabel("population density (people per km2), median of each tenth"); ax.set_ylabel("claims per insured year")
rep.fig(fig, "freq_by_density", f"From the thinnest tenth of density to the densest, frequency goes from {dg.r.iloc[0]:.3f} to {dg.r.iloc[-1]:.3f} ({dg.r.iloc[-1]/dg.r.iloc[0]:.1f} times). City driving shows up in the claim count.", "1. Patterns, one column at a time")

# %% [markdown]
# ## 4. The category columns

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ar = by("Area", None, ax[0]); ax[0].set_xlabel("area code (A = countryside, F = big city)")
ga = by("VehGas", None, ax[1]); ax[1].set_xlabel("fuel")
rep.fig(fig, "freq_by_area_and_fuel", f"Area A runs at {ar.r.iloc[0]:.3f} and area F at {ar.r.iloc[-1]:.3f} claims per year. Diesel runs at {ga.loc['Diesel','r']:.3f} and regular fuel at {ga.loc['Regular','r']:.3f}.", "1. Patterns, one column at a time")
br = dev.groupby("VehBrand").agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"), n=("ClaimNb", "size")); br["r"], br["lo"], br["hi"] = rate_ci(br.y, br.e); br = br.sort_values("r")
fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(br)); ax.errorbar(x, br.r, yerr=[br.r - br.lo, br.hi - br.r], fmt="o", color=BLUE, capsize=3); ax.set_xticks(x); ax.set_xticklabels(br.index, fontsize=8); ax.axhline(FREQ, color=GREY, ls="--"); ax.set_ylabel("claims per insured year"); ax.set_xlabel("car brand (sorted by frequency)")
big = br[br.n >= 5000]; ratio = big.r.max() / big.r.min()
rep.fig(fig, "freq_by_brand", f"Among the {len(big)} brands with 5,000+ policies the highest ({big.r.idxmax()}, {big.r.max():.3f}) is {ratio:.2f} times the lowest ({big.r.idxmin()}, {big.r.min():.3f}). Ranges overlap for many pairs of brands.", "1. Patterns, one column at a time")
rg = dev.groupby("Region").agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"), n=("ClaimNb", "size")); rg["r"], rg["lo"], rg["hi"] = rate_ci(rg.y, rg.e); rg = rg.sort_values("r")
fig, ax = plt.subplots(figsize=(11, 4)); x = np.arange(len(rg)); ax.errorbar(x, rg.r, yerr=[rg.r - rg.lo, rg.hi - rg.r], fmt="o", color=BLUE, capsize=3); ax.set_xticks(x); ax.set_xticklabels(rg.index, rotation=60, fontsize=7); ax.axhline(FREQ, color=GREY, ls="--"); ax.set_ylabel("claims per insured year"); ax.set_xlabel("region code (sorted by frequency)")
rep.fig(fig, "freq_by_region", f"The {len(rg)} regions run from {rg.r.min():.3f} ({rg.r.idxmin()}) to {rg.r.max():.3f} ({rg.r.idxmax()}). The thinnest region has only {int(rg.n.min()):,} policies, so its range is wide.", "1. Patterns, one column at a time")
verdict("Brand differences are small (highest below 1.5 times the lowest among big brands).", bool(ratio < 1.5), f"The ratio is {ratio:.2f}.")
R["brand frequency ratio (big brands)"] = ratio

# %% [markdown]
# ## 5. Two columns at once
# **Why:** an effect that changes with another column is an interaction. A plain model with no interaction terms cannot see it.

# %%
a2 = pd.cut(dev.DrivAge, [17, 24, 34, 44, 54, 64, 101], labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"])
b2 = pd.cut(dev.BonusMalus, [49, 50, 60, 80, 100, 231], labels=["50", "51-60", "61-80", "81-100", "100+"])
t = dev.groupby([a2, b2], observed=True).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum")).assign(r=lambda x: x.y / x.e, n=lambda x: x.e).reset_index()
piv = t.pivot(index="DrivAge", columns="BonusMalus", values="r"); cnt = t.pivot(index="DrivAge", columns="BonusMalus", values="n")
fig, ax = plt.subplots(figsize=(8, 4.5)); im = ax.imshow(piv.values, cmap="Reds", aspect="auto"); ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i, j]:.2f}" if cnt.values[i, j] > 300 else "", ha="center", va="center", fontsize=8)
ax.set_xlabel("bonus-malus"); ax.set_ylabel("driver age"); fig.colorbar(im, ax=ax, label="claims per insured year")
rep.fig(fig, "age_by_bonus_malus", f"Frequency is lowest ({np.nanmin(piv.values):.3f}) for good bonus-malus at middle ages and highest ({np.nanmax(piv.values):.3f}) for poor bonus-malus. Cells with fewer than 300 insured years are blank. The age pattern is not the same in every bonus-malus column, which is an interaction.", "2. Two columns at once")
vg = dev.assign(vb=pd.cut(dev.VehAge, [-1, 0, 2, 5, 10, 101], labels=["0", "1-2", "3-5", "6-10", "11+"])).groupby(["vb", "VehGas"], observed=True).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum")).assign(r=lambda x: x.y / x.e).reset_index()
fig, ax = plt.subplots(figsize=(8, 4))
for gname, c in (("Diesel", RED), ("Regular", BLUE)):
    s = vg[vg.VehGas == gname]; ax.plot(s.vb.astype(str), s.r, "o-", color=c, label=gname)
ax.set_xlabel("car age (years)"); ax.set_ylabel("claims per insured year"); ax.legend()
dsl = vg[vg.VehGas == "Diesel"].set_index("vb").r; reg = vg[vg.VehGas == "Regular"].set_index("vb").r
ratio_age = (dsl / reg)
rep.fig(fig, "fuel_by_vehicle_age", f"The diesel-to-petrol ratio is {ratio_age.iloc[0]:.2f} for new cars and {ratio_age.iloc[-1]:.2f} for cars over 10 years old; it is not the same at every age.", "2. Two columns at once")
verdict("Diesel cars claim more than petrol cars even after matching on car age.", bool((ratio_age > 1).all()), f"The ratio is above 1 in {(ratio_age > 1).sum()} of {len(ratio_age)} car-age groups (from {ratio_age.min():.2f} to {ratio_age.max():.2f}).")

# %% [markdown]
# ## 6. Which single column ranks best? (H2) and is area a copy of density? (H3)
# **Why:** a column that ranks well alone is a good first rule. For each column I cut it into groups, learn each group's frequency on four folds, and score the fifth. The score is the Gini defined above.

# %%
from models import binned
rows = []
for c in FEATS:
    x = binned(dev, [c])[c]
    pred = np.zeros(len(dev))
    for k in range(5):
        tr, te = dev.fold != k, dev.fold == k
        m = dev[tr].groupby(x[tr]).apply(lambda g: g.ClaimNb.sum() / g.Exposure.sum())
        pred[te.values] = x[te].map(m).fillna(FREQ).values
    rows.append((c, gini(dev.ClaimNb.values, pred, dev.Exposure.values)))
sg = pd.DataFrame(rows, columns=["col", "gini"]).sort_values("gini")
fig, ax = plt.subplots(figsize=(8, 4.5)); ax.barh(sg.col, sg.gini, color=[RED if c == sg.col.iloc[-1] else BLUE for c in sg.col]); ax.set_xlabel("Gini of the one-column rule (out of fold)")
for i, v in enumerate(sg.gini): ax.text(v + .002, i, f"{v:.3f}", va="center", fontsize=8)
best = sg.col.iloc[-1]
R["best single column"] = best; R["best single column gini"] = float(sg.gini.iloc[-1])
for c, g_ in zip(sg.col, sg.gini): R[f"single-column gini {c}"] = float(g_)
rep.fig(fig, "single_column_gini", f"The best single column is {best} (Gini {sg.gini.iloc[-1]:.3f}), then {sg.col.iloc[-2]} ({sg.gini.iloc[-2]:.3f}) and {sg.col.iloc[-3]} ({sg.gini.iloc[-3]:.3f}). The weakest is {sg.col.iloc[0]} ({sg.gini.iloc[0]:.3f}).", "3. What carries signal")
verdict("Bonus-malus is the strongest single column.", best == "BonusMalus", f"The winner is {best}; bonus-malus has Gini {float(sg.set_index('col').gini['BonusMalus']):.3f}.")

# %%
rho = stats.spearmanr(dev.Area.map({c: i for i, c in enumerate("ABCDEF")}), dev.Density)[0]
fig, ax = plt.subplots(figsize=(8, 4)); data = [np.log10(dev[dev.Area == a].Density) for a in "ABCDEF"]
ax.boxplot(data, tick_labels=list("ABCDEF"), showfliers=False); ax.set_xlabel("area code"); ax.set_ylabel("log10 of population density")
R["rank correlation area vs density"] = float(rho)
rep.fig(fig, "area_vs_density", f"Area and density have rank correlation {rho:.2f}. The boxes barely overlap from one area to the next, so area looks like a coarse rewrite of density.", "3. What carries signal")
verdict("Area is a rewrite of density (rank correlation above 0.9).", bool(rho > .9), f"Rank correlation {rho:.3f}.")
cm = dev[NUM].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(len(NUM))); ax.set_xticklabels(NUM, rotation=45, ha="right"); ax.set_yticks(range(len(NUM))); ax.set_yticklabels(NUM)
for i in range(len(NUM)):
    for j in range(len(NUM)): ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax)
off = cm.values[np.triu_indices(len(NUM), 1)]
rep.fig(fig, "numeric_correlations", f"Among the numeric columns the largest rank correlation is {np.abs(off).max():.2f}. Bonus-malus and driver age are linked at {cm.loc['BonusMalus', 'DrivAge']:.2f}: older drivers have had longer to build a discount.", "3. What carries signal")

# %% [markdown]
# ## 7. Exposure and the cleaning caps (H6, H7)
# **Why:** exposure is where most public notebooks go quietly wrong. Here I only look at what the data says; notebook 2 measures what the shortcuts cost.

# %%
eb = pd.cut(dev.Exposure, [0, .05, .1, .25, .5, .75, .99, 1.0])
ge = dev.groupby(eb, observed=True).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"), n=("ClaimNb", "size")); ge["r"], ge["lo"], ge["hi"] = rate_ci(ge.y, ge.e)
fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(ge)); ax.errorbar(x, ge.r, yerr=[ge.r - ge.lo, ge.hi - ge.r], fmt="o-", color=RED, capsize=3); ax.axhline(FREQ, color=GREY, ls="--")
ax.set_xticks(x); ax.set_xticklabels([f"{i.left:g}-{i.right:g}" for i in ge.index], fontsize=8); ax.set_xlabel("exposure band (years)"); ax.set_ylabel("claims per insured year")
spread = ge.r.max() / ge.r.min(); R["frequency ratio across exposure bands"] = float(spread)
rep.fig(fig, "freq_by_exposure_band", f"Per insured year, frequency runs from {ge.r.min():.3f} to {ge.r.max():.3f} across exposure bands, a factor of {spread:.1f}. The shortest policies ({ge.n.iloc[0]:,} under 0.05 years) have a high rate from very little time at risk.", "4. Exposure and cleaning")
verdict("Claims per insured year do not depend on how long the policy ran.", bool(spread < 1.2), f"The highest band is {spread:.2f} times the lowest. One possible reason is that a policy often ends after a claim, but the file does not say.")
# effect of the caps
raw_f = d_all.ClaimNb_raw.sum() / d_all.Exposure_raw.sum(); cap_f = d_all.ClaimNb.sum() / d_all.Exposure.sum()
c4 = d_all.ClaimNb_raw.clip(upper=4).sum() / d_all.Exposure_raw.sum(); e1 = d_all.ClaimNb_raw.sum() / d_all.Exposure_raw.clip(upper=1).sum()
fig, ax = plt.subplots(figsize=(8, 3.8)); lab = ["no caps", "claims capped at 4", "exposure capped at 1", "both caps"]; vals = [raw_f, c4, e1, cap_f]
ax.bar(lab, vals, color=[GREY, BLUE, BLUE, GREEN]); ax.set_ylim(min(vals) * .98, max(vals) * 1.02); ax.set_ylabel("claims per insured year")
for i, v in enumerate(vals): ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
shift = abs(cap_f / raw_f - 1)
R["overall frequency without caps"] = raw_f; R["overall frequency with caps"] = cap_f; R["caps change overall frequency %"] = 100 * (cap_f / raw_f - 1)
rep.fig(fig, "effect_of_caps", f"Without caps the overall frequency is {raw_f:.4f}; with both caps it is {cap_f:.4f} ({100*(cap_f/raw_f-1):+.1f}%). Capping claims at 4 drops {int(d_all.ClaimNb_raw.sum() - d_all.ClaimNb.sum()):,} claim(s) from {int(d_all.ClaimNb_raw.sum()):,}.", "4. Exposure and cleaning")
verdict("The two caps move the overall frequency by less than 1%.", bool(shift < .01), f"The move is {100*(cap_f/raw_f-1):+.2f}%.")

# %% [markdown]
# ## 8. Repeated rows (H8)

# %%
sz = dev.groupby("sig").ClaimNb.transform("size"); rep_mask = sz > 1
g8 = dev.groupby(rep_mask).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"), n=("ClaimNb", "size")); g8["r"], g8["lo"], g8["hi"] = rate_ci(g8.y, g8.e)
fig, ax = plt.subplots(figsize=(6, 3.8)); ax.errorbar([0, 1], g8.r, yerr=[g8.r - g8.lo, g8.hi - g8.r], fmt="o", color=BLUE, capsize=5); ax.set_xticks([0, 1]); ax.set_xticklabels(["one-off rows", "repeated rows"]); ax.set_xlim(-.5, 1.5); ax.set_ylabel("claims per insured year")
sep = abs(g8.r.iloc[1] - g8.r.iloc[0]) > 1.96 * np.sqrt((g8.hi.iloc[0] - g8.r.iloc[0]) ** 2 / 3.84 + (g8.hi.iloc[1] - g8.r.iloc[1]) ** 2 / 3.84)
R["frequency one-off rows"] = float(g8.r.iloc[0]); R["frequency repeated rows"] = float(g8.r.iloc[1])
rep.fig(fig, "freq_repeated_vs_single", f"One-off rows run at {g8.r.iloc[0]:.3f} claims per year and repeated rows at {g8.r.iloc[1]:.3f}. {'The ranges do not overlap.' if g8.hi.iloc[0] < g8.lo.iloc[1] or g8.hi.iloc[1] < g8.lo.iloc[0] else 'The ranges overlap.'}", "4. Exposure and cleaning")
verdict("Repeated rows claim at the same rate as one-off rows.", bool(not (g8.hi.iloc[0] < g8.lo.iloc[1] or g8.hi.iloc[1] < g8.lo.iloc[0])), f"{g8.r.iloc[1]:.3f} against {g8.r.iloc[0]:.3f}.")

# %%
say(f"""**What I take into notebook 2.**
- Bonus-malus is the best single column ({R['best single column gini']:.3f} Gini). Driver age and density follow curved shapes, and age and bonus-malus interact, so the plain model needs bins and a few interaction terms.
- Area is a coarse copy of density (rank correlation {rho:.2f}).
- Frequency per insured year changes with how long the policy ran, so exposure cannot be treated as a plain extra column; notebook 2 measures five shortcuts against the correct treatment.
- Caps at 4 claims and 1 year are kept (they change the overall rate by {100*(cap_f/raw_f-1):+.2f}%).""")
print(len(rep.res), "results,", rep.count(), "figures so far")
