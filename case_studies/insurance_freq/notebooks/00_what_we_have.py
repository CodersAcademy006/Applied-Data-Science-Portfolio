# %% [markdown]
# # Insurance claims, part 0: what is actually in this file?
#
# **The job.** An insurer sells car liability cover. Each policy runs for some part of a year (its **exposure**), and during that time the driver causes zero, one or more claims. To set a fair price the insurer needs to know **how many claims a year to expect from each kind of driver**. That number is the claim **frequency**. Price too low for a risky driver and money is lost; price too high for a safe driver and a rival takes the customer.
#
# **The data.** 678,013 French policies (OpenML 41214, `freMTPL2freq`, licence CC0). Each row has the driver's age, the car's age and power, the bonus-malus level (a French discount or surcharge scale based on past claims, 50 is the best, 100 is neutral), the car brand and fuel, the area, the region, the population density, the insured time in years and the claim count.
#
# **What is different about this study.** The usual public notebook fits a Poisson model and a boosted model and compares two scores. This study asks two other questions. First: **how much does each common shortcut with exposure change the answer?** (notebook 2 measures it). Second: **if two insurers price the same customers with different models and customers pick the cheaper quote, who ends up with the profit and who with the bad risks?** (notebook 3, a price-war simulation with assumed prices). Nothing is modelled in this notebook; it only looks.
#
# Plain-word glossary: **exposure** = insured years. **Frequency** = claims per insured year. **Poisson** = the usual model for counts of rare events. **Deviance** = the Poisson way of scoring a prediction; smaller is better.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, rate_ci
from data import load_raw, prepare, FEATS, NUM, CAT
PROJ, OUT = paths(HERE)
rep = Report(OUT)
BLUE, RED, GREY = "#3b6e8f", "#c0504d", "#8c8c8c"
raw = load_raw()
d = prepare(raw)
print("smoke run" if SMOKE else "full run", "| raw rows", len(raw))

# %% [markdown]
# ## 1. First look: ten real rows
# **Why:** before any chart I want to see real rows, because charts hide strange values.

# %%
pd.set_option("display.width", 200)
show = raw.sample(10, random_state=1).drop(columns=[]).copy()
show["IDpol"] = show.IDpol.astype(int)
n_rows = len(raw)
rep.result("policies", n_rows); rep.result("raw columns", raw.shape[1])
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off")
t = ax.table(cellText=show.round(3).values, colLabels=list(show.columns), loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.3)
rep.fig(fig, "raw_rows", f"Ten raw rows out of {n_rows:,}. Each row is one policy: who drives (age, bonus-malus), what they drive (power, age, brand, fuel), where they live (area, density, region), how long they were insured (Exposure, in years) and how many claims they caused (ClaimNb).", "0. What we have")
show

# %% [markdown]
# ## 2. How many claims, how rare?
# **Why:** claims are rare events. How rare decides which scores are even meaningful. A model that says "nobody ever claims" is right on almost every row and still useless.

# %%
cn = raw.ClaimNb.value_counts().sort_index()
freq = raw.ClaimNb.sum() / raw.Exposure.sum()
rep.result("claims per insured year (raw)", freq); rep.result("share of policies with no claim %", 100 * (raw.ClaimNb == 0).mean())
rep.result("max claims on one policy", int(raw.ClaimNb.max()))
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(cn.index.astype(str), cn.values, color=BLUE); ax.set_yscale("log")
for i, v in enumerate(cn.values): ax.text(i, v * 1.15, f"{v:,}", ha="center", fontsize=7)
ax.set_xlabel("claims on one policy"); ax.set_ylabel("policies (log scale)")
rep.fig(fig, "claim_count_distribution", f"{(raw.ClaimNb == 0).mean():.1%} of policies have no claim at all; the highest count on one policy is {int(raw.ClaimNb.max())}. Overall that is {freq:.3f} claims per insured year, about one claim per {1/freq:.0f} policy-years.", "0. What we have")

# %%
big = raw[raw.ClaimNb >= 5]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.scatter(big.Exposure, big.ClaimNb, color=RED, s=40); ax.set_xlabel("exposure (years)"); ax.set_ylabel("claims on the policy")
for _, r in big.iterrows(): ax.annotate(f"{int(r.ClaimNb)}", (r.Exposure, r.ClaimNb), fontsize=7, xytext=(3, 3), textcoords="offset points")
rep.result("policies with 5 or more claims", len(big))
rep.fig(fig, "extreme_claim_counts", f"{len(big)} policies show 5 or more claims, and several of them over a few months of cover. Those are suspicious (possibly several claims booked on one record). The usual cleaning rule caps counts at 4, which I will apply and then measure in notebook 1.", "0. What we have")

# %% [markdown]
# ## 3. Exposure: how long each policy was insured
# **Why:** exposure is the single most important column to get right. A policy insured for 3 months can only produce a quarter of a year's claims. Treating every row as one full year hides this.

# %%
n_over = int((raw.Exposure > 1).sum()); n_full = int((raw.Exposure.between(0.99, 1.0)).sum())
rep.result("policies with exposure above 1 year", n_over); rep.result("policies insured the full year %", 100 * n_full / n_rows)
rep.result("mean exposure", raw.Exposure.mean())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(raw.Exposure, bins=100, color=BLUE); ax[0].set_xlabel("exposure (years)"); ax[0].set_ylabel("policies")
ax[1].hist(raw.Exposure.clip(upper=1.05), bins=100, color=BLUE); ax[1].set_yscale("log"); ax[1].set_xlabel("exposure (years), log count"); ax[1].set_ylabel("policies")
rep.fig(fig, "exposure_distribution", f"Mean exposure is {raw.Exposure.mean():.2f} years. {n_full/n_rows:.1%} of policies were insured the full year and {n_over:,} have an exposure above 1 year, which cannot be right for a one-year file (the max is {raw.Exposure.max():.2f}). I cap those at 1.", "0. What we have")

# %%
bk = pd.cut(raw.Exposure, [0, .02, .05, .1, .25, .5, .75, .99, 2.1])
g = raw.groupby(bk, observed=True).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"), n=("ClaimNb", "size"), pol=("ClaimNb", "mean"))
r, lo, hi = rate_ci(g.y, g.e)
rep.result("claims per year on policies under 0.05 years", float(g.y.iloc[:2].sum() / g.e.iloc[:2].sum()))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(g)); ax[0].bar(x, g.pol, color=BLUE); ax[0].set_xticks(x); ax[0].set_xticklabels([str(i) for i in g.index], rotation=40, ha="right", fontsize=7)
ax[0].set_ylabel("claims per policy"); ax[0].set_title("per policy")
ax[1].errorbar(x, r, yerr=[r - lo, hi - r], fmt="o", color=RED, capsize=3); ax[1].set_xticks(x); ax[1].set_xticklabels([str(i) for i in g.index], rotation=40, ha="right", fontsize=7)
ax[1].set_ylabel("claims per insured year"); ax[1].set_title("per insured year (95% range)")
rep.fig(fig, "claims_by_exposure_band", f"Left: claims per policy rise with exposure, as they should. Right: per insured year, the shortest policies (under {g.index[1].right} years) run at {g.y.iloc[:2].sum()/g.e.iloc[:2].sum():.2f} claims per year against {freq:.2f} overall. Very short policies are not a clean sample of a normal year, so how I treat exposure will matter.", "0. What we have")

# %% [markdown]
# ## 4. The columns, one by one
# **Why:** I want to see ranges and piles of values before I trust any of them.

# %%
fig, ax = plt.subplots(2, 3, figsize=(12, 6.2)); ax = ax.ravel()
for a, c in zip(ax, NUM):
    a.hist(raw[c], bins=min(60, int(raw[c].nunique())), color=BLUE); a.set_title(c); a.set_ylabel("policies")
    if c == "Density": a.set_yscale("log")
ax[5].axis("off")
rep.result("max vehicle age", int(raw.VehAge.max())); rep.result("max bonus-malus", int(raw.BonusMalus.max())); rep.result("max driver age", int(raw.DrivAge.max()))
rep.fig(fig, "numeric_columns", f"Driver age runs {int(raw.DrivAge.min())} to {int(raw.DrivAge.max())}, vehicle age 0 to {int(raw.VehAge.max())}, bonus-malus {int(raw.BonusMalus.min())} to {int(raw.BonusMalus.max())} (most policies sit at {int(raw.BonusMalus.mode()[0])}, the best level). Several columns pile up at a ceiling value (age 100, bonus-malus above 150); those are cap codes more than real people.", "0. What we have")

# %%
fig, ax = plt.subplots(2, 2, figsize=(11, 6.5)); ax = ax.ravel()
for a, c in zip(ax, CAT):
    v = raw[c].astype(str).str.strip("'").value_counts()
    a.bar(v.index, v.values, color=BLUE); a.set_title(c); a.tick_params(axis="x", rotation=60, labelsize=7); a.set_ylabel("policies")
rep.fig(fig, "category_columns", f"Area has {raw.Area.nunique()} levels, brand {raw.VehBrand.nunique()}, region {raw.Region.nunique()}, fuel 2. The biggest brand holds {raw.VehBrand.value_counts(normalize=True).iloc[0]:.0%} of policies and the biggest region {raw.Region.value_counts(normalize=True).iloc[0]:.0%}, so some levels are thin.", "0. What we have")

# %% [markdown]
# ## 5. Quiet checks: missing values, file order, repeated rows
# **Why:** three things that quietly break a study. Missing values, a file sorted by time or place (which makes random folds optimistic), and the same customer appearing many times (which leaks answers from training into the exam).

# %%
miss = raw.isna().sum()
rep.result("missing cells", int(miss.sum()))
idq = pd.qcut(raw.IDpol.rank(method="first"), 20, labels=False)
g = raw.groupby(idq).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum"))
r, lo, hi = rate_ci(g.y, g.e)
rep.result("claim rate spread across id blocks (max minus min)", float(r.max() - r.min()))
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.errorbar(np.arange(20), r, yerr=[r - lo, hi - r], fmt="o-", color=BLUE, capsize=3); ax.axhline(freq, color=GREY, ls="--")
ax.set_xlabel("policy id, 20 equal blocks (low id to high id)"); ax.set_ylabel("claims per insured year")
rep.fig(fig, "file_order_check", f"Missing cells in the whole file: {int(miss.sum())}. Across 20 blocks of policy id the claim rate runs from {r.min():.3f} to {r.max():.3f} (overall {freq:.3f}); if the id carries a time or place trend, random splits may be too kind. I keep id out of every model.", "0. What we have")

# %%
dsz = d.groupby("sig").size()
dup_rows = int((d.sig.map(dsz) > 1).sum())
rep.result("rows whose feature values repeat in another row", dup_rows); rep.result("distinct feature combinations", int(len(dsz)))
rep.result("share of rows with repeated features %", 100 * dup_rows / len(d))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
vc = dsz.clip(upper=10).value_counts().sort_index()
ax[0].bar(vc.index.astype(str), vc.values, color=BLUE); ax[0].set_yscale("log"); ax[0].set_xlabel("rows sharing one feature combination (10 = 10 or more)"); ax[0].set_ylabel("feature combinations")
sz = d.groupby("sig").size().rename("n"); dd = d.join(sz, on="sig"); k = dd.n.clip(upper=6)
gg = dd.groupby(k).agg(y=("ClaimNb", "sum"), e=("Exposure", "sum")); rr, lo2, hi2 = rate_ci(gg.y, gg.e)
ax[1].errorbar(gg.index, rr, yerr=[rr - lo2, hi2 - rr], fmt="o-", color=RED, capsize=3); ax[1].set_xlabel("size of the group (6 = 6 or more)"); ax[1].set_ylabel("claims per insured year")
rep.fig(fig, "repeated_rows", f"{dup_rows/len(d):.0%} of rows ({dup_rows:,}) share every feature value with at least one other row, so {len(dsz):,} distinct combinations cover {len(d):,} rows. These are probably the same car and driver in successive terms. I keep each group on one side of every split, otherwise the exam would hold twins of training rows.", "0. What we have")

# %%
say(f"""**What I take into notebook 1.**
- {len(raw):,} policies, {freq:.3f} claims per insured year, {(raw.ClaimNb==0).mean():.1%} with no claim.
- {n_over:,} exposures above 1 and {len(big)} policies with 5 or more claims: capped at 1 year and 4 claims. Notebook 1 measures what the caps change.
- {dup_rows/len(d):.0%} of rows repeat another row's features, so all splits keep identical rows together.
- Several columns have ceiling codes (age 100, bonus-malus above 150).

This notebook counts all rows because it only describes the file and the only choices taken from it are the two caps. From notebook 1 on, the 20% exam part is locked away and every chart uses the other 80%.""")
print(len(rep.res), "results,", rep.count(), "figures so far")
