# %% [markdown]
# # Criteo uplift, part 0: what do we have?
#
# **The question of the whole study.** An advertiser can show an ad to a user. For which users does the ad *change* what they do? That change is called **uplift**. A user who would have visited the site anyway is a waste of an ad. A user who visits only because of the ad is the one worth paying for.
#
# **Why this data can answer it.** Criteo ran incrementality tests: a random part of the users was held back and never targeted (the **control** group), and the rest could be shown ads (the **treated** group). Because the split was random, any lasting difference in outcomes between the two groups is caused by the ad campaign. That is the one thing ordinary prediction data cannot give us.
#
# **The file.** About 14 million users, 12 anonymous numeric features (f0 to f11), a `treatment` flag (1 = treated), two outcomes (`visit` and `conversion`, both 0/1), and an `exposure` flag (1 = the user actually saw an ad).
#
# **What this notebook does.** Only looks: raw rows, types, ranges, junk codes, whether the sample matches the whole file. No models, no conclusions about uplift yet.
#
# **Sample and split, said plainly.**
# * The file is large, so `get_data.py` keeps a fixed random sample of about 1.5 million rows (seeded, the same rows every run) and counts the whole file on the way.
# * That sample is cut by a fixed random shuffle into two halves. The **development half** is used in notebooks 0 to 2 for exploring, choosing and tuning. The **exam half** stays sealed until notebook 3, which opens it exactly once. This notebook never touches it.
#
# **Words used in this study**
# * **Treated / control**: shown ads allowed / held back at random.
# * **Uplift**: the extra chance of an outcome caused by treatment, for one user or one group.
# * **ITT (intention to treat)**: comparing everyone assigned to treatment with everyone assigned to control, whether or not they saw an ad. This is what the random split protects.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from reportkit import Report, stage
from data import SMOKE, OUT, FEATS, dev, audit, full_counts
from uplift import effect
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT)
SEC = "0. What we have"
with stage("load", 600): df = dev()
print("SMOKE MODE (synthetic rows, only the code path is checked)" if SMOKE else "real Criteo sample", "|", len(df), "development rows;", "the exam half is not loaded in this notebook")

# %% [markdown]
# ## 1. Raw rows
# First look at real rows, before any summary. I look for: numbers that look like codes, columns that are almost constant, outcome columns that are not 0/1.

# %%
display(df.head(8))
display(df.dtypes.to_frame("dtype").T)

# %%
desc = df[FEATS].describe(percentiles=[.01, .5, .99]).T
desc["distinct values"] = df[FEATS].nunique()
display(desc.round(3))

# %% [markdown]
# ## 2. Audit: counts of everything that could be wrong
# Each line is a count computed on the development rows. A non-zero count in the first rows would be a data problem. The last rows tell us what kind of columns we have.

# %%
a = audit(df); display(pd.Series(a, name="count").to_frame())
rep.result("development rows", len(df)); rep.result("exposed but in control rows", a["exposed but in control"])

# %% [markdown]
# ## 3. Who is treated, and how often do outcomes happen?

# %%
g = df.groupby("treatment").agg(users=("visit", "size"), visit_rate=("visit", "mean"), conversion_rate=("conversion", "mean"), exposure_rate=("exposure", "mean"))
display(g)
share = df.treatment.mean()
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].bar(["control", "treated"], g.users, color=["#bab0ac", "#4c78a8"]); ax[0].set_title("Users per group"); ax[0].set_ylabel("users (development half)")
for i, c in enumerate(["visit_rate", "conversion_rate"]):
    ax[i + 1].bar(["control", "treated"], g[c] * 100, color=["#bab0ac", "#4c78a8"]); ax[i + 1].set_title(c.replace("_", " ") + " (%)"); ax[i + 1].set_ylabel("%")
rep.fig(fig, "groups_and_rates", f"{share:.1%} of users are treated. Visit rate is {g.visit_rate[1]:.2%} treated against {g.visit_rate[0]:.2%} control and conversion rate is {g.conversion_rate[1]:.3%} against {g.conversion_rate[0]:.3%}. Conversions are about {g.visit_rate[1] / max(g.conversion_rate[1], 1e-12):.0f} times rarer than visits, which matters for how noisy conversion results will be.", SEC)
rep.result("treated share (dev)", share); rep.result("visit rate treated (dev)", g.visit_rate[1]); rep.result("visit rate control (dev)", g.visit_rate[0])

# %% [markdown]
# ## 4. Does the sample match the whole file?
# `get_data.py` counted every row of the full file while streaming it. If my sample were skewed, its rates would drift from the full-file rates.

# %%
fc = full_counts()
if fc is None:
    print("No full-file counts here (smoke mode or file not produced). Check skipped.")
    fig, ax = plt.subplots(figsize=(6, 2)); ax.axis("off"); ax.text(.5, .5, "full-file counts not available in this run", ha="center")
    rep.fig(fig, "sample_vs_full_file", "No whole-file counts are available in this run, so the sample-versus-file check was skipped.", SEC)
else:
    tot = {int(k): v for k, v in fc["by_arm"].items()}
    full_rows = sum(v["rows"] for v in tot.values())
    full = {"treated share": tot[1]["rows"] / full_rows,
            "visit rate treated": tot[1]["visit"] / tot[1]["rows"], "visit rate control": tot[0]["visit"] / tot[0]["rows"],
            "conversion rate treated": tot[1]["conversion"] / tot[1]["rows"], "conversion rate control": tot[0]["conversion"] / tot[0]["rows"]}
    mine = {"treated share": share, "visit rate treated": g.visit_rate[1], "visit rate control": g.visit_rate[0],
            "conversion rate treated": g.conversion_rate[1], "conversion rate control": g.conversion_rate[0]}
    cmp = pd.DataFrame({"whole file": full, "my dev sample": mine}); cmp["relative gap %"] = (cmp["my dev sample"] / cmp["whole file"] - 1) * 100
    display(cmp)
    fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(cmp.index, cmp["relative gap %"], color="#4c78a8"); ax.axvline(0, color="k", lw=1); ax.set_xlabel("sample rate vs whole-file rate (relative gap, %)")
    worst = cmp["relative gap %"].abs().idxmax()
    rep.fig(fig, "sample_vs_full_file", f"The file has {fc['rows_in_file']:,} rows and my fixed sample keeps {fc['rows_kept']:,}. The largest gap between the development half and the whole file is {cmp['relative gap %'][worst]:+.1f}% on '{worst}'; conversion rates have the biggest gaps because they rest on few events.", SEC)
    rep.result("rows in whole file", fc["rows_in_file"]); rep.result("rows in kept sample", fc["rows_kept"])

# %% [markdown]
# ## 5. The features
# The 12 features are anonymous and were randomly projected by Criteo, so names and units carry no meaning. I still check how each behaves: spread, number of distinct values, and whether some are really categories in disguise.

# %%
fig, axs = plt.subplots(3, 4, figsize=(14, 7))
for ax, f in zip(axs.ravel(), FEATS):
    ax.hist(df[f], bins=60, color="#4c78a8"); ax.set_title(f"{f}  ({df[f].nunique()} distinct)", fontsize=9); ax.set_yscale("log")
few = [f for f in FEATS if df[f].nunique() < 50]
fig.tight_layout()
rep.fig(fig, "feature_histograms", f"Twelve features, counts on a log scale. {len(few)} {'feature has' if len(few) == 1 else 'features have'} fewer than 50 distinct values ({', '.join(few) if few else 'none'}) and {'behaves' if len(few) == 1 else 'behave'} like category codes; the rest are continuous.", SEC)

# %%
nu = df[FEATS].nunique()
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.bar(FEATS, nu, color="#72b7b2"); ax.set_yscale("log"); ax.set_ylabel("distinct values (log)")
rep.fig(fig, "distinct_values", f"Distinct values range from {nu.min()} ({nu.idxmin()}) to {nu.max():,} ({nu.idxmax()}). Columns with few values need quantile bins or exact values when I cut users into segments later.", SEC)

# %%
cor = df[FEATS].corr()
fig, ax = plt.subplots(figsize=(6.5, 5.5)); im = ax.imshow(cor, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(12)); ax.set_xticklabels(FEATS, rotation=60); ax.set_yticks(range(12)); ax.set_yticklabels(FEATS); ax.grid(False); plt.colorbar(im)
off = cor.where(~np.eye(12, dtype=bool)).abs(); i, j = np.unravel_index(np.nanargmax(off.to_numpy()), off.shape)
rep.fig(fig, "feature_correlation", f"Strongest pair is {FEATS[i]} and {FEATS[j]} with correlation {cor.iloc[i, j]:+.2f}; {int((off.to_numpy() > .5).sum() // 2)} pairs exceed 0.5 in size, so some features carry overlapping information.", SEC)

# %% [markdown]
# ## 6. Outcomes and exposure
# `visit` and `conversion` should be 0/1. A conversion normally follows a visit, so I check whether conversions without a visit exist. `exposure` says whether the user really saw an ad. It is decided **after** the random split, so it must never be used as a model input (it would leak the treatment). I only use it to understand how many treated users actually saw something.

# %%
combo = df.groupby(["visit", "conversion"]).size()
labels = [f"visit={v}, conversion={c}" for v, c in combo.index]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].barh(labels, combo.values, color="#4c78a8"); ax[0].set_xscale("log"); ax[0].set_xlabel("users (log)"); ax[0].set_title("Visit and conversion together")
exp = df.groupby("treatment").exposure.mean() * 100
ax[1].bar(["control", "treated"], exp, color=["#bab0ac", "#f58518"]); ax[1].set_ylabel("% who saw an ad"); ax[1].set_title("Exposure by group")
cw = a["conversion without a visit"]
rep.fig(fig, "outcomes_and_exposure", f"{cw:,} users convert without a visit ({cw / max(df.conversion.sum(), 1):.1%} of conversions). {exp[1]:.1f}% of treated users were exposed and {exp[0]:.1f}% of control users, so most assigned-treated users never saw an ad. That dilutes the plain treated-versus-control difference and I will label it as an intention-to-treat effect.", SEC)
rep.result("exposure rate treated %", exp[1])

# %% [markdown]
# ## 7. Is the file in some order?
# If the rows were sorted (by time, by user or by outcome), a plain split could hide a trend. I cut the rows into 20 blocks in file order and compare the rates.

# %%
blk = np.arange(len(df)) * 20 // len(df)
bt = df.groupby(blk).agg(treated=("treatment", "mean"), visit=("visit", "mean"), conv=("conversion", "mean"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for a_, c, t_ in zip(ax, bt.columns, ["treated share", "visit rate", "conversion rate"]):
    a_.plot(bt.index, bt[c], marker="o", color="#4c78a8"); a_.set_title(t_); a_.set_xlabel("block of rows in file order"); a_.set_ylim(0, None)
spread = (bt.visit.max() - bt.visit.min()) / bt.visit.mean()
rep.fig(fig, "file_order_check", f"Across 20 blocks in file order the visit rate moves between {bt.visit.min():.2%} and {bt.visit.max():.2%} ({spread:.0%} of its mean). With {len(df) // 20:,} rows per block and about {df.visit.mean():.1%} visits, pure chance would move it by roughly {2 * np.sqrt(df.visit.mean() * (1 - df.visit.mean()) / (len(df) // 20)) / df.visit.mean():.0%}, so the order {'looks random' if spread < 3 * 2 * np.sqrt(df.visit.mean() * (1 - df.visit.mean()) / (len(df) // 20)) / df.visit.mean() else 'carries a strong trend'}. Treated share per block runs from {bt.treated.min():.0%} to {bt.treated.max():.0%} too, so the file is sorted in chunks. The sample and the dev/exam split are random, so models see no trend from file order. No group may ever be cut by row position (see the tie rule in notebook 1).", SEC)

# %% [markdown]
# ## What I take into notebook 1
# * Outcomes are 0/1, there are no impossible codes if the audit table is clean, and `exposure` stays out of every model.
# * Treatment share, outcome rates and feature behaviour are recorded above; notebook 1 tests whether the random split really looks random.
print(rep.count(), "figures so far")
