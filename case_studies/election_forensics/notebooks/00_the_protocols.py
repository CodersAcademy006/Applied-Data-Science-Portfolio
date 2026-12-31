# %% [markdown]
# # Russian 2018 presidential election, part 0: what is on the table
#
# Every polling station fills in a **protocol**: how many voters are on its roll, how many ballot papers it got, gave out and
# found in the boxes, and how many votes each candidate has. This file has one protocol per row.
# Source: OpenML data id 43661 (licence listed there as GPL 2). The description credits the raw numbers to Sergey Shpilkin.
# The numbers themselves come from the Central Election Commission's public site.
#
# This study asks one thing: **when a standard "something is odd" check fires, how often would it also fire on an election that is honest by construction?**
# Nothing here says who did what at any place. Region and station names are hidden in every output.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from lib import raw, load, clean, region_check, CANDS
rep = Report(PROJ)
S = "0. What is on the table"
d0 = raw()
print(d0.shape)
show = d0.head(8).copy()
for c in ["region_name", "tik_name", "uik_name"]:
    show[c] = "hidden"
show.T

# %% [markdown]
# Column meanings: `registered_voters` is the roll; `received_ballots` the papers delivered; `early_voting_ballots`, `onsite_ballots`,
# `offsite_ballots` the papers handed out early, in the station and away from it; `unused_ballots` the ones cancelled;
# `found_offsite_ballots`, `found_onsite_ballots` what was in the portable and fixed boxes; `invalid_ballots` and `valid_ballots` the result of counting;
# `lost_ballots`, `unaccounted_ballots` bookkeeping gaps; then one column per candidate.

# %%
d0.dtypes.astype(str).to_frame("type").assign(missing=d0.isna().sum(), distinct=d0.nunique())

# %%
tot = d0[CANDS].sum().sort_values(ascending=False)
valid = d0.valid_ballots.sum()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(tot.index, tot / valid * 100, color="#4a6f8a"); ax.invert_yaxis(); ax.set_xlabel("share of valid votes, %")
for i, v in enumerate(tot / valid * 100): ax.text(v, i, f" {v:.1f}%", va="center", fontsize=8)
ax.margins(x=.12)
rep.fig(fig, "candidate_totals", f"The leading candidate has {tot.iloc[0]/valid:.1%} of valid votes, the next one {tot.iloc[1]/valid:.1%}. All checks below look at the leader only.", S)
rep.result("stations in file", int(len(d0))); rep.result("leader share of valid votes", float(tot.iloc[0] / valid))

# %%
num = d0.select_dtypes("number")
s = num.sum().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(s.index, s.values / 1e6, color="#4a6f8a"); ax.invert_yaxis(); ax.set_xscale("symlog", linthresh=.1); ax.set_xlabel("total across stations, millions (log scale)")
rep.fig(fig, "column_totals", f"Column totals run from {s.min():,.0f} to {s.max():,.0f}; {int((num == 0).all().sum())} columns are zero everywhere, and the bookkeeping columns are tiny next to the vote columns.", S)

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
x = d0.registered_voters
ax.hist(x, bins=np.arange(0, 4101, 50), color="#4a6f8a"); ax.set_xlabel("registered voters per station (cut at 4,100)"); ax.set_ylabel("stations")
rep.fig(fig, "roll_size", f"The typical station has {x.median():,.0f} voters on the roll; {(x < 200).mean():.0%} have fewer than 200 and {(x > 2500).mean():.0%} more than 2,500. Small stations matter later because small numbers make round percentages by chance.", S)

# %% [markdown]
# ## A problem with the file
# Every Cyrillic letter is gone from the region and commission names (the downloaded file and its checksum agree, so this is how it was uploaded).
# What is left is mostly blank space and digits. Commissions are numbered 1, 2, 3, ... inside each region, so I rebuild the regions
# from the places where the numbering starts again (voting abroad appears twice in the file and is joined into one).
# Then I check the result: `region_totals.csv` holds the published votes for every region, and a rebuilt block is right
# if its eight candidate totals land on one of those rows.

# %%
names = d0.region_name.value_counts()
w = load()
reg = w.groupby("g").size().sort_values(ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
chk = region_check(d0)
axs[0].hist(chk["diff"] * 100, bins=np.arange(0, 1.51, .05), color="#c0504d"); axs[0].set_yscale("log"); axs[0].set_xlabel("vote totals off from the closest published region, % of votes"); axs[0].set_ylabel("rebuilt regions (log)")
axs[1].bar(range(len(reg)), reg.values, color="#4a6f8a"); axs[1].set_xlabel("rebuilt region (sorted by size)"); axs[1].set_ylabel("stations")
rep.fig(fig, "names_and_regions", f"The file keeps only {len(names)} distinct region names, one of them on {names.iloc[0] / len(d0):.0%} of rows. Rebuilding from commission numbers gives {len(reg)} regions of {reg.min():,} to {reg.max():,} stations (median {reg.median():,.0f}). Each lands on its own published region: {(chk['diff'] == 0).sum()} match all eight vote totals exactly and the rest are off by at most {chk['diff'].max():.1%} of votes, while the second closest region is at least {chk['next'].min():.0%} away.", S)
assert len(chk) == chk.match.nunique() == 87 and chk["diff"].max() < .02
rep.result("regions matching published totals exactly", int((chk["diff"] == 0).sum())); rep.result("largest region total mismatch", float(chk["diff"].max()))
rep.result("distinct region names left in file", int(len(names))); rep.result("regions", int(len(reg)))

# %%
tik = w.groupby("tik").size()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(tik.clip(upper=120), bins=40, color="#4a6f8a"); ax.set_xlabel("stations per local commission (cut at 120)"); ax.set_ylabel("local commissions")
rep.fig(fig, "local_commissions", f"Stations are grouped under {len(tik):,} local commissions, typically {tik.median():.0f} stations each. The most realistic simulated world below uses this level.", S)

# %%
parts = d0[["early_voting_ballots", "onsite_ballots", "offsite_ballots"]].sum()
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.barh(["early", "in the station", "away from the station"], parts.values / 1e6, color="#4a6f8a"); ax.invert_yaxis(); ax.set_xlabel("ballot papers handed out, millions")
rep.fig(fig, "how_ballots_were_given", f"{parts.iloc[1]/parts.sum():.1%} of ballot papers were handed out inside the station, {parts.iloc[2]/parts.sum():.1%} away from it and {parts.iloc[0]/parts.sum():.2%} early.", S)

# %%
found = d0.found_offsite_ballots + d0.found_onsite_ballots
gap = found - (d0.valid_ballots + d0.invalid_ballots)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
vals = [int((gap == 0).sum()), int((gap > 0).sum()), int((gap < 0).sum())]
ax.bar(["boxes = counted", "boxes > counted", "boxes < counted"], vals, color=["#4a6f8a", "#c0504d", "#c0504d"]); ax.set_yscale("log"); ax.set_ylim(.5, len(d0) * 4); ax.set_ylabel("stations (log)")
for i, v in enumerate(vals): ax.text(i, max(v, 1), f"{v:,}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "box_accounting", f"Papers found in the boxes equal valid plus invalid in {(gap == 0).mean():.2%} of stations, so the protocols are internally consistent almost everywhere.", S)

# %%
d, log = clean(d0)
for col, name, label, note in [("turnout", "turnout_stations", "turnout, % of roll", "turnout"), ("share", "share_stations", "leader share, % of ballots", "leader share")]:
    x = d[col] * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(x, bins=np.arange(0, 100.5, .5), color="#4a6f8a"); ax.set_xlabel(label); ax.set_ylabel("stations")
    rep.fig(fig, name, f"Station {note}: median {x.median():.1f}%, middle half {x.quantile(.25):.1f}% to {x.quantile(.75):.1f}%, and {(x >= 99.5).mean():.1%} of stations at 99.5% or more. The long right side is what the usual plots point at.", S)

# %%
m = w.groupby("g").agg(t=("turnout", "median"), s=("share", "median"), n=("share", "size"), exam=("exam", "first"))
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.scatter(m.t * 100, m.s * 100, s=m.n / 8, c=np.where(m.exam, "#c0504d", "#4a6f8a"), alpha=.7)
ax.set_xlabel("median station turnout in region, %"); ax.set_ylabel("median leader share in region, %")
rep.fig(fig, "regions_medians", f"Regions differ a lot: median turnout runs from {m.t.min():.0%} to {m.t.max():.0%} and median share from {m.s.min():.0%} to {m.s.max():.0%}. Red dots are the {int(m.exam.sum())} regions sealed for the final exam.", S)
rep.result("exam regions", int(m.exam.sum())); rep.result("exam stations", int(w.exam.sum()))
