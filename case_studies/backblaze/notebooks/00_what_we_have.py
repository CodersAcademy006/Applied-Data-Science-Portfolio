# %% [markdown]
# # Backblaze Drive Stats, part 0: what is in these files?
#
# **The question.** Backblaze runs hundreds of thousands of hard drives in its data centres and writes down, once a day, one line per drive: which model, how big, and the drive's own health counters (called **SMART** values). When a drive dies, that day's line carries a `1` in the `failure` column and the drive disappears from the files. The big question for this project is: **how long does a drive live, which drives die early, and can the health counters warn us 30 days before a death?**
#
# **Why start by looking at raw rows.** Before any chart or model I want to know what one row means, which columns are filled and which are junk. Every later choice then has a reason I can point to. I write what I notice as **Note** lines.
#
# **Words used here**
# * **Drive-day**: one drive on one day. This is one row of the file.
# * **SMART counter**: a health number the drive reports about itself, for example how many sectors it has had to re-map (SMART 5). `raw` is the drive's own count. `normalized` is the maker's 1 to 253 score built from the raw number.
# * **Weight**: because the full files hold about 90 million rows, I keep every row of every drive that failed and only 1 in 40 of the healthy drives. A kept healthy row carries weight 40 (it stands for 40 healthy drives), a failed-drive row carries weight 1. Weighted totals then match the whole fleet.
#
# **Data and licence.** Backblaze Drive Stats, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data . Free to use with credit to Backblaze. The data itself may not be resold, so this repo holds code and figures only.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import SMOKE, DATA, OUT, MAKER_COLOR, prepare, load_days, smart_columns, smart_id, maker
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 40)
rep = Report(OUT)
print("SMOKE (made-up frame, same columns)" if SMOKE else "real data", "| tables in", DATA)
info = json.loads((DATA / "columns.json").read_text())
raw = load_days()
print(raw.shape, "| quarters:", info["quarters"], "| keep 1 healthy drive in", info["keep_every"])
raw.head(6)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows tell me what a row means and whether anything is already odd.

# %%
smart_all = [c for c in info["all_columns"] if c.startswith("smart_")]
print(f"the daily files have {len(info['all_columns'])} columns: {len(info['all_columns']) - len(smart_all)} descriptive ones and {len(smart_all)} SMART columns")
print("descriptive columns:", [c for c in info["all_columns"] if not c.startswith("smart_")])
print(f"SMART columns that are completely empty in every row I kept: {len(info['empty_in_kept_rows'])} -> {info['empty_in_kept_rows'][:8]}")
raw.dtypes.value_counts().to_frame("how many columns").T

# %%
raw.sample(10, random_state=1).sort_values("date").iloc[:, :14]

# %% [markdown]
# **Note 1.** One row is one drive on one day. The `failure` column is 0 on every day except the last day of a drive that died. `weight` is the weight described above.
#
# **Note 2.** I expect many SMART columns to be empty for whole families of drives, because each maker reports its own set of counters. I count this properly by maker in notebook 01.
#
# **Note 3.** The files are very wide (hundreds of columns) and very long. A 30-day-ahead question needs several months of days, so the pipeline kept two quarters.

# %% [markdown]
# ## 2. How the sample was built, and why weights matter
# **Why check:** if I forget the weights, failed drives look 40 times too common. I show both views side by side.

# %%
kind = np.where(raw.weight == 1, "rows of drives that failed (weight 1)", f"rows of sampled healthy drives (weight {int(raw.weight.max())})")
g = pd.DataFrame({"kind": kind, "w": raw.weight}).groupby("kind").agg(rows=("w", "size"), weighted=("w", "sum"))
share = g / g.sum()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
for a_, col, t in zip(ax, ["rows", "weighted"], ["rows I kept", "after weights (the real fleet)"]):
    a_.barh(share.index, share[col] * 100, color=["#c0392b" if "failed" in k else "#4c78a8" for k in share.index]); a_.set_title(t); a_.set_xlabel("% of drive-days")
    for i, v in enumerate(share[col] * 100): a_.text(v + 1, i, f"{v:.1f}%", va="center")
    a_.set_xlim(0, 118)
ax[1].set_yticklabels([])
rep.fig(fig, "weights_before_after", f"Rows of drives that failed are {100*share.loc[share.index[share.index.str.contains('failed')][0], 'rows']:.1f}% of the rows I kept but only {100*share.loc[share.index[share.index.str.contains('failed')][0], 'weighted']:.2f}% of the weighted fleet. Every statistic that mixes the two kinds of rows has to use the weights.", "0. First look at the raw files")

# %% [markdown]
# ## 3. The fleet over time
# **Why:** if the number of drives jumps or the files have gaps, the exposure calculations later would be wrong.

# %%
per_day = raw.groupby("date").agg(fleet=("weight", "sum"), failures=("failure", "sum"), rows=("weight", "size"))
gaps = per_day.index.to_series().diff().dt.days.dropna()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(per_day.index, per_day.fleet / 1000, color="#4c78a8"); ax[0].set_ylabel("estimated drives reporting (thousands)"); ax[0].set_title("Fleet size per day (weighted)")
ax[1].bar(per_day.index, per_day.failures, width=1, color="#c0392b"); ax[1].set_ylabel("drives that failed that day"); ax[1].set_title("Failures per day (exact count)")
for a_ in ax: a_.tick_params(axis="x", rotation=30)
rep.fig(fig, "fleet_and_failures_per_day", f"The estimated fleet stays between {per_day.fleet.min():,.0f} and {per_day.fleet.max():,.0f} drives over {len(per_day)} days ({'no missing days' if gaps.max() <= 1 else f'largest gap {int(gaps.max())} days'}). {int(per_day.failures.sum()):,} failures were counted, on average {per_day.failures.mean():.1f} a day and at most {int(per_day.failures.max())} on {per_day.failures.idxmax().date()}.", "0. First look at the raw files")

# %% [markdown]
# **Note 4.** Exposure (drive-days) is later computed from the days each drive is actually seen. A gap in the files would show as a dip in the left chart above, which is why I look at it first.

# %%
T, days, lab, log = prepare()
print("cleaning log:", log)
mod = T.groupby(["model", "maker"]).agg(drives=("serial_number", "size"), failed=("event", "sum")).reset_index().sort_values("drives", ascending=False)
top = mod.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top.model, top.drives, color=[MAKER_COLOR[m] for m in top.maker]); ax.set_xlabel("drives in the fleet (all drives, pass 1)")
ax.set_title("The 15 biggest drive models")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=m) for m, c in MAKER_COLOR.items() if m in set(top.maker)], loc="lower right")
big = mod.drives.head(15).sum() / mod.drives.sum()
rep.fig(fig, "models_biggest", f"The fleet holds {len(mod)} models from {mod.maker.nunique()} makers. The 15 largest models are {100*big:.0f}% of all {len(T):,} drives; the largest, {mod.model.iloc[0]}, has {mod.drives.iloc[0]:,}. {int((mod.drives < .01 * mod.drives.sum()).sum())} of the {len(mod)} models hold under 1% of the fleet each; small fleets give shaky failure rates, which matters later.", "0. First look at the raw files")

# %%
cap = T.cap_tb.value_counts().sort_index()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].bar(cap.index.astype(int).astype(str), cap.values, color="#4c78a8"); ax[0].set_xlabel("capacity (TB)"); ax[0].set_ylabel("drives"); ax[0].set_title("Capacity per drive")
ms = mod.groupby("maker").drives.sum().sort_values()
ax[1].barh(ms.index, ms.values, color=[MAKER_COLOR[m] for m in ms.index]); ax[1].set_title("Drives per maker"); ax[1].set_xlabel("drives")
junk = int(dict(log).get("capacity_bytes <= 0 (junk code -1)", 0))
rep.fig(fig, "capacity_and_maker", f"{cap.idxmax():.0f} TB is the most common size ({100*cap.max()/cap.sum():.0f}% of drives); capacities run from {cap.index.min():.0f} to {cap.index.max():.0f} TB. {ms.index[-1]} supplies {100*ms.iloc[-1]/ms.sum():.0f}% of drives. {junk:,} kept rows had a junk capacity code (zero or -1) and were removed.", "0. First look at the raw files")

# %% [markdown]
# ## 4. Junk codes and odd values
# **Why:** counters like SMART 1 and 7 are 48-bit numbers the maker packs in strange ways, so huge values are expected. I look at which ones.

# %%
sm = [c for c in smart_columns(raw) if c.endswith("_raw")]
desc = raw[sm].describe(percentiles=[.5, .99]).T[["count", "50%", "99%", "max"]]
desc["share empty"] = 1 - desc["count"] / len(raw)
desc["negative values"] = (raw[sm] < 0).sum()
desc["above 2^31"] = (raw[sm] > 2**31).sum()
print("exact duplicate drive-day lines dropped while reading:", info.get("duplicate_lines_dropped"))
desc.sort_values("share empty").round(3)

# %%
big_cols = desc[desc["above 2^31"] > 0].index.tolist()
fig, ax = plt.subplots(figsize=(9, 3.6))
sh = (1 - desc["share empty"]).sort_values(ascending=False)
ax.bar(range(len(sh)), sh.values * 100, color=["#4c78a8" if s > .5 else "#bbb" for s in sh.values]); ax.set_xticks(range(len(sh))); ax.set_xticklabels([smart_id(c) for c in sh.index], rotation=90, fontsize=7)
ax.set_xlabel("SMART attribute number"); ax.set_ylabel("% of kept rows filled"); ax.set_title("How filled is each raw SMART column?")
rep.fig(fig, "smart_filled_share", f"Of {len(sm)} raw SMART columns that exist in the kept rows, {int((sh>.9).sum())} are filled in over 90% of rows and {int((sh<.5).sum())} in under half. {len(info['empty_in_kept_rows'])} more columns (raw and normalized versions together) were empty everywhere and were dropped. {len(big_cols)} columns hold values above 2^31 (packed counters).", "0. First look at the raw files")

# %% [markdown]
# **Note 5.** The bar chart above says how many columns are filled. Whether the warning-sign counters I care about (5, 187, 188, 197, 198) are filled for every maker is checked by maker in notebook 01.
#
# **Note 6.** I judge "empty" from the kept rows, which include every failed drive and a 1-in-40 sample of the healthy ones. A column empty in all of them is empty for practical purposes.

# %% [markdown]
# ## 5. What does the life of one drive look like?
# **Why:** before I define "warning sign" I want to see the counters of a few real failing drives. I pick the drives at random (seed 7), so I cannot cherry-pick pretty examples.

# %%
rng = np.random.default_rng(7)
fails = days[days.failure == 1].serial_number.unique()
pick = rng.choice(fails, size=min(4, len(fails)), replace=False)
show = [c for c in ("smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw") if c in days]
fig, ax = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.3), sharey=True)
ax = np.atleast_1d(ax); warned = 0
for a_, s in zip(ax, pick):
    d = days[days.serial_number == s].sort_values("date"); x = (d.date - d.date.max()).dt.days
    got = False
    for c in show:
        a_.plot(x, np.log1p(d[c].fillna(0)), label=f"SMART {smart_id(c)}", lw=1.6); got |= bool((d[c].fillna(0) > 0).any())
    warned += got
    a_.set_title(f"{d.model.iloc[0][:16]}", fontsize=9); a_.set_xlabel("days before failure")
ax[0].set_ylabel("log(1 + counter)"); ax[0].legend(fontsize=7)
rep.fig(fig, "four_failed_drives", f"Four failing drives picked at random: {warned} of {len(pick)} show a warning counter above zero before they died" + (", so for these examples the counters do not warn every time." if warned < len(pick) else ", so for these examples a counter rule would have fired. Four drives are only an impression; the share over all failed drives is measured in notebook 01."), "0. First look at the raw files")

# %%
healthy_ids = days[days.weight > 1].serial_number.unique()
hp = rng.choice(healthy_ids, size=min(4, len(healthy_ids)), replace=False)
fig, ax = plt.subplots(1, len(hp), figsize=(3.6 * len(hp), 3.3), sharey=True); ax = np.atleast_1d(ax); nz = 0
for a_, s in zip(ax, hp):
    d = days[days.serial_number == s].sort_values("date")
    got = False
    for c in show:
        a_.plot(d.date, np.log1p(d[c].fillna(0)), lw=1.6); got |= bool((d[c].fillna(0) > 0).any())
    nz += got; a_.set_title(f"{d.model.iloc[0][:16]}", fontsize=9); a_.tick_params(axis="x", rotation=45)
ax[0].set_ylabel("log(1 + counter)")
fl = days[days.weight > 1]
anyc = (fl[show].fillna(0) > 0).any(axis=1)
rep.fig(fig, "four_healthy_drives", f"Four healthy drives at random: {nz} of {len(hp)} ever show a counter above zero. Across all sampled healthy drive-days {100*np.average(anyc, weights=fl.weight):.1f}% (weighted) have at least one of these counters above zero. The yearly failure rate is only a few percent, so this share decides how many false alarms a counter rule makes.", "0. First look at the raw files")

# %% [markdown]
# **Note 7.** A rule such as "any of these counters is above zero" can only be judged by counting how often it rings for drives that are fine, and how many failures it misses. I measure both in notebook 02.
#
# ## What I take into notebook 01
# * Build **one row per drive** (first day, last day, failed or still running) because a failure happens once per drive.
# * Use **power-on hours** (SMART 9) as the drive's age, because the quarter only shows a slice of each drive's life.
# * Treat the weights as part of the data in every count.

# %%
print("figures:", rep.count()); rep.result("fleet drives (pass 1)", int(len(T))); rep.result("failed drives (pass 1)", int(T.event.sum())); rep.result("rows kept (driveday)", int(len(raw)))
