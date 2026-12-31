# %% [markdown]
# # Household power, part 0: reading the meter and counting its gaps
#
# **The question.** A family home near Paris has one electricity meter that wrote down a reading every minute for almost four years (16 Dec 2006 to 26 Nov 2010). Can we forecast how much electricity the home uses tomorrow, and the days after, well enough to beat a simple rule such as "tomorrow looks like the same weekday last week"?
#
# **Why start with the meter.** A forecast is only as honest as the numbers it learns from. This file marks every failed reading with a question mark, and the question marks come in long stretches. If I fill them with zeros the home looks like it used no power for days. If I fill them with guesses, the forecast learns my guesses. So this notebook only looks: what each column means, how often the meter went blank, and which rule I will use for blank stretches before any model sees the data.
#
# **Words used here**
# * **kW (kilowatt)**: how much power the home draws at one moment. A kettle is about 2 kW.
# * **kWh (kilowatt-hour)**: energy. 1 kW for one hour is 1 kWh. A day's total is what a bill counts.
# * **Reading**: one row of the file, one minute.
# * **Sub-meter**: three smaller meters inside the home: kitchen (1), laundry room (2), and water heater plus air conditioner (3). They are in watt-hours per minute. The rest of the home is whatever the total has left over.
# * **NaN**: "no number here". A question mark in the file becomes NaN, never zero.
#
# I write what I notice as **Note** lines. They are copied into `NOTES.md`.

# %%
import sys, pathlib, warnings, os, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import (SMOKE, DATA, OUT_DIR, load_hourly, load_outages, load_minutes, daily_frame, DAY_MIN_COVER, HOUR_MIN_COVER)
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT_DIR)
print("smoke run" if SMOKE else "full run", "| minute table:", "every 100th row" if SMOKE else "every row")
minutes, hourly, out = load_minutes(), load_hourly(), load_outages()
facts = json.loads((DATA / "file_facts.json").read_text())
daily = daily_frame(hourly)
print(facts)

# %% [markdown]
# ## 1. The first lines of the raw text file
# **Why:** before any table, I want to see what is literally written. The `?` is how this file says "the meter wrote nothing".

# %%
print((DATA / "raw_examples.txt").read_text())

# %% [markdown]
# **Note 1.** Every row is one minute: a date, a time, and seven numbers. Dates are day/month/year without leading zeros (`14/1/2007`).
#
# **Note 2.** A failed minute has a `?` in every field. The next cell checks whether that is always so.

# %%
cols = ["gap", "grp", "volt", "gint", "sm1", "sm2", "sm3"]
units = pd.DataFrame({"meaning": ["total active power", "total reactive power (power that swings back and forth and does no work)", "mains voltage", "current",
                                  "kitchen (dishwasher, oven, microwave)", "laundry room (washer, dryer, fridge, light)", "water heater and air conditioner"],
                      "unit": ["kW", "kW", "volt", "ampere", "Wh per minute", "Wh per minute", "Wh per minute"]}, index=cols)
units.join(minutes[cols].agg(["min", "median", "max"]).T.round(3)).join(minutes[cols].isna().sum().rename("blank in table"))

# %%
all_blank = int(minutes[cols].isna().all(axis=1).sum()); any_blank = int(minutes[cols].isna().any(axis=1).sum())
verdict("Check: a blank minute is blank in all seven columns", all_blank == any_blank,
        f"{all_blank:,} rows have all seven values blank and {any_blank:,} rows have at least one blank, in the minute table I loaded ({len(minutes):,} rows). The file as a whole has {facts['question_mark_rows']:,} blank rows out of {facts['rows']:,} ({100*facts['question_mark_rows']/facts['rows']:.2f}%).")
rep.result("rows in file", facts["rows"]); rep.result("blank (?) rows", facts["question_mark_rows"])
rep.result("blank rows (%)", round(100 * facts["question_mark_rows"] / facts["rows"], 3))
rep.result("duplicate timestamps", facts["duplicate_timestamps"])

# %% [markdown]
# **Note 3.** The file has no duplicate timestamps and the clock never steps backwards, so each minute appears at most once. A later cell counts minutes with no row at all; if that count is zero, every missing minute is a row full of question marks and "missing" always means "the meter wrote a blank".

# %% [markdown]
# ## 2. One real week, minute by minute
# **Why:** I want to see how spiky the raw signal is before I average it. If it jumps up and down every few minutes, a forecast of each minute is hopeless and I should forecast hours or days.

# %%
wk = minutes[(minutes.dt >= "2007-03-05") & (minutes.dt < "2007-03-12")]
fig, ax = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True)
ax[0].plot(wk.dt, wk.gap, lw=.6, marker="." if SMOKE else None, ms=3); ax[0].set_ylabel("total power (kW)")
for c, lab in zip(["sm1", "sm2", "sm3"], ["kitchen", "laundry room", "water heater + air conditioner"]):
    ax[1].plot(wk.dt, wk[c], lw=.6, label=lab, marker="." if SMOKE else None, ms=3)
ax[1].set_ylabel("sub-meter (Wh per minute)"); ax[1].legend(ncol=3, fontsize=8); ax[0].set_title("Monday 5 to Sunday 11 March 2007")
rep.fig(fig, "one_week_minutes", f"Within this week the minute readings range from {wk.gap.min():.2f} kW to {wk.gap.max():.2f} kW (median {wk.gap.median():.2f} kW). The big jumps come from appliances switching on, which no calendar can predict, so I forecast energy per day and per hour.", "0. What the meter wrote")

# %% [markdown]
# **Note 4.** Minute readings jump by several kW within minutes. A forecast at that resolution would mostly guess random switching. Hours and days smooth the jumps and still answer a useful question: how much energy will the home need.

# %% [markdown]
# ## 3. Are the numbers physically believable?
# **Why:** impossible values would be junk codes hiding in the data. Three checks: zero power, voltage range, and a physics rule. Apparent power in kVA is voltage times current divided by 1,000. It also equals the square root of (real power squared + reactive power squared), because the two kinds of power add at a right angle. The file gives all of these, so the two ways of getting kVA must agree.

# %%
m = minutes.dropna(subset=["gap"]).copy()
m["kva_vi"] = m.volt * m.gint / 1000
m["kva_pq"] = np.sqrt(m.gap ** 2 + m.grp ** 2)
m["ratio"] = m.kva_pq / m.kva_vi
step = float(np.diff(np.sort(m.gint.unique())).min())
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].hist(m.gap, bins=80, color="#4c78a8"); ax[0].set_yscale("log"); ax[0].set_xlabel("total power (kW)"); ax[0].set_ylabel("minutes (log scale)")
ax[1].hist(m.volt, bins=80, color="#f58518"); ax[1].set_xlabel("voltage (V)")
ax[2].hist(m.ratio.replace([np.inf], np.nan).dropna().clip(.5, 1.5), bins=80, color="#54a24b"); ax[2].set_xlabel("kVA from kW and reactive power, divided by kVA from volts x amps (1 = agree)")
near = float(((m.ratio - 1).abs() < .05).mean() * 100); over = float((m.gap > m.kva_vi).mean() * 100); zero = int((m.gap == 0).sum())
rep.fig(fig, "sanity_distributions", f"Power has a long tail (median {m.gap.median():.2f} kW, 99th percentile {m.gap.quantile(.99):.2f} kW, maximum {m.gap.max():.2f} kW). Voltage stays between {m.volt.min():.0f} and {m.volt.max():.0f} V. The two ways of computing apparent power agree (median ratio {m.ratio.median():.3f}, {near:.0f}% of minutes within 5%). Current is stored in steps of {step:.1f} A, which is why {over:.0f}% of minutes show kW slightly above volts x amps.", "0. What the meter wrote")
rep.result("minutes with zero power in the whole file", int(hourly.n_zero_gap.sum()))

# %% [markdown]
# **Note 5.** A home with a running fridge never draws exactly 0 kW, so a zero reading would be a hidden junk code. The next cell counts zeros over the whole file.
#
# **Note 6.** Voltage looks like a normal mains supply around 230 V, and the two apparent-power calculations agree, so the columns are consistent with each other. Current is only stored in coarse steps, so some minutes show kW a little above volts x amps. That is a rounding effect of the stored current, and I leave those values alone.

# %%
print("rows with no timestamp gap (minutes with no row at all):", int((out.kind == "no_row").sum()), "stretches")
print("zero-power minutes in the whole file:", int(hourly.n_zero_gap.sum()))
print("largest single-minute power in the whole file (kW):", round(float(hourly.gap_max.max()), 2))

# %% [markdown]
# ## 4. Do the sub-meters fit inside the total?
# **Why:** the three sub-meters are part of the home's use, so their sum can never be larger than the total. If it is, one of the two is in the wrong unit. I check on hours where all 60 minutes have readings.

# %%
full = hourly[hourly.n_obs == 60]
tot = full.gap_sum / 60; sub = (full.sm1_sum + full.sm2_sum + full.sm3_sum) / 1000
over_h = float((sub > tot).mean() * 100)
fig, ax = plt.subplots(figsize=(5.2, 5))
samp = full.sample(min(4000, len(full)), random_state=1)
ax.scatter(tot[samp.index], sub[samp.index], s=4, alpha=.3); lim = float(tot.max())
ax.plot([0, lim], [0, lim], color="k", lw=1); ax.set_xlabel("total energy in the hour (kWh)"); ax.set_ylabel("three sub-meters added up (kWh)")
rep.fig(fig, "submeters_vs_total", f"On {len(full):,} fully measured hours the three sub-meters add up to {100*sub.sum()/tot.sum():.0f}% of the total energy, and only {over_h:.2f}% of hours put the sub-meters above the total. The rest ({100*(1-sub.sum()/tot.sum()):.0f}%) is everything the three sub-meters do not watch.", "0. What the meter wrote")
rep.result("share of energy on the three sub-meters (%)", round(float(100 * sub.sum() / tot.sum()), 1))

# %% [markdown]
# **Note 7.** The units line up: sub-meters in watt-hours per minute, total in kW, and the three sub-meters never exceed the total. The energy they do not watch is large enough to count as a fourth category, "other", which I use in part 1.

# %% [markdown]
# ## 5. The question marks
# **Why this is the main risk:** blank minutes are not scattered evenly. If they come in long blocks, whole days can have no data, and a day's total cannot be trusted. I count the stretches first, then decide what counts as a measured hour and a measured day.

# %%
q = out[out.kind == "question_marks"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(q.minutes, bins=np.logspace(0, np.log10(q.minutes.max() + 1), 30), color="#c0504d"); ax[0].set_xscale("log")
ax[0].set_xlabel("length of one blank stretch (minutes, log scale)"); ax[0].set_ylabel("number of stretches")
ax[1].scatter(q.start, q.minutes / 60, s=18, color="#c0504d"); ax[1].set_yscale("log"); ax[1].set_ylabel("stretch length (hours, log scale)"); ax[1].set_title("When each blank stretch started"); ax[1].xaxis.set_major_locator(plt.matplotlib.dates.YearLocator()); ax[1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
big = q[q.minutes >= 1440]
rep.fig(fig, "blank_stretches", f"The file has {len(q)} blank stretches. The median one lasts {q.minutes.median():.0f} minute(s), but {len(big)} last a day or more and the longest runs {q.minutes.max():,} minutes ({q.minutes.max()/1440:.1f} days). Those {len(big)} long stretches hold {100*big.minutes.sum()/q.minutes.sum():.0f}% of all blank minutes.", "0. What the meter wrote")
rep.result("blank stretches", int(len(q))); rep.result("stretches of a day or longer", int(len(big))); rep.result("longest blank stretch (days)", round(float(q.minutes.max() / 1440), 1))

# %%
exp = hourly.groupby(hourly.index.to_period("M")).agg(obs=("n_obs", "sum"), hrs=("n_obs", "size"))
lost = 100 * (1 - exp.obs / (exp.hrs * 60))
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.bar(lost.index.astype(str), lost.values, color="#c0504d"); ax.set_ylabel("% of the month's minutes blank"); ax.set_title("Blank minutes by month")
plt.setp(ax.get_xticklabels(), rotation=70, ha="right", fontsize=7); ax.set_xticks(ax.get_xticks()[::3])
rep.fig(fig, "blank_by_month", f"Overall {100*facts['question_mark_rows']/facts['rows']:.2f}% of minutes are blank, but the share jumps by month: {lost.idxmax()} loses {lost.max():.0f}% of its minutes and {int((lost == 0).sum())} of {len(lost)} months lose none. A single average hides this.", "0. What the meter wrote")

# %% [markdown]
# **Note 8.** Blank minutes are a small share of the file overall, which sounds harmless. The charts above show they sit in a few long stretches, so some whole days are mostly blank.

# %% [markdown]
# ## 6. Deciding what counts as a measured hour and day
# **Why:** a day with 3 hours of readings has no honest total. I pick a rule and show how many days survive each choice.
# * An **hour** is measured when at least 45 of its 60 minutes have a reading. Its value is the average power on the minutes that exist.
# * A **day** is measured when at least 90% of its 1,440 minutes have a reading. Its value is the average power on the existing minutes times 24 hours.
# * Everything below those lines is NaN. I never put zero there and I never interpolate to create training rows.

# %%
thr = np.arange(0.3, 1.0001, 0.05)
kept = [(daily.coverage >= t).sum() for t in thr]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(thr * 100, kept, marker="o"); ax[0].axvline(DAY_MIN_COVER * 100, color="k", ls="--"); ax[0].set_xlabel("minimum % of the day's minutes that must have a reading"); ax[0].set_ylabel("days kept")
ax[1].hist(hourly.n_obs, bins=np.arange(-.5, 61.5, 1), color="#4c78a8"); ax[1].set_yscale("log"); ax[1].axvline(60 * HOUR_MIN_COVER, color="k", ls="--"); ax[1].set_xlabel("readings in the hour (of 60)"); ax[1].set_ylabel("hours (log scale)")
kd, nd = int((daily.coverage >= DAY_MIN_COVER).sum()), len(daily)
nh_ok, nh_part = int((hourly.n_obs >= 45).sum()), int(((hourly.n_obs > 0) & (hourly.n_obs < 45)).sum())
rep.fig(fig, "coverage_rules", f"With the 90% rule {kd:,} of {nd:,} days are measured ({nd-kd} are unknown). Moving the line from 70% to 90% changes the count by {kept[8]-kept[12]} days, and a strict 100% rule would drop {kept[12]-kept[-1]} more days. In the hourly table {nh_ok:,} hours are measured and {nh_part} are partly measured and dropped.", "0. What the meter wrote")
rep.result("measured days", kd); rep.result("days in the series", nd); rep.result("unknown days (NaN)", nd - kd)

# %% [markdown]
# **Note 9.** The first day (16 Dec 2006) starts at 17:24 and the last (26 Nov 2010) ends at 21:02, so both fall under the 90% rule automatically. The rule leaves a few dozen days as NaN (the exact count is in the figure above and in results.json).
#
# ## What I take into part 1
# 1. Forecast target: daily energy in kWh, plus an hourly view for time-of-day questions.
# 2. Blank stretches stay NaN. Models that cannot handle NaN get a fill that is fitted inside the training part of each fold. Simple rules carry the last known value forward, which only looks backwards in time.
# 3. Blank days may not be random (they clump in a few months), so part 1 tests whether missingness lines up with the season.

# %%
print("figures so far:", rep.count())
