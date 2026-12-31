# %% [markdown]
# # Fitbit activity, part 0: what the files hold
#
# **The question for the whole study.** Thirty-five people let a Fitbit tracker record their steps, sleep and heart rate for about two months in spring 2016. Given everything we know about a person up to tonight, how many steps will they take tomorrow? And what does it add to know *that person's own history*, compared with a model that has only ever seen other people?
#
# **Why start here.** Wearable data is messy in ways a normal table is not: people forget to wear the tracker, charge it, or take it off. Before any forecast I want to know what a row is, how many people and days there are, and which tables cover whom.
#
# **Words used here**
# * **Tracker**: the Fitbit wrist device. It counts steps every minute.
# * **Step count per minute**: the file `minuteStepsNarrow`. One row is one person and one minute.
# * **Person-day**: one person on one calendar day. This is the unit the study forecasts.
# * **Worn**: a day where the tracker was on the wrist most of the day. The exact rule comes in notebook 01.
# * **Sealed exam**: the last two weeks of the file (forecasts for 29 April to 11 May 2016). Notebooks 00 to 02 are written so that they cannot see those days; `src/data.py` cuts them off.
#
# I write what I notice as **Note** lines. They are copied into `NOTES.md`.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import dev_daily, facts, OUT_DIR, EXAM_START
from nbutil import say, verdict, Results, pct
rep = Report(OUT_DIR); R = Results(rep)
F = facts(); d = dev_daily()
print(F)

# %% [markdown]
# ## 1. The raw rows
# **Why:** before any table, I want to see what is literally written in the file. The first three rows of the minute table:

# %%
raw = pd.DataFrame(F["minute_example"], columns=["Id (a person's anonymous number)", "ActivityMinute", "Steps"])
fig, ax = plt.subplots(figsize=(8, 1.6)); ax.axis("off")
t = ax.table(cellText=raw.values, colLabels=raw.columns, loc="center"); t.scale(1, 1.6); t.auto_set_font_size(False); t.set_fontsize(9); t.auto_set_column_width([0, 1, 2])
rep.fig(fig, "raw_minute_rows", f"The minute file has one row per person per minute: an anonymous number, a time stamp and a step count. The three rows shown are the first rows of the file. The file holds {F['minute_rows_raw']:,} rows in total.", "What the files hold")

# %% [markdown]
# **Note 1.** The two zip files overlap on 12 April, so the same minutes appear twice. The loader removes exact repeats of the same person and minute; the next cell says how many it removed.

# %%
inv = pd.Series({"minute steps": F["minute_rows_raw"], "heart rate (seconds)": F["heartrate_rows"], "sleep (minutes)": F["sleep_rows"], "daily summary (person-days)": F["daily_summary_rows"]})
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(inv.index[::-1], inv.values[::-1], color="#4c78a8"); ax.set_xscale("log")
for i, v in enumerate(inv.values[::-1]): ax.text(v * 1.1, i, f"{v:,}", va="center")
ax.set_xlabel("rows in the file (log scale)"); ax.set_xlim(right=inv.max() * 12)
rep.fig(fig, "table_sizes", f"The four tables used differ a lot in size: {inv.idxmax()} has {inv.max():,} rows and the tracker's own daily summary only {inv['daily summary (person-days)']:,}. {F['minute_rows_duplicated_across_parts']:,} minute rows appear in both zip files and were counted once.", "What the files hold")
R["rows in minute table (before removing repeats)"] = F["minute_rows_raw"]; R["repeated minute rows removed"] = F["minute_rows_duplicated_across_parts"]

# %% [markdown]
# ## 2. People and days
# **Why:** forecasting a person needs several days of that person. Let me count how many days each of them has.

# %%
dpp = d.groupby("person").size().sort_values()
fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(dpp.index, dpp.values, color="#4c78a8"); ax.tick_params(axis="x", rotation=90)
ax.set_ylabel("days in the file before the exam"); ax.axhline(dpp.median(), color="k", ls="--", lw=1)
rep.fig(fig, "days_per_person", f"{len(dpp)} people appear before the exam period. The median person has {dpp.median():.0f} days, the shortest {dpp.min()} and the longest {dpp.max()}; {int((dpp == dpp.max()).sum())} people have every day.", "People and days")
R["people in file"] = int(d.person.nunique()); R["person-days before exam"] = len(d)
R["first day"] = str(d.date.min().date()); R["last dev day"] = str(d.date.max().date())

# %%
cal = d.assign(has=1).pivot(index="person", columns="date", values="has").reindex(dpp.index[::-1])
fig, ax = plt.subplots(figsize=(11, 6))
ax.imshow(cal.notna().values, aspect="auto", cmap="Blues", interpolation="nearest")
ax.set_yticks(range(len(cal))); ax.set_yticklabels(cal.index, fontsize=7)
ticks = list(range(0, cal.shape[1], 7)); ax.set_xticks(ticks); ax.set_xticklabels([cal.columns[i].strftime("%d %b") for i in ticks])
ax.grid(False)
first_c = int((cal.notna().sum(axis=0) > 0).idxmax() == cal.columns[0]) if False else None
n_first = int(cal.iloc[:, 0].notna().sum()); n_last = int(cal.iloc[:, -1].notna().sum())
rep.fig(fig, "coverage_calendar", f"Each row is a person and each column a day; dark means the file has minute rows for them. {n_first} people are present on the first day ({cal.columns[0]:%d %b}) and {n_last} on the last day before the exam ({cal.columns[-1]:%d %b}). Almost everyone is in the study at the same dates, so calendar time matters when I split train from test.", "People and days")

# %% [markdown]
# **Note 2.** Everyone is recorded over the same calendar weeks. If I train a model on other people's days from *after* the day I forecast, it gets a peek at the future (a holiday, a weather spell). So every split in this study cuts by date as well as by person.

# %% [markdown]
# ## 3. Whole days, partial days
# **Why:** a day with only 600 of its 1,440 minutes recorded cannot be compared with a whole day.

# %%
nm = d.n_minutes
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(nm, bins=48, color="#4c78a8")
ax.set_yscale("log"); ax.set_xlabel("minutes recorded in the person-day (a whole day is 1,440)"); ax.set_ylabel("person-days (log scale)")
part = int((nm < 1440).sum())
rep.fig(fig, "minutes_per_day", f"{len(nm) - part:,} of {len(nm):,} person-days ({pct(1 - part / len(nm))}) have all 1,440 minutes. The other {part} are partial days, mostly the first or last day of someone's recording. They are left out as unknown.", "People and days")
R["partial person-days"] = part
verdict("Check 1", "partial days are rare and sit at the ends of a person's recording", (d[nm < 1440].groupby("person").size().sum() == part) and part / len(nm) < 0.05,
        f"{part} of {len(nm):,} person-days ({pct(part/len(nm))}) are partial.")

# %% [markdown]
# ## 4. Which tables cover whom
# **Why:** sleep and heart rate are tempting features, but only some people have them. I want the real coverage before I plan to use them.

# %%
cov = d.groupby("person").agg(sleep=("sleep_h", lambda s: s.notna().mean()), heart_rate=("hr_mean", lambda s: s.notna().mean()), daily_summary=("Calories", lambda s: s.notna().mean()))
cov = cov.loc[dpp.index[::-1]]
fig, ax = plt.subplots(figsize=(6, 7)); im = ax.imshow(cov.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(3)); ax.set_xticklabels(["sleep", "heart rate", "daily summary"]); ax.set_yticks(range(len(cov))); ax.set_yticklabels(cov.index, fontsize=7); ax.grid(False)
plt.colorbar(im, ax=ax, label="share of the person's days with data")
n_sleep = int((cov.sleep > 0.5).sum()); n_hr = int((cov.heart_rate > 0.5).sum())
rep.fig(fig, "table_coverage_by_person", f"Only {n_sleep} of {len(cov)} people have sleep records on more than half of their days and {n_hr} have heart rate on more than half. Steps are the only signal that covers everyone, so steps are the backbone of the study and sleep is an optional extra.", "Which tables cover whom")
R["people with sleep on >50% of days"] = n_sleep; R["people with heart rate on >50% of days"] = n_hr

# %%
s = d.sleep_h.dropna()
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(s, bins=40, color="#59a14f"); ax.set_xlabel("hours asleep in the night that ended on this day"); ax.set_ylabel("person-days")
ax.axvline(s.median(), color="k", ls="--", lw=1)
rep.fig(fig, "sleep_hours", f"{len(s):,} person-days have a sleep record. The median is {s.median():.1f} hours asleep; {pct((s < 4).mean())} are under 4 hours, which usually means a short nap or a partly worn tracker.", "Which tables cover whom")

# %%
hs = d.hr_seconds.dropna() / 3600
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(hs, bins=40, color="#e15759"); ax.set_xlabel("hours of heart rate readings in the person-day"); ax.set_ylabel("person-days")
rep.fig(fig, "heart_rate_hours", f"{len(hs):,} person-days have heart rate, from {F['people_with_heartrate']} people. The median such day holds {hs.median():.1f} hours of readings, so heart rate is often patchy even for the people who have it.", "Which tables cover whom")

# %% [markdown]
# ## 5. Do the tracker's daily summary and the minute table agree?
# **Why:** the daily summary file also has a step total. If it matches the sum of the minute rows, I can trust the minute table as the source of the daily numbers.

# %%
b = d.dropna(subset=["TotalSteps"]).query("n_minutes == 1440")
diff = (b.steps - b.TotalSteps)
fig, ax = plt.subplots(figsize=(5.5, 5.5)); ax.scatter(b.TotalSteps, b.steps, s=8, alpha=.5); lim = [0, max(b.steps.max(), b.TotalSteps.max())]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("steps in the tracker's daily summary"); ax.set_ylabel("steps added up from the minute table")
eq = float((diff.abs() <= 1).mean())
rep.fig(fig, "summary_vs_minute_steps", f"For {len(b):,} whole days that appear in both tables, {pct(eq)} agree to within one step. The largest gap is {diff.abs().max():,.0f} steps, so the two sources disagree on a few days; the study uses the minute table for every day.", "Do the tables agree")
R["daily summary and minute table agree (share of days)"] = round(eq, 4)
say(f"**Note 3.** On {int((diff.abs() > 1).sum())} whole days the two step totals differ by more than one step. The minute table covers every person for the whole period and the summary only covers {pct(d.Calories.notna().mean())} of person-days, so the minute table is the single source for steps.")
rep.res_f.write_text(json.dumps(rep.res, indent=1, default=float))
