# %% [markdown]
# # Fitbit activity, part 1: audit, rhythms and hypotheses
#
# **Goal of this notebook.** Find out which days of steps can be trusted, how people differ from each other and from themselves, and which patterns could help a forecast. Every claim is written down as a guess first. The verdict under each guess is computed from the data afterwards, so a wrong guess shows up as wrong.
#
# **The guesses (written before any test below):**
# * **H1.** Weekend days have fewer steps than weekdays for most people (at least 60% of them).
# * **H2.** Most of the spread in daily steps comes from differences between people (more than 50% of the variance).
# * **H3.** A person's steps today relate to their own steps yesterday: correlation above 0.2 after removing each person's average.
# * **H4.** Hours slept last night barely predict today's steps (correlation under 0.1 in size, after removing each person's average).
# * **H5.** Days when the tracker was not worn come in runs of several days (the tracker was off for a stretch, not one random day).
# * **H6.** People wear the tracker less as the study goes on (the share of worn days is lower in the last two weeks than in the first two).
# * **H7.** The busiest hour of the day is in the evening, between 17:00 and 19:00.
# * **H8.** Calories burnt follow steps weakly once each person's average is removed (calories mostly reflect body size, which is a between-people difference).
#
# **Words used here**
# * **Worn day**: all 1,440 minutes recorded and at least 30 minutes with a step. Reason for the rule: a tracker lying on a desk records minutes of zero steps, so a day with zero movement is a day nobody wore it.
# * **Within-person**: comparing a person only with themselves, by subtracting that person's own average first.
# * **Autocorrelation at lag k**: how strongly today's value follows the value k days earlier.
# * **Variance**: the average squared distance from the mean. It is the number I split into "between people" and "within a person".

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import dev_daily, OUT_DIR, MIN_MOVING
from nbutil import say, verdict, Results, pct
rep = Report(OUT_DIR); R = Results(rep)
d = dev_daily(); rng = np.random.default_rng(42)
d["wk"] = d.date.dt.dayofweek
w = d[d.worn].copy()
w["dm"] = w.steps - w.groupby("person").steps.transform("mean")        # steps with the person's own average removed
people = sorted(d.person.unique())
C = {"blue": "#4c78a8", "orange": "#f58518", "red": "#e45756", "green": "#59a14f", "grey": "#9d9da1"}
def boot_people(df, fn, n=500):
    """95% range of fn(df) when whole people are resampled (days of the same person are not independent)."""
    g = {p: x for p, x in df.groupby("person")}; names = list(g); out = []
    for _ in range(n):
        pick = rng.choice(len(names), len(names)); out.append(fn(pd.concat([g[names[i]] for i in pick])))
    return np.percentile(out, [2.5, 97.5])
print(len(d), "person-days,", len(w), "worn")

# %% [markdown]
# ## 1. Audit: which days did anyone wear the tracker?
# **Why:** a zero-step day looks like a very lazy day, but it is usually a day the tracker was off. If I leave those in, the forecast learns that people sometimes randomly do nothing. First I look at how steps and movement minutes are spread.

# %%
fd = d[d.full_day]
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(fd.moving_minutes, bins=60, color=C["blue"]); ax.axvline(MIN_MOVING, color="k", ls="--", lw=1)
ax.set_yscale("log"); ax.set_xlabel("minutes of the day with at least one step"); ax.set_ylabel("whole days (log scale)")
z, lo, ok = int((fd.moving_minutes == 0).sum()), int(((fd.moving_minutes > 0) & (fd.moving_minutes < MIN_MOVING)).sum()), int((fd.moving_minutes >= MIN_MOVING).sum())
rep.fig(fig, "moving_minutes_hist", f"Of {len(fd):,} whole days, {z} have no step in any minute and {lo} have between 1 and {MIN_MOVING - 1} minutes of steps, against {ok:,} with {MIN_MOVING} or more. The gap between the pile at zero and the main mass is why the cut at {MIN_MOVING} minutes changes only {lo} days.", "Audit: when was the tracker worn")
R["whole days with zero moving minutes"] = z; R["whole days with 1-29 moving minutes"] = lo

# %%
fig, ax = plt.subplots(figsize=(8, 3.8)); b = np.logspace(0, np.log10(fd.steps.max() + 1), 60)
ax.hist(fd.steps + 1, bins=b, color=C["blue"]); ax.set_xscale("log"); ax.set_xlabel("steps in a whole day, plus 1 (log scale)"); ax.set_ylabel("whole days")
ax.hist(fd[~fd.worn].steps + 1, bins=b, color=C["red"], label="not worn by my rule"); ax.legend()
nw = int((~fd.worn).sum())
rep.fig(fig, "steps_hist_log", f"Steps per whole day span from 0 to {fd.steps.max():,}. The red days ({nw} of {len(fd):,}, {pct(nw/len(fd))}) are the ones my rule calls not worn; their median is {fd[~fd.worn].steps.median():.0f} steps against {fd[fd.worn].steps.median():,.0f} for worn days.", "Audit: when was the tracker worn")
R["not-worn whole days"] = nw; R["share not worn"] = round(nw / len(fd), 4)

# %%
runs = []
for p, g in d[d.full_day].groupby("person"):
    s = (~g.sort_values("date").worn.values).astype(int); c = 0
    for v in s:
        if v: c += 1
        elif c: runs.append(c); c = 0
    if c: runs.append(c)
runs = np.array(runs)
full = d.pivot(index="person", columns="date", values="worn").astype(float)
state = full.copy(); state[:] = np.nan
for i, p in enumerate(state.index):
    g = d[d.person == p].set_index("date")
    state.loc[p, g.index] = np.where(g.worn, 3, np.where(g.full_day, 2, 1))
order = state.apply(lambda r: (r == 3).sum(), axis=1).sort_values().index
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(figsize=(11, 6)); ax.imshow(state.loc[order].fillna(0).values, aspect="auto", cmap=ListedColormap(["white", "#f2cf5b", C["red"], C["blue"]]), vmin=-0.5, vmax=3.5, interpolation="nearest")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=7); tk = list(range(0, state.shape[1], 7)); ax.set_xticks(tk); ax.set_xticklabels([state.columns[i].strftime("%d %b") for i in tk]); ax.grid(False)
longest = int(runs.max())
rep.fig(fig, "wear_calendar", f"Blue is a worn day, red a whole day without wear, yellow a partial day, white a day with no data. Not-worn days cluster in blocks: the longest block of red in one person is {longest} days, which looks like a tracker left in a drawer.", "Audit: when was the tracker worn")

# %%
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(runs, bins=np.arange(0.5, runs.max() + 1.5), color=C["red"]); ax.set_xlabel("length of a run of consecutive not-worn days"); ax.set_ylabel("number of runs")
rep.fig(fig, "nonwear_run_lengths", f"There are {len(runs)} runs of not-worn days. The median run is {np.median(runs):.0f} days, {pct((runs >= 2).mean())} of runs last 2 days or more and the longest lasts {runs.max()} days.", "Audit: when was the tracker worn")
verdict("H5", "not-worn days come in runs of several days", np.median(runs) >= 2 or (runs >= 2).mean() >= .5, f"median run {np.median(runs):.0f} days, {pct((runs >= 2).mean())} of runs last at least 2 days.")
R["not-worn runs"] = len(runs); R["median not-worn run (days)"] = float(np.median(runs))

# %%
share = d[d.full_day].groupby("date").worn.agg(["mean", "size"])
first14, last14 = d[(d.full_day) & (d.date < d.date.min() + pd.Timedelta(days=14))].worn.mean(), d[(d.full_day) & (d.date > d.date.max() - pd.Timedelta(days=14))].worn.mean()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.plot(share.index, share["mean"], color=C["blue"]); ax.set_ylim(0, 1.02); ax.set_ylabel("share of people with a worn day")
ax.axhline(first14, color=C["grey"], ls=":"); ax.axhline(last14, color=C["orange"], ls=":")
rep.fig(fig, "worn_share_by_date", f"On the first 14 days {pct(first14)} of whole person-days were worn, on the last 14 days before the exam {pct(last14)}. The dotted lines mark the two levels.", "Audit: when was the tracker worn")
verdict("H6", "people wear the tracker less as time goes on", last14 < first14, f"worn share {pct(first14)} in the first 14 days, {pct(last14)} in the last 14.")
R["worn share first 14 days"] = round(float(first14), 4); R["worn share last 14 days"] = round(float(last14), 4)

# %%
ws = d[d.full_day].groupby("person").worn.mean().sort_values()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.bar(ws.index, ws.values, color=[C["red"] if v < .6 else C["blue"] for v in ws.values]); ax.tick_params(axis="x", rotation=90); ax.set_ylabel("share of whole days worn")
rep.fig(fig, "worn_share_by_person", f"Wear varies by person: from {pct(ws.min(), 0)} to {pct(ws.max(), 0)} of whole days, with {int((ws < .6).sum())} people (red) under 60%. A person who wears the tracker half the time gives a forecast less history to learn from.", "Audit: when was the tracker worn")

# %% [markdown]
# **Decision.** A worn day needs all 1,440 minutes and at least 30 minutes with a step. Days that fail stay unknown (never zero), as `src/data.py` does. Notebook 02 measures what happens to the forecast when this rule is skipped.
#
# ## 2. How people differ
# **Why:** if people differ a lot in their average, a model that knows nothing about the person will always be off by the gap between that person and the crowd. That gap is the room a personal baseline has to fill.

# %%
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(w.steps, bins=50, color=C["blue"]); ax.set_xlabel("steps in a worn day"); ax.set_ylabel("worn days"); ax.axvline(w.steps.median(), color="k", ls="--", lw=1)
rep.fig(fig, "worn_steps_hist", f"On worn days the median is {w.steps.median():,.0f} steps and the middle 80% of days run from {w.steps.quantile(.1):,.0f} to {w.steps.quantile(.9):,.0f}. The shape has a long right tail: {pct((w.steps > 15000).mean())} of days exceed 15,000 steps.", "How people differ")
R["median steps on a worn day"] = float(w.steps.median())

# %%
pp = w.groupby("person").steps.agg(mean="mean", lo=lambda s: s.quantile(.1), hi=lambda s: s.quantile(.9), n="size").sort_values("mean")
fig, ax = plt.subplots(figsize=(9, 5.2)); y = np.arange(len(pp))
ax.hlines(y, pp.lo, pp.hi, color=C["grey"]); ax.plot(pp["mean"], y, "o", color=C["blue"]); ax.set_yticks(y); ax.set_yticklabels(pp.index, fontsize=7); ax.set_xlabel("steps per worn day: average (dot) and 10th to 90th percentile (line)")
rep.fig(fig, "person_ranges", f"People's averages run from {pp['mean'].min():,.0f} to {pp['mean'].max():,.0f} steps, a factor of {pp['mean'].max()/pp['mean'].min():.1f}. A typical person's own 10th to 90th percentile range is {np.median(pp.hi - pp.lo):,.0f} steps wide.", "How people differ")

# %%
wp = w[w.groupby("person").person.transform("size") >= 5]
tot = wp.steps.var(); between = wp.groupby("person").steps.mean().var(); within = wp.groupby("person").steps.var().mean()
icc = between / (between + within)
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.barh(["between people", "within a person"], [between, within], color=[C["orange"], C["blue"]]); ax.set_xlabel("variance of daily steps")
rep.fig(fig, "variance_split", f"Differences between people's averages carry {pct(icc)} of the spread of daily steps (variance {between:,.0f}) and day-to-day change inside a person carries {pct(1 - icc)} (variance {within:,.0f}). People differ about as much as their own days do.", "How people differ")
verdict("H2", "more than half of the variance is between people", icc > .5, f"between-people share is {pct(icc)} (people with at least 5 worn days).")
R["share of variance between people"] = round(float(icc), 4)

# %%
big = list(pp.sort_values("n", ascending=False).index[:12])
fig, axs = plt.subplots(3, 4, figsize=(13, 7), sharey=True)
for a, p in zip(axs.ravel(), big):
    g = d[d.person == p].sort_values("date"); a.plot(g.date, g.steps_w, color=C["blue"], lw=1); a.plot(g.date[~g.worn & g.full_day], np.zeros((~g.worn & g.full_day).sum()), "x", color=C["red"], ms=4)
    a.set_title(p, fontsize=9); a.tick_params(axis="x", labelrotation=60, labelsize=7)
fig.supylabel("steps per day (red crosses: not worn)"); fig.tight_layout()
rep.fig(fig, "person_trajectories", f"Daily steps for the 12 people with the most worn days. Lines break where the tracker was off. Each person has a level of their own and swings around it by a different amount, from a coefficient of variation (spread divided by average) of {w.groupby('person').steps.apply(lambda s: s.std()/s.mean()).loc[big].min():.2f} to {w.groupby('person').steps.apply(lambda s: s.std()/s.mean()).loc[big].max():.2f} in this group.", "How people differ")

# %%
cv = w.groupby("person").steps.agg(lambda s: s.std() / s.mean()); mu = w.groupby("person").steps.mean()
fig, ax = plt.subplots(figsize=(6, 4.6)); ax.scatter(mu, cv, color=C["blue"]); ax.set_xlabel("average steps per worn day"); ax.set_ylabel("coefficient of variation (spread / average)")
rho = float(pd.concat([mu, cv], axis=1).corr(method="spearman").iloc[0, 1])
rep.fig(fig, "level_vs_variability", f"Spearman rank correlation between how active a person is and how much their days vary is {rho:.2f} across {len(mu)} people. Median coefficient of variation: {cv.median():.2f}.", "How people differ")
R["rank correlation: person level vs variability"] = round(rho, 3)

# %% [markdown]
# ## 3. Weekly and daily rhythm
# **Why:** a weekday pattern is the cheapest signal a forecast can use, and the hour-of-day profile shows what a step total is made of.

# %%
wd = w.groupby(["person", "wk"]).steps.mean().unstack()
names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
rel = wd.div(wd.mean(axis=1), axis=0)
lo, hi = np.percentile([rel.sample(len(rel), replace=True, random_state=int(s)).mean().values for s in range(500)], [2.5, 97.5], axis=0)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(names, rel.mean(), color=C["blue"], yerr=[rel.mean() - lo, hi - rel.mean()], capsize=3); ax.axhline(1, color="k", lw=1); ax.set_ylim(.7, 1.3)
ax.set_ylabel("steps relative to the person's weekly average")
best, worst = names[int(rel.mean().argmax())], names[int(rel.mean().argmin())]
rep.fig(fig, "weekday_profile", f"After scaling each person to their own weekly average, {best} is the busiest day ({rel.mean().max():.2f}) and {worst} the quietest ({rel.mean().min():.2f}). Error bars are 95% ranges from resampling people.", "Weekly and daily rhythm")
R["busiest weekday"] = best; R["quietest weekday"] = worst

# %%
we = w.assign(we=w.wk >= 5).groupby(["person", "we"]).steps.mean().unstack().dropna(); gap = (we[True] - we[False]).sort_values()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.bar(gap.index, gap.values, color=[C["red"] if v < 0 else C["green"] for v in gap.values]); ax.axhline(0, color="k", lw=1); ax.tick_params(axis="x", rotation=90); ax.set_ylabel("weekend average minus weekday average (steps)")
share_lower = float((gap < 0).mean())
rep.fig(fig, "weekend_gap_by_person", f"{pct(share_lower, 0)} of the {len(gap)} people take fewer steps on weekends than on weekdays (red bars). The gap runs from {gap.min():,.0f} to {gap.max():,.0f} steps.", "Weekly and daily rhythm")
verdict("H1", "most people (at least 60%) walk less at weekends", share_lower >= .6, f"{pct(share_lower)} of people have a lower weekend average; average gap {gap.mean():,.0f} steps.")
R["share of people with lower weekend steps"] = round(share_lower, 3)

# %%
hh = pd.read_parquet(PROJ / "data" / "hourly.parquet"); hh["date"] = pd.to_datetime(hh.date)
codes = d.drop_duplicates("Id").set_index("Id").person; hh["person"] = hh.Id.map(codes)
hh = hh[hh.date < d.date.max() + pd.Timedelta(days=1)].merge(d[["person", "date", "worn"]], on=["person", "date"]); hh = hh[hh.worn]
hc = [f"h{i}" for i in range(24)]; hh["we"] = hh.date.dt.dayofweek >= 5
prof = hh.groupby("we")[hc].mean().T; prof.index = range(24)
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.plot(range(24), prof[False], "-o", ms=3, color=C["blue"], label="weekdays"); ax.plot(range(24), prof[True], "-o", ms=3, color=C["orange"], label="weekends"); ax.legend(); ax.set_xlabel("hour of the day"); ax.set_ylabel("average steps in the hour"); ax.set_xticks(range(0, 24, 2))
ph_wd, ph_we = int(prof[False].idxmax()), int(prof[True].idxmax())
rep.fig(fig, "hour_profile", f"Weekdays peak at {ph_wd}:00 with {prof[False].max():,.0f} steps in the hour; weekends peak at {ph_we}:00 with {prof[True].max():,.0f}. Between midnight and 05:00 people average under {prof.loc[0:5].max().max():,.0f} steps an hour.", "Weekly and daily rhythm")
pk = hh.groupby("person")[hc].mean().idxmax(axis=1).str[1:].astype(int)
overall_peak = int(hh[hc].mean().idxmax()[1:])
verdict("H7", "the busiest hour is between 17:00 and 19:00", 17 <= overall_peak <= 19, f"the busiest hour over all worn days is {overall_peak}:00; person by person the busiest hour is between {pk.min()}:00 and {pk.max()}:00, median {pk.median():.0f}:00.")
R["busiest hour overall"] = overall_peak

# %%
hp = hh.groupby("person")[hc].mean(); hp = hp.div(hp.sum(axis=1), axis=0).loc[pk.sort_values().index]
fig, ax = plt.subplots(figsize=(10, 6)); im = ax.imshow(hp.values, aspect="auto", cmap="viridis"); ax.set_yticks(range(len(hp))); ax.set_yticklabels(hp.index, fontsize=7); ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("hour of the day"); ax.grid(False)
plt.colorbar(im, ax=ax, label="share of the person's steps in this hour")
rep.fig(fig, "person_hour_heatmap", f"Each row is one person's daily step profile by hour, sorted by their busiest hour. Busiest hours run from {pk.min()}:00 to {pk.max()}:00, so a daily total hides very different daily shapes.", "Weekly and daily rhythm")

# %%
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.hist(pk, bins=np.arange(-.5, 24.5), color=C["green"]); ax.set_xlabel("busiest hour of the person's average day"); ax.set_ylabel("people")
rep.fig(fig, "peak_hour_hist", f"The most common busiest hour is {pk.mode().iloc[0]}:00 ({int((pk == pk.mode().iloc[0]).sum())} of {len(pk)} people).", "Weekly and daily rhythm")

# %% [markdown]
# ## 4. Calendar time
# **Why:** all 35 people live through the same dates, so a shared event (a holiday, weather) moves everyone at once. That matters for how I split train and test.

# %%
dm = w.groupby("date").steps.agg(["mean", "size"]); dm = dm[dm["size"] >= 8]
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(dm.index, dm["mean"], color=C["blue"]); ax.axvline(pd.Timestamp("2016-03-27"), color=C["grey"], ls="--"); ax.text(pd.Timestamp("2016-03-27"), dm["mean"].max(), " Easter Sunday", va="top", fontsize=8)
ax.set_ylabel("average steps over the people who wore it"); ax.tick_params(axis="x", rotation=30)
sd = dm["mean"].std()
rep.fig(fig, "daily_mean_by_date", f"The average over the people wearing the tracker moves between {dm['mean'].min():,.0f} and {dm['mean'].max():,.0f} steps from day to day (standard deviation {sd:,.0f}); at least 8 people wore it on each plotted day. Part of that is weekday rhythm and part is shared events.", "Calendar time")

# %%
wk = w.assign(week=(w.date - w.date.min()).dt.days // 7).groupby("week").steps.agg(["mean", "size"])
rel_w = w.assign(week=(w.date - w.date.min()).dt.days // 7).groupby(["person", "week"]).dm.mean().unstack()
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(rel_w.columns, rel_w.mean(), color=C["blue"]); ax.axhline(0, color="k", lw=1); ax.set_xlabel("week of the study"); ax.set_ylabel("average steps vs the person's own average")
rep.fig(fig, "weekly_trend", f"Against each person's own average, the study weeks range from {rel_w.mean().min():,.0f} to {rel_w.mean().max():,.0f} steps. The trend over the weeks is small next to the weekday and person effects.", "Calendar time")

# %% [markdown]
# ## 5. Memory: does yesterday help?
# **Why:** this is the core of the study. If a person's steps follow their own recent steps, then recent days are a cheap personal baseline. I remove each person's own average first so that "yesterday is high because this person is always active" does not count as memory.

# %%
rows = []
for p, g in w.groupby("person"):
    s = g.set_index("date").dm.reindex(pd.date_range(g.date.min(), g.date.max())); rows.append(pd.DataFrame({"person": p, "today": s.values, **{f"l{k}": s.shift(k).values for k in range(1, 15)}}))
L = pd.concat(rows)
pair = L.dropna(subset=["today", "l1"])
r1 = float(pair.today.corr(pair.l1))
fig, ax = plt.subplots(figsize=(5.8, 5.2)); ax.scatter(pair.l1, pair.today, s=6, alpha=.35, color=C["blue"]); ax.set_xlabel("yesterday's steps minus the person's average"); ax.set_ylabel("today's steps minus the person's average")
xs = np.array([pair.l1.min(), pair.l1.max()]); sl = np.polyfit(pair.l1, pair.today, 1); ax.plot(xs, np.polyval(sl, xs), "k", lw=1)
rep.fig(fig, "lag1_scatter", f"Across {len(pair):,} pairs of consecutive worn days the correlation between today and yesterday is {r1:.2f}. A day that is 1,000 steps above the person's average is followed by a day {sl[0]*1000:,.0f} steps above their average on average.", "Memory: does yesterday help")
verdict("H3", "within-person correlation with yesterday is above 0.2", r1 > .2, f"pooled correlation {r1:.2f} over {len(pair):,} pairs.")
R["within-person lag-1 correlation"] = round(r1, 3)

# %%
ac = []
for k in range(1, 15):
    q = L.dropna(subset=["today", f"l{k}"]); ac.append(q.today.corr(q[f"l{k}"]))
bt = [] 
for _ in range(200):
    pick = rng.choice(people, len(people)); sub = pd.concat([L[L.person == p] for p in pick]); bt.append([sub.dropna(subset=["today", f"l{k}"]).pipe(lambda q: q.today.corr(q[f"l{k}"])) for k in range(1, 15)])
lo, hi = np.nanpercentile(bt, [2.5, 97.5], axis=0)
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.bar(range(1, 15), ac, color=C["blue"], yerr=[np.array(ac) - lo, hi - np.array(ac)], capsize=2); ax.axhline(0, color="k", lw=1); ax.set_xlabel("lag in days"); ax.set_ylabel("within-person correlation with today")
kbest = int(np.argmax(ac)) + 1
rep.fig(fig, "autocorrelation_by_lag", f"The strongest link is at lag {kbest} ({ac[kbest-1]:.2f})" + ("" if kbest == 1 else f", against {ac[0]:.2f} at lag 1") + f"; at lag 7 it is {ac[6]:.2f}. Error bars: 95% ranges from resampling people.", "Memory: does yesterday help")
R["within-person correlation at lag 7"] = round(float(ac[6]), 3)

# %%
per = L.dropna(subset=["today", "l1"]).groupby("person").apply(lambda q: q.today.corr(q.l1) if len(q) >= 10 else np.nan).dropna()
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(per, bins=15, color=C["green"]); ax.axvline(0, color="k", lw=1); ax.set_xlabel("one person's correlation between today and yesterday"); ax.set_ylabel("people")
rep.fig(fig, "lag1_by_person", f"Person by person the day-to-day link ranges from {per.min():.2f} to {per.max():.2f} (median {per.median():.2f}, {len(per)} people with at least 10 pairs). {int((per < 0).sum())} people have a negative link: a big day is followed by a quieter one.", "Memory: does yesterday help")

# %%
q7 = L.dropna(subset=["today", "l7"]); q1 = L.dropna(subset=["today", "l1"]); qb = L.dropna(subset=["today", "l1", "l7"])
rr = {"yesterday": float(qb.today.corr(qb.l1)), "same weekday last week": float(qb.today.corr(qb.l7))}
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.bar(list(rr), list(rr.values()), color=[C["blue"], C["orange"]]); ax.set_ylabel("within-person correlation with today")
rep.fig(fig, "yesterday_vs_last_week", f"On the same {len(qb):,} days, yesterday has correlation {rr['yesterday']:.2f} with today and the same weekday a week ago has {rr['same weekday last week']:.2f}.", "Memory: does yesterday help")

# %% [markdown]
# ## 6. Other signals: sleep, calories, heart rate, cadence
# **Why:** more columns could help a forecast, but only if they say something the steps do not.

# %%
sl_ = w.dropna(subset=["sleep_h"]).copy(); sl_["sdm"] = sl_.sleep_h - sl_.groupby("person").sleep_h.transform("mean"); sl_ = sl_[sl_.sleep_h >= 3]
rs = float(sl_.sdm.corr(sl_.dm))
fig, ax = plt.subplots(figsize=(5.8, 5)); ax.scatter(sl_.sdm, sl_.dm, s=7, alpha=.4, color=C["blue"]); ax.set_xlabel("hours slept vs the person's average"); ax.set_ylabel("steps vs the person's average (same day)")
rep.fig(fig, "sleep_vs_steps_same_day", f"Over {len(sl_):,} person-days with a night of at least 3 hours recorded, the within-person correlation between sleep and steps on the day the night ended is {rs:.2f}.", "Other signals")
nxt = []
for p, g in w.set_index("date").groupby("person"):
    s = g.sleep_h.where(g.sleep_h >= 3); n = g.dm.shift(-1, freq="D"); nxt.append(pd.DataFrame({"sleep": s, "next": n}).dropna().assign(person=p))
nx = pd.concat(nxt); nx["sdm"] = nx.sleep - nx.groupby("person").sleep.transform("mean"); rn = float(nx.sdm.corr(nx.next))
verdict("H4", "sleep barely predicts steps (correlation under 0.1 in size)", abs(rs) < .1 and abs(rn) < .1, f"same-day correlation {rs:.2f}, next-day correlation {rn:.2f} (within-person).")
R["sleep vs same-day steps (within-person r)"] = round(rs, 3); R["sleep vs next-day steps (within-person r)"] = round(rn, 3)

# %%
bins = pd.qcut(nx.sdm, 5); g5 = nx.groupby(bins, observed=True).next.agg(["mean", "sem"])
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.errorbar(range(5), g5["mean"], yerr=1.96 * g5["sem"], fmt="o-", color=C["blue"], capsize=3); ax.axhline(0, color="k", lw=1); ax.set_xticks(range(5)); ax.set_xticklabels(["least sleep", "", "middle", "", "most sleep"]); ax.set_ylabel("next day's steps vs the person's average")
rep.fig(fig, "sleep_next_day_bins", f"Splitting {len(nx):,} nights into five groups, the group with the most sleep is followed by a day {g5['mean'].iloc[-1]:,.0f} steps from the person's average and the group with the least sleep by {g5['mean'].iloc[0]:,.0f}. Ranges are 95% (1.96 standard errors).", "Other signals")

# %%
cs = w.dropna(subset=["Calories"]).copy(); cs["cdm"] = cs.Calories - cs.groupby("person").Calories.transform("mean")
rb = float(cs.groupby("person")[["Calories", "steps"]].mean().corr().iloc[0, 1]); rw = float(cs.cdm.corr(cs.dm))
fig, axs = plt.subplots(1, 2, figsize=(10, 4)); m = cs.groupby("person")[["Calories", "steps"]].mean()
axs[0].scatter(m.steps, m.Calories, color=C["orange"]); axs[0].set_xlabel("person's average steps"); axs[0].set_ylabel("person's average calories"); axs[0].set_title("between people", fontsize=10)
axs[1].scatter(cs.dm, cs.cdm, s=6, alpha=.4, color=C["blue"]); axs[1].set_xlabel("steps vs the person's average"); axs[1].set_ylabel("calories vs the person's average"); axs[1].set_title("within a person", fontsize=10)
rep.fig(fig, "calories_between_within", f"Calories against steps: correlation {rb:.2f} between {len(m)} people's averages and {rw:.2f} within people across {len(cs):,} days.", "Other signals")
verdict("H8", "calories follow steps weakly within a person", rw < .3, f"within-person correlation {rw:.2f}; between people it is {rb:.2f}.")
R["calories vs steps within person (r)"] = round(rw, 3); R["calories vs steps between people (r)"] = round(rb, 3)

# %%
hr_ = w.dropna(subset=["hr_mean"]); hr_ = hr_[hr_.hr_seconds > 3600].copy(); hr_["hdm"] = hr_.hr_mean - hr_.groupby("person").hr_mean.transform("mean")
rh = float(hr_.hdm.corr(hr_.dm))
fig, ax = plt.subplots(figsize=(5.8, 5)); ax.scatter(hr_.hdm, hr_.dm, s=8, alpha=.5, color=C["red"]); ax.set_xlabel("average heart rate vs the person's average"); ax.set_ylabel("steps vs the person's average")
rep.fig(fig, "heart_rate_vs_steps", f"Only {hr_.person.nunique()} people have more than 1 hour of heart rate on a worn day ({len(hr_):,} days). Within them, the correlation between the day's average heart rate and steps is {rh:.2f}.", "Other signals")
R["heart rate vs steps within person (r)"] = round(rh, 3)

# %%
fig, ax = plt.subplots(figsize=(6, 4.6)); ax.scatter(w.moving_minutes, w.steps, s=6, alpha=.3, color=C["blue"]); ax.set_xlabel("minutes of the day with at least one step"); ax.set_ylabel("steps in the day")
rm = float(w.moving_minutes.corr(w.steps))
rep.fig(fig, "moving_minutes_vs_steps", f"Steps and minutes with a step have correlation {rm:.2f} over {len(w):,} worn days. A day with the same number of moving minutes can differ by thousands of steps because people walk at different speeds.", "Other signals")
R["moving minutes vs steps (r)"] = round(rm, 3)

# %%
fig, ax = plt.subplots(figsize=(7, 3.6)); pm = w.groupby("person").peak_minute.max(); ax.hist(w.peak_minute, bins=50, color=C["green"]); ax.set_xlabel("most steps in a single minute that day (a measure of running)"); ax.set_ylabel("worn days")
rep.fig(fig, "peak_minute_hist", f"The fastest minute of a typical day holds {w.peak_minute.median():.0f} steps; {pct((w.peak_minute >= 140).mean())} of worn days contain a minute of 140 steps or more, which is a run.", "Other signals")
json.dump(rep.res, open(rep.res_f, "w"), indent=1, default=float)

# %% [markdown]
# ## What this notebook decided
# * Worn day = 1,440 minutes and at least 30 minutes with steps; unknown otherwise.
# * People differ about as much as their own days do (variance split above), so a model that has never seen a person has real room to improve once it learns that person's level.
# * The weekday and yesterday carry signal; sleep, heart rate and calories are patchy or weak and are tested as optional extras in notebook 02.
# * The calendar is shared, so every train and test split in notebook 02 cuts by date and by person.
