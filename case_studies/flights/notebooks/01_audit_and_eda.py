# %% [markdown]
# # 2015 US flights, part 1: audit, then ask the data about delays, cascades, airports, seasons and cancellations
#
# In part 0 I fixed the moment of prediction (2 hours before scheduled departure) and listed which columns exist then. Now I look at the training months (January to September) and ask what moves delays. Every chart answers a question that I wrote down first.
#
# **How this notebook works**
# 1. **Audit.** Which flights count as a valid "landed" flight, and what is thrown out, with counts.
# 2. **Hypotheses first.** I write about a dozen guesses with thresholds *before* looking, then test each in code and say if I was right. The verdict text is built from the numbers.
# 3. **Time of day, aircraft cascades, airports and airlines, seasons, cancellations.** The five themes of the project.
# 4. **Feature screening.** Which pre-departure columns carry any signal at all, one at a time.
#
# **Words I use**
# * **Rate** means the share of flights landing 15+ minutes late, weighted so the sample stands for all US flights (see part 0).
# * **Slack**: scheduled minutes the aircraft spends on the ground between two flights. Small slack leaves no room to recover.
# * **Cascade**: a late arrival of one aircraft making that aircraft's next departure late.
# * **Percentile (p10, p50, p90)**: p90 is the delay that 90% of flights beat. p50 is the median.
# * **Mutual information**: a score for how much knowing a column tells you about the target, without assuming a straight line.
#
# **Only January to September is used here.** October is saved for tuning and November to December for the exam, so no choice I make below can be tuned on them.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from IPython.display import display, Markdown
from sklearn.feature_selection import mutual_info_classif
from reportkit import Report, stage
from data import SMOKE, SAMPLE, POP, AIRPORTS_F, AIRLINES_F, HUBS, LEAD
from features import prepare, FEATS, SCHEDULE, AIRPORT, CASCADE, GROUPS
from models import wauc
pd.set_option("display.width", 170, "display.max_columns", 40)
sns.set_palette("deep")
rep = Report("/tmp/flights_smoke" if SMOKE else PROJ); SEED = 42
BLUE, RED, ORANGE, GREY = "#4c78a8", "#c0504d", "#f58518", "#b0b0b0"
def verdict(tag, ok, text):
    display(Markdown(f"**{tag}: {'confirmed' if ok else 'not confirmed'}.** {text}"))
with stage("load", 900):
    df = prepare(pd.read_parquet(SAMPLE)); airports = pd.read_parquet(AIRPORTS_F); airlines = pd.read_parquet(AIRLINES_F)
tr = df[df.split == "train"]          # January to September; October and later stay unseen here
tv = tr[tr.valid]                     # flights that landed
AL = dict(zip(airlines.IATA_CODE, airlines.AIRLINE))
print(f"{len(tr):,} training rows ({len(tv):,} landed flights)")

def grp(d, by, col="y15"):
    """Weighted rate per group with a 95% range (effective sample size from the weights)."""
    t = d.assign(_y=d[col] * d.w, _w2=d.w ** 2).groupby(by, observed=True).agg(y=("_y", "sum"), w=("w", "sum"), w2=("_w2", "sum"), n=("w", "size"))
    t["rate"] = t.y / t.w; t["neff"] = t.w ** 2 / t.w2
    t["lo"] = (t.rate - 1.96 * np.sqrt(t.rate * (1 - t.rate) / t.neff)).clip(0); t["hi"] = (t.rate + 1.96 * np.sqrt(t.rate * (1 - t.rate) / t.neff)).clip(upper=1)
    return t
def wmean(d, col): return float(np.average(d[col], weights=d.w))
overall = wmean(tv, "y15")
print(f"overall late rate in training months: {100*overall:.1f}%")

# %% [markdown]
# ## 1. Audit: which rows count as a flight we can score?
# **Why first:** every number later depends on this definition. A flight that was cancelled or diverted has no landing time, so "late 15+ minutes" is undefined for it. I do not delete them; cancellations get their own analysis (section 7). I log each rule with its row count and the number of real flights it stands for.

# %%
dup_key = ["doy", "AIRLINE", "FLIGHT_NUMBER", "origin", "SCHEDULED_DEPARTURE"]
log = [("all rows in training months", len(tr), float(tr.w.sum())),
       ("cancelled (no landing time)", int((tr.CANCELLED == 1).sum()), float(tr.w[tr.CANCELLED == 1].sum())),
       ("diverted (landed elsewhere)", int((tr.DIVERTED == 1).sum()), float(tr.w[tr.DIVERTED == 1].sum())),
       ("landed but arrival delay empty", int(((tr.CANCELLED == 0) & (tr.DIVERTED == 0) & tr.ARRIVAL_DELAY.isna()).sum()), float(tr.w[(tr.CANCELLED == 0) & (tr.DIVERTED == 0) & tr.ARRIVAL_DELAY.isna()].sum())),
       ("arrival delay above 600 minutes (kept, checked)", int((tv.ARRIVAL_DELAY > 600).sum()), float(tv.w[tv.ARRIVAL_DELAY > 600].sum())),
       ("distance 0 or schedule time empty (kept)", int(((tr.DISTANCE <= 0) | tr.SCHEDULED_TIME.isna()).sum()), float(tr.w[(tr.DISTANCE <= 0) | tr.SCHEDULED_TIME.isna()].sum())),
       ("no tail number (kept, chain features empty)", int(tr.TAIL_NUMBER.isna().sum()), float(tr.w[tr.TAIL_NUMBER.isna()].sum())),
       ("same flight listed twice on one day (kept, checked)", int(tr.duplicated(dup_key).sum()), float(tr.w[tr.duplicated(dup_key)].sum())),
       ("valid landed flights used for delay questions", len(tv), float(tv.w.sum()))]
lg = pd.DataFrame(log, columns=["rule", "sample rows", "flights represented"]); lg["% of rows"] = 100 * lg["sample rows"] / len(tr)
lg.round(2)

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
sub = lg.iloc[1:8]
ax.barh(sub.rule[::-1], sub["% of rows"][::-1], color=[RED if "kept" not in r else ORANGE for r in sub.rule[::-1]])
for i, v in enumerate(sub["% of rows"][::-1]): ax.text(v, i, f" {v:.2f}%", va="center", fontsize=8)
ax.set_xlabel("% of training rows"); ax.set_title("Rows with a problem (red: not a landed flight, orange: kept after checking)")
c_share = 100 * lg.iloc[1]["% of rows"] / 100
rep.fig(fig, "audit_log", f"{lg.iloc[1]['% of rows']:.2f}% of training rows are cancelled and {lg.iloc[2]['% of rows']:.2f}% diverted, which leaves {lg.iloc[-1]['% of rows']:.1f}% of rows as landed flights. Arrival delays above 600 minutes affect {lg.iloc[4]['% of rows']:.2f}% of rows and were kept: they are real long delays and the model must face them. {lg.iloc[6]['% of rows']:.2f}% have no tail number.", "1. Audit")
rep.result("train rows", len(tr)); rep.result("train landed flights", len(tv)); rep.result("late 15+ rate, training months %", round(100 * overall, 2))

# %% [markdown]
# **Note 1.1.** Extreme delays (the file contains a delay of more than 30 hours) are kept. Removing them would make the model look better than it is, because a real operations desk faces them.
#
# **Note 1.2.** Rows with no tail number cannot be chained. I keep them and let the chain columns be empty.

# %% [markdown]
# ## 2. Hypotheses, written before the charts
# **Why write them down:** if I see the chart first I will convince myself I expected it. A number written first can prove me wrong. Each gets a verdict below, computed from the data.
#
# * **H1 Build-up through the day.** The late rate rises with the scheduled hour between 06:00 and 21:59 (rank correlation of hour and rate above 0.7), and flights at 20:00 are late at least 1.5 times as often as flights at 07:00.
# * **H2 Aircraft carry their delay.** If the previous leg had landed 15+ minutes late by T-2h, this flight is late at least 2 times as often as when the previous leg landed on time.
# * **H3 Slack protects.** After a previous leg that left 30+ minutes late, flights with under 60 minutes of slack are later than flights with more than 120 minutes.
# * **H4 Hubs are different.** The late rate at the three hubs (ATL, ORD, DFW) differs from the national rate by at least 2 points.
# * **H5 Airlines differ a lot.** The gap between the best and worst big airline (more than 2% of flights) is at least 8 points.
# * **H6 Summer is worse than spring.** June to August has a higher late rate than March to May.
# * **H7 Cancellations come in storms.** The five worst days hold at least 20% of all cancellations in January to September.
# * **H8 Winter cancellations are weather.** In January and February, weather is the most common cancellation reason (more than 50%); in June to September the airline itself is.
# * **H9 Long flights absorb delay.** Flights over 1,500 miles land on average earlier relative to their departure delay than flights under 300 miles (by at least 5 minutes).
# * **H10 Late aircraft is the biggest cause.** Among flights 15+ late, "late aircraft" is the largest single cause by minutes (this reads the cause columns, which are leaks, only to describe the past).
# * **H11 Airport state is a strong clue.** Among the pre-departure features, delays seen at the airport in the last two hours give the highest single-column AUC for 'late 15+'.
# * **H12 Saturday is the best day.** The late rate is lowest on Saturday.

# %% [markdown]
# ## 3. The shape of the target

# %%
x = tv.ARRIVAL_DELAY
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9), layout="constrained")
b = np.r_[-60, np.arange(-30, 181, 5), 400]
ax[0].hist(x.clip(-60, 400), bins=b, weights=tv.w / 1e3, color=BLUE); ax[0].axvline(15, color=RED, ls="--"); ax[0].set_yscale("log")
ax[0].set_xlabel("arrival delay (minutes, clipped at -60 and 400)"); ax[0].set_ylabel("thousand flights (log scale)"); ax[0].set_title("Arrival delay: most flights are close to on time,\na long tail runs late", fontsize=10)
srt = tv.sort_values("ARRIVAL_DELAY", ascending=False); late_min = srt.ARRIVAL_DELAY.clip(lower=0) * srt.w
cum_fl = srt.w.cumsum() / srt.w.sum(); cum_min = late_min.cumsum() / late_min.sum()
ax[1].plot(100 * cum_fl, 100 * cum_min, color=RED); ax[1].plot([0, 100], [0, 100], "k:", lw=.8); ax[1].set_xlabel("% of flights, worst first"); ax[1].set_ylabel("% of all late minutes")
ax[1].set_title("A small group of flights\nholds most of the lateness", fontsize=10)
p95 = float(cum_min[cum_fl <= 0.05].iloc[-1]); med = float(np.average(x.clip(-60, 400), weights=tv.w)); p50 = float(x.median())
q = lambda a: float(np.quantile(x, a))
rep.fig(fig, "target_shape", f"The median flight lands {q(.5):.0f} minutes relative to schedule (negative means early); {100*overall:.1f}% land 15+ minutes late. The worst 5% of flights hold {100*p95:.0f}% of all late minutes. The 10th, 50th and 90th percentiles are {q(.1):.0f}, {q(.5):.0f} and {q(.9):.0f} minutes, a spread wide enough that a single number for 'minutes late' would hide most of the story, which is why I predict a range.", "2. Shape of the target")
rep.result("arrival delay p10", round(q(.1), 1)); rep.result("arrival delay p50", round(q(.5), 1)); rep.result("arrival delay p90", round(q(.9), 1))
rep.result("share of late minutes held by worst 5% of flights", round(100 * p95, 1))

# %% [markdown]
# ## 4. Time of day: does lateness build up?  (H1)

# %%
h = grp(tv[(tv.hour >= 5) & (tv.hour <= 23)], "hour")
fig, ax = plt.subplots(figsize=(10, 4)); ax2 = ax.twinx()
ax2.bar(h.index, h.w / 1e3, color=GREY, alpha=.35, width=.8); ax2.set_ylabel("thousand flights (bars)"); ax2.grid(False)
ax.fill_between(h.index, 100 * h.lo, 100 * h.hi, color=BLUE, alpha=.25); ax.plot(h.index, 100 * h.rate, "o-", color=BLUE)
ax.set_xlabel("scheduled departure hour"); ax.set_ylabel("% landing 15+ minutes late"); ax.set_zorder(2); ax.patch.set_visible(False); ax.set_title("Late rate by scheduled hour (band: 95% range)")
hh = h.loc[6:21]; rho = stats.spearmanr(hh.index, hh.rate)[0]; r7, r20 = h.rate.get(7, np.nan), h.rate.get(20, np.nan)
rep.fig(fig, "hour_curve", f"The late rate goes from {100*h.rate.loc[6:8].mean():.0f}% in the early morning to a peak of {100*h.rate.loc[12:23].max():.0f}% at {int(h.rate.loc[12:23].idxmax())}:00. Rank correlation of hour and rate between 06:00 and 21:59 is {rho:.2f}. At 20:00 the rate is {r20/r7:.1f} times the 07:00 rate.", "3. Time of day")
verdict("H1", (rho > .7) and (r20 / r7 >= 1.5), f"rank correlation {rho:.2f} (needed above 0.7); 20:00 rate {100*r20:.1f}% against 07:00 rate {100*r7:.1f}%, a ratio of {r20/r7:.2f} (needed 1.5).")
rep.result("H1 rank correlation hour vs rate", round(float(rho), 3)); rep.result("H1 ratio 20:00 to 07:00", round(float(r20 / r7), 2))

# %%
hd = tv[(tv.hour >= 5)].groupby(["dow", "hour"]).apply(lambda g: np.average(g.y15, weights=g.w) if g.w.sum() > 0 else np.nan).unstack()
fig, ax = plt.subplots(figsize=(11, 3.8))
sns.heatmap(100 * hd, ax=ax, cmap="rocket_r", cbar_kws={"label": "% late 15+"}, yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.set_xlabel("scheduled departure hour"); ax.set_ylabel(""); ax.set_title("Late rate by weekday and hour")
cell = hd.stack(); mx = cell.idxmax(); mn = cell.idxmin()
rep.fig(fig, "dow_hour_heat", f"Worst cell: {['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][mx[0]]} at {mx[1]}:00 with {100*cell.max():.0f}% late. Best cell: {['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][mn[0]]} at {mn[1]}:00 with {100*cell.min():.0f}%. Best-to-worst gap across hours (averaged over days) is {100*(hd.mean().max()-hd.mean().min()):.0f} points, across days {100*(hd.mean(axis=1).max()-hd.mean(axis=1).min()):.0f} points, so {'the hour of day' if (hd.mean().max()-hd.mean().min()) > (hd.mean(axis=1).max()-hd.mean(axis=1).min()) else 'the weekday'} moves the rate more.", "3. Time of day")

# %%
pc = tv[(tv.hour >= 5)].groupby("hour").ARRIVAL_DELAY.quantile([.1, .5, .9]).unstack()
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.fill_between(pc.index, pc[.1], pc[.9], color=BLUE, alpha=.25, label="10th to 90th percentile"); ax.plot(pc.index, pc[.5], "o-", color=BLUE, label="median"); ax.axhline(15, color=RED, ls="--", lw=1)
ax.set_xlabel("scheduled departure hour"); ax.set_ylabel("minutes late on arrival"); ax.legend(); ax.set_title("Minutes late through the day: the whole range shifts and widens")
rep.fig(fig, "hour_quantiles", f"The median stays near {pc[.5].min():.0f} to {pc[.5].max():.0f} minutes all day, but the 90th percentile grows from {pc[.9].loc[5:8].mean():.0f} minutes in the early morning to {pc[.9].loc[17:21].max():.0f} in the evening. The 10th-to-90th spread changes by {(pc[.9]-pc[.1]).loc[17:21].mean()-(pc[.9]-pc[.1]).loc[5:8].mean():+.0f} minutes between early morning and evening while the median changes by {pc[.5].loc[17:21].mean()-pc[.5].loc[5:8].mean():+.0f}; a range carries that information and a single number cannot.", "3. Time of day")

# %% [markdown]
# ## 5. Aircraft cascades  (H2, H3)
# **The idea.** One physical plane flies about 3 to 5 legs a day. If its first leg lands late, the next departure may leave late. I built, for every flight, what the same plane's *previous* leg had done **by T-2h**: whether it had landed (and its arrival delay), or at least left (its departure delay). **A catch:** at T-2h many previous legs are still airborne or not yet flown, so the cascade is only visible for part of the flights. I measure that first.

# %%
tv = tv.assign(slack_bin=pd.cut(tv.slack, [0, 45, 60, 90, 120, 180, 300, 721], right=False))
known = tv.groupby("slack_bin", observed=True).apply(lambda g: pd.Series({"landed": g.prev_arr_delay.notna().mean(), "left": g.prev_dep_delay.notna().mean(), "n": len(g)}))
fig, ax = plt.subplots(figsize=(9.5, 3.8)); w = .38; xx = np.arange(len(known))
ax.bar(xx - w / 2, 100 * known.landed, w, color=BLUE, label="previous leg had LANDED by T-2h"); ax.bar(xx + w / 2, 100 * known["left"], w, color=ORANGE, label="previous leg had LEFT by T-2h")
ax.set_xticks(xx); ax.set_xticklabels([str(i) for i in known.index], rotation=20); ax.set_xlabel("slack: scheduled minutes on the ground between the two legs"); ax.set_ylabel("% of flights"); ax.legend(fontsize=8)
ax.set_title("How often is the aircraft's earlier leg visible at T-2h?")
share_landed = float(tv.prev_arr_delay.notna().mean()); share_left = float(tv.prev_dep_delay.notna().mean()); share_chain = float(tv.slack.notna().mean())
rep.fig(fig, "chain_known", f"A previous leg exists for {100*share_chain:.0f}% of flights (the rest are the first flight of a plane's day or have a broken chain). By T-2h that leg had landed for only {100*share_landed:.0f}% of all flights and had at least left for {100*share_left:.0f}%. At the longest slack the earlier leg had landed for {100*known.landed.iloc[-1]:.0f}% of flights, at the shortest slack for {100*known.landed.iloc[0]:.0f}%.", "4. Aircraft cascades")
rep.result("share of flights with previous leg landed by T-2h %", round(100 * share_landed, 1)); rep.result("share of flights with previous leg left by T-2h %", round(100 * share_left, 1))

# %%
kb = tv[tv.prev_arr_delay.notna()].assign(pb=lambda d: pd.cut(d.prev_arr_delay, [-1e4, -10, 0, 15, 30, 60, 120, 1e4], right=False))
g = grp(kb, "pb")
fig, ax = plt.subplots(figsize=(9.5, 3.9))
ax.errorbar(range(len(g)), 100 * g.rate, yerr=[100 * (g.rate - g.lo), 100 * (g.hi - g.rate)], fmt="o-", color=BLUE, capsize=3)
ax.set_xticks(range(len(g))); ax.set_xticklabels([f"under {i.right:.0f}" if i.left < -1000 else f"{i.left:.0f}+" if i.right > 1000 else f"{i.left:.0f} to {i.right:.0f}" for i in g.index], rotation=20); ax.axhline(100 * overall, color=GREY, ls="--"); ax.set_xlabel("arrival delay of the aircraft's previous leg (landed before T-2h), minutes")
ax.set_ylabel("% of this flight landing 15+ late"); ax.set_title("Delay carried from the previous leg")
late_prev = kb[kb.prev_arr_delay >= 15]; ok_prev = kb[kb.prev_arr_delay < 15]
r_late, r_ok = wmean(late_prev, "y15") if len(late_prev) else np.nan, wmean(ok_prev, "y15")
ratio2 = r_late / r_ok
rep.fig(fig, "cascade_prev_arr", f"When the previous leg had landed 15+ minutes late, this flight is late {100*r_late:.0f}% of the time, against {100*r_ok:.0f}% after an on-time previous leg (ratio {ratio2:.2f}). The curve goes from {100*g.rate.iloc[0]:.0f}% after an early arrival to {100*g.rate.iloc[-1]:.0f}% after 120+ minutes ({'rising at every step' if (np.diff(g.rate.values) >= 0).all() else 'not rising at every step'}). Based on {len(kb):,} sample rows where the previous leg was known.", "4. Aircraft cascades")
verdict("H2", ratio2 >= 2, f"late rate {100*r_late:.1f}% after a late previous leg against {100*r_ok:.1f}% after an on-time one; ratio {ratio2:.2f} (needed 2).")
rep.result("H2 late-rate ratio after late vs on-time previous leg", round(float(ratio2), 2))

# %%
kd = tv[tv.prev_dep_delay.notna()].assign(db=lambda d: pd.cut(d.prev_dep_delay, [-1e4, 0, 15, 30, 60, 120, 1e4], right=False))
air = grp(kd[kd.prev_airborne == 1], "db"); gnd = grp(kd[kd.prev_airborne == 0], "db")
fig, ax = plt.subplots(figsize=(9.5, 3.9))
ax.plot(range(len(air)), 100 * air.rate, "o-", color=ORANGE, label="previous leg still airborne at T-2h"); ax.plot(range(len(gnd)), 100 * gnd.rate, "s-", color=BLUE, label="previous leg already landed")
ax.set_xticks(range(len(air))); ax.set_xticklabels([f"under {i.right:.0f}" if i.left < -1000 else f"{i.left:.0f}+" if i.right > 1000 else f"{i.left:.0f} to {i.right:.0f}" for i in air.index], rotation=20); ax.set_xlabel("departure delay of the previous leg (minutes), known because it had left"); ax.set_ylabel("% of this flight landing 15+ late"); ax.legend(); ax.set_title("Even an unfinished previous leg gives a warning")
rep.fig(fig, "cascade_prev_dep", f"A previous leg that left 60 to 120 minutes late while still airborne at T-2h is followed by a late arrival {100*air.rate.iloc[4]:.0f}% of the time, against {100*air.rate.iloc[0]:.0f}% when it left on time. This is the signal available earliest: it only needs the previous leg to have taken off.", "4. Aircraft cascades")

# %%
k3 = tv[(tv.prev_dep_delay >= 30) | tv.prev_arr_delay.ge(30)].copy()
k3["sl"] = pd.cut(k3.slack, [0, 60, 120, 1000], right=False, labels=["under 60", "60 to 120", "over 120"])
s3 = grp(k3, "sl"); s_lo, s_hi = s3.rate.get("under 60", np.nan), s3.rate.get("over 120", np.nan)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(s3.index.astype(str), 100 * s3.rate, yerr=[100 * (s3.rate - s3.lo), 100 * (s3.hi - s3.rate)], color=[RED, ORANGE, BLUE], capsize=4)
ax.set_xlabel("slack (scheduled minutes on the ground)"); ax.set_ylabel("% landing 15+ late"); ax.set_title("After a previous leg that ran 30+ minutes late")
rep.fig(fig, "slack_protects", f"After a previous leg 30+ minutes late, flights with under 60 minutes of slack are late {100*s_lo:.0f}% of the time, flights with 60 to 120 minutes {100*s3.rate.get('60 to 120', np.nan):.0f}%, and flights with more than 120 minutes {100*s_hi:.0f}%. Sample rows per bar: {', '.join(f'{int(v)}' for v in s3.n)}.", "4. Aircraft cascades")
verdict("H3", s_lo > s_hi, f"under 60 minutes of slack: {100*s_lo:.1f}% late; over 120 minutes: {100*s_hi:.1f}% late.")
rep.result("H3 late rate, slack under 60 vs over 120 (points apart)", round(float(100 * (s_lo - s_hi)), 2))

# %%
cp = tv[tv.chain_pos.notna()].assign(cp=lambda d: d.chain_pos.clip(upper=5).astype(int))
c1 = grp(cp, "cp"); md = cp.groupby("cp").apply(lambda g: np.average(g.ARRIVAL_DELAY.clip(-60, 300), weights=g.w))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
ax[0].plot(c1.index, 100 * c1.rate, "o-", color=BLUE); ax[0].set_xlabel("leg number in the aircraft's day (0 = first)"); ax[0].set_ylabel("% landing 15+ late"); ax[0].set_title("Late rate by position in the day")
ax[1].plot(md.index, md.values, "o-", color=RED); ax[1].set_xlabel("leg number in the aircraft's day (0 = first)"); ax[1].set_ylabel("average minutes late (clipped -60 to 300)"); ax[1].set_title("Average lateness by position in the day")
rep.fig(fig, "chain_position", f"The late rate is {100*c1.rate.iloc[0]:.0f}% for a plane's first flight of the day and {100*c1.rate.iloc[-1]:.0f}% from the fifth leg on. The position is known from the schedule weeks ahead, so it is available at T-2h at no cost.", "4. Aircraft cascades")

# %% [markdown]
# ## 6. Airports, airlines and hubs  (H4, H5)

# %%
al_g = grp(tv, "AIRLINE"); al_g["name"] = [AL.get(a, a) for a in al_g.index]; al_g = al_g.sort_values("rate")
big = al_g[al_g.w / al_g.w.sum() > 0.02]
fig, ax = plt.subplots(figsize=(9, 4.3))
ax.barh(al_g.name, 100 * al_g.rate, xerr=[100 * (al_g.rate - al_g.lo), 100 * (al_g.hi - al_g.rate)], color=BLUE, capsize=2); ax.axvline(100 * overall, color=RED, ls="--")
ax.set_xlabel("% landing 15+ minutes late (red line: all flights)"); ax.set_title("Late rate by airline")
gap = float(100 * (big.rate.max() - big.rate.min()))
rep.fig(fig, "airline_rates", f"Among airlines with over 2% of flights the late rate runs from {100*big.rate.min():.0f}% ({big.name.iloc[0]}) to {100*big.rate.max():.0f}% ({big.name.iloc[-1]}), a gap of {gap:.1f} points. Bars show 95% ranges.", "5. Airports and airlines")
verdict("H5", gap >= 8, f"best-to-worst gap among big airlines is {gap:.1f} points (needed 8).")
rep.result("H5 gap between best and worst big airline (points)", round(gap, 2))

# %%
ah = tv[(tv.hour >= 5)].groupby(["AIRLINE", "hour"]).apply(lambda g: pd.Series({"rate": np.average(g.y15, weights=g.w), "n": len(g)})).reset_index()
piv = ah[ah.n >= (5 if SMOKE else 30)].pivot(index="AIRLINE", columns="hour", values="rate").loc[al_g.index[::-1]]
fig, ax = plt.subplots(figsize=(11, 3.9)); sns.heatmap(100 * piv, ax=ax, cmap="rocket_r", cbar_kws={"label": "% late 15+"}, yticklabels=[AL.get(a, a)[:22] for a in piv.index])
ax.set_xlabel("scheduled departure hour"); ax.set_ylabel(""); ax.set_title("The airline-by-hour table: the simple rule I will have to beat")
cellv = piv.stack()
rep.fig(fig, "airline_hour_rule", f"This grid is the baseline rule: predict each cell's average. Its cells run from {100*cellv.min():.0f}% to {100*cellv.max():.0f}% late. White gaps are airline-hour pairs with too few flights. Any model has to beat this lookup table before it is worth building.", "5. Airports and airlines")

# %%
ap = grp(tv, "origin"); ap = ap.join(airports.set_index("IATA_CODE")[["AIRPORT", "CITY", "LATITUDE", "LONGITUDE"]])
top = ap.sort_values("w", ascending=False).head(30).sort_values("rate")
fig, ax = plt.subplots(figsize=(9, 6.5))
ax.barh(top.index.astype(str), 100 * top.rate, color=[RED if i in HUBS else BLUE for i in top.index], xerr=[100 * (top.rate - top.lo), 100 * (top.hi - top.rate)], capsize=2)
ax.axvline(100 * overall, color="k", ls="--", lw=1); ax.set_xlabel("% landing 15+ late (departing from this airport)"); ax.set_title("30 busiest departure airports (red: the three sampled hubs)")
hubr = grp(tv[tv.origin.astype(str).isin(HUBS)], "origin_hub").rate.iloc[0]; nonhub = grp(tv[~tv.origin.astype(str).isin(HUBS)], "origin_hub").rate.iloc[0]
rep.fig(fig, "airport_rates", f"Among the 30 busiest airports the late rate runs from {100*top.rate.min():.0f}% ({top.rate.idxmin()}) to {100*top.rate.max():.0f}% ({top.rate.idxmax()}). The three hubs together run {100*hubr:.1f}% against {100*nonhub:.1f}% for all other departures.", "5. Airports and airlines")
verdict("H4", abs(hubr - overall) >= .02, f"hubs {100*hubr:.1f}% against all-flight {100*overall:.1f}%, a difference of {100*(hubr-overall):+.1f} points (needed 2 in either direction).")
rep.result("H4 hub late rate %", round(100 * float(hubr), 2)); rep.result("H4 non-hub late rate %", round(100 * float(nonhub), 2))

# %%
mp = ap.dropna(subset=["LATITUDE", "LONGITUDE"]); mp = mp[mp.w > mp.w.quantile(.5)]
fig, ax = plt.subplots(figsize=(10, 5.2))
sc = ax.scatter(mp.LONGITUDE, mp.LATITUDE, s=mp.w / mp.w.max() * 700 + 15, c=100 * mp.rate, cmap="rocket_r", edgecolor="k", lw=.4, alpha=.9)
plt.colorbar(sc, ax=ax, label="% late 15+"); ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title("Late rate by departure airport (bubble size = flights)")
if not SMOKE: ax.set_xlim(-130, -65); ax.set_ylim(23, 50)
eastern = mp[mp.LONGITUDE > -90].rate.mean(); western = mp[mp.LONGITUDE <= -90].rate.mean()
rep.fig(fig, "airport_map", f"Mapped busy airports east of 90 degrees west average {100*eastern:.0f}% late and those west of it {100*western:.0f}%. Airports with missing coordinates in the airports file are left out ({int(ap.LATITUDE.isna().sum())} of {len(ap)}).", "5. Airports and airlines")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
a2 = ap[ap.w > ap.w.quantile(.3)]
ax[0].scatter(a2.w / 1e3, 100 * a2.rate, c=[RED if i in HUBS else BLUE for i in a2.index], s=18); ax[0].set_xscale("log")
ax[0].set_xlabel("flights per year in the file (thousand, log scale)"); ax[0].set_ylabel("% late 15+"); ax[0].set_title("Do busier airports run later?")
rho_v = stats.spearmanr(a2.w, a2.rate)[0]
conc = tv.groupby(["origin", "AIRLINE"], observed=True).w.sum().groupby(level=0).apply(lambda s: s.max() / s.sum())
a3 = ap.join(conc.rename("top_airline_share")).dropna(subset=["top_airline_share"]); a3 = a3[a3.w > a3.w.quantile(.3)]
ax[1].scatter(100 * a3.top_airline_share, 100 * a3.rate, c=[RED if i in HUBS else BLUE for i in a3.index], s=18); ax[1].set_xlabel("share of the airport's flights run by its biggest airline (%)"); ax[1].set_ylabel("% late 15+"); ax[1].set_title("Do airline hubs run later?")
rho_c = stats.spearmanr(a3.top_airline_share, a3.rate)[0]
rep.fig(fig, "volume_concentration", f"Across {len(a2)} busy airports, rank correlation of yearly volume and late rate is {rho_v:.2f}. For airlines' dominance of an airport (share held by its biggest carrier) the rank correlation with late rate is {rho_c:.2f}. Correlation of this kind cannot show a cause.", "5. Airports and airlines")

# %%
ob = tv.assign(is_hub=tv.origin.astype(str).isin(HUBS)); ds = ob.groupby(["AIRLINE", "is_hub"], observed=True).apply(lambda g: pd.Series({"rate": np.average(g.y15, weights=g.w), "n": len(g)})).unstack()
ds = ds[(ds["n"].min(axis=1) >= (5 if SMOKE else 100))].dropna()
ds = ds.sort_values(("rate", True))
fig, ax = plt.subplots(figsize=(8, 4.4))
for i, (a, r) in enumerate(ds.iterrows()):
    ax.plot([100 * r[("rate", False)], 100 * r[("rate", True)]], [i, i], color=GREY, lw=2); ax.plot(100 * r[("rate", False)], i, "o", color=BLUE); ax.plot(100 * r[("rate", True)], i, "o", color=RED)
ax.set_yticks(range(len(ds))); ax.set_yticklabels([AL.get(a, a) for a in ds.index]); ax.set_xlabel("% late 15+"); ax.plot([], [], "o", color=BLUE, label="departing elsewhere"); ax.plot([], [], "o", color=RED, label="departing from ATL, ORD or DFW"); ax.legend(fontsize=8)
ax.set_title("Same airline, hub against rest")
dif = 100 * (ds[("rate", True)] - ds[("rate", False)])
rep.fig(fig, "airline_hub_dumbbell", f"For the same airline, a departure from one of the three hubs is late {dif.mean():+.1f} points more than a departure elsewhere on average (range {dif.min():+.1f} to {dif.max():+.1f} across the {len(ds)} airlines with enough flights in both groups). Comparing within an airline removes the difference between airlines.", "5. Airports and airlines")

# %%
topo = ap.sort_values("w", ascending=False).head(15).index.astype(str); topd = tv.assign(d=tv.dest.astype(str), o=tv.origin.astype(str))
topd = topd[topd.o.isin(topo) & topd.d.isin(topo)]
rg = topd.groupby(["o", "d"]).apply(lambda g: pd.Series({"rate": np.average(g.y15, weights=g.w), "n": len(g)})).reset_index()
rg = rg[rg.n >= (3 if SMOKE else 25)]
pv = rg.pivot(index="o", columns="d", values="rate").reindex(index=topo, columns=topo)
fig, ax = plt.subplots(figsize=(9, 7)); sns.heatmap(100 * pv, ax=ax, cmap="rocket_r", cbar_kws={"label": "% late 15+"}, annot=len(topo) <= 12, fmt=".0f")
ax.set_xlabel("destination"); ax.set_ylabel("origin"); ax.set_title("Late rate on the routes between the 15 busiest airports")
cells = pv.stack()
rep.fig(fig, "route_heat", f"On the {len(cells)} routes with enough flights between the 15 busiest airports the late rate runs from {100*cells.min():.0f}% ({'-'.join(cells.idxmin())}) to {100*cells.max():.0f}% ({'-'.join(cells.idxmax())}). Blank cells have fewer than {25 if not SMOKE else 3} sample rows. The spread of the origin (row) averages is {100*pv.mean(axis=1).std():.1f} points against {100*pv.mean(axis=0).std():.1f} for the destination (column) averages, so {'origin' if pv.mean(axis=1).std() > pv.mean(axis=0).std() else 'destination'} varies more.", "5. Airports and airlines")

# %% [markdown]
# ## 7. Season, weekday and holidays  (H6, H12)

# %%
mo = grp(tv, "MONTH"); cm = tr.groupby("MONTH").apply(lambda g: np.average(g.canc, weights=g.w))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(mo.index, 100 * mo.rate, "o-", color=BLUE); ax[0].fill_between(mo.index, 100 * mo.lo, 100 * mo.hi, color=BLUE, alpha=.2); ax[0].set_xlabel("month"); ax[0].set_ylabel("% landing 15+ late"); ax[0].set_title("Late rate by month")
ax[1].bar(cm.index, 100 * cm.values, color=RED); ax[1].set_xlabel("month"); ax[1].set_ylabel("% of flights cancelled"); ax[1].set_title("Cancellation rate by month")
summer = wmean(tv[tv.MONTH.isin([6, 7, 8])], "y15"); spring = wmean(tv[tv.MONTH.isin([3, 4, 5])], "y15")
rep.fig(fig, "month_profile", f"Late rate by month runs from {100*mo.rate.min():.0f}% (month {mo.rate.idxmin()}) to {100*mo.rate.max():.0f}% (month {mo.rate.idxmax()}). Cancellations peak in month {cm.idxmax()} at {100*cm.max():.1f}% of flights and fall to {100*cm.min():.2f}% in month {cm.idxmin()}.", "6. Season and calendar")
verdict("H6", summer > spring, f"June to August {100*summer:.1f}% late against March to May {100*spring:.1f}%, a difference of {100*(summer-spring):+.1f} points.")
rep.result("H6 summer minus spring late rate (points)", round(100 * float(summer - spring), 2))

# %%
cal = tv.groupby("doy").apply(lambda g: np.average(g.y15, weights=g.w) if g.w.sum() > 0 else np.nan)
wk = pd.DataFrame({"r": cal}); wk["week"] = (wk.index + 3) // 7; wk["dow"] = (wk.index + 3) % 7
pvt = wk.pivot(index="dow", columns="week", values="r")
fig, ax = plt.subplots(figsize=(13, 3)); sns.heatmap(100 * pvt, ax=ax, cmap="rocket_r", cbar_kws={"label": "% late 15+"}, yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], xticklabels=4)
ax.set_xlabel("week of the year (0 = first week of January)"); ax.set_ylabel(""); ax.set_title("Late rate for every day of January to September")
best_d = cal.idxmax(); dtes = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(best_d))
rep.fig(fig, "calendar_heat", f"Day by day the late rate runs from {100*cal.min():.0f}% to {100*cal.max():.0f}%; the worst day is {dtes:%d %b} ({100*cal.max():.0f}%). Neighbouring days look alike, so a random split of flights would put the same bad day on both sides of the train-test line.", "6. Season and calendar")

# %%
dw = grp(tv, "dow"); dn = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7))
ax[0].bar(dn, 100 * dw.rate, yerr=[100 * (dw.rate - dw.lo), 100 * (dw.hi - dw.rate)], color=[RED if i == dw.rate.idxmin() else BLUE for i in dw.index], capsize=3); ax[0].set_ylim(100 * dw.lo.min() * .9, 100 * dw.hi.max() * 1.05)
ax[0].set_ylabel("% landing 15+ late"); ax[0].set_title("Late rate by weekday (red: lowest)")
hol = tv[tv.days_to_holiday <= 7].groupby("days_to_holiday").apply(lambda g: np.average(g.y15, weights=g.w))
ax[1].plot(hol.index, 100 * hol.values, "o-", color=BLUE); ax[1].set_xlabel("days from the nearest holiday (Jan 1, May 25, Jul 4, Sep 7)"); ax[1].set_ylabel("% late 15+"); ax[1].set_title("Around holidays")
rep.fig(fig, "weekday_holiday", f"Lowest weekday: {dn[dw.rate.idxmin()]} ({100*dw.rate.min():.1f}%), highest: {dn[dw.rate.idxmax()]} ({100*dw.rate.max():.1f}%). On a holiday itself the rate is {100*hol.iloc[0]:.1f}% against {100*hol.iloc[-1]:.1f}% a week away.", "6. Season and calendar")
verdict("H12", dw.rate.idxmin() == 5, f"the lowest weekday is {dn[dw.rate.idxmin()]} ({100*dw.rate.min():.1f}%); Saturday is at {100*dw.rate.loc[5]:.1f}%.")

# %% [markdown]
# ## 8. Cancellations as their own question  (H7, H8)
# Cancellations are rare, and weather drives a big share. They need different thinking: the useful number is how many true cancellations a team finds among the flights it decides to watch, and no average accuracy can show that.

# %%
daily = tr.groupby("doy").apply(lambda g: pd.Series({"canc": g.w[g.canc == 1].sum(), "flights": g.w.sum()}))
daily["date"] = pd.Timestamp("2015-01-01") + pd.to_timedelta(daily.index, unit="D")
top5 = daily.canc.nlargest(5); top5_share = float(top5.sum() / daily.canc.sum())
fig, ax = plt.subplots(figsize=(12, 3.8)); ax.bar(daily.date, daily.canc / 1e3, color=GREY, width=1)
ax.bar(daily.date[top5.index], top5.values / 1e3, color=RED, width=1.6); ax.set_ylabel("cancelled flights per day (thousand, weighted)"); ax.set_title("Cancellations per day, January to September")
for j, i in enumerate(sorted(top5.index[:3])): ax.annotate(f"{daily.date[i]:%d %b}", (daily.date[i], daily.canc[i] / 1e3), xytext=((-4, 4, 4)[j], (2, 12, 2)[j]), ha=("right", "left", "left")[j], textcoords="offset points", fontsize=8)
ax.margins(y=.12)
rep.fig(fig, "cancel_daily", f"The five worst days hold {100*top5_share:.0f}% of all cancellations in January to September ({', '.join(f'{d:%d %b}' for d in daily.date[top5.index])}), while there are {len(daily)} days. Cancellations arrive in a handful of storm events.", "7. Cancellations")
verdict("H7", top5_share >= .2, f"the five worst days hold {100*top5_share:.1f}% of cancellations (needed 20%).")
rep.result("H7 share of cancellations on the 5 worst days %", round(100 * float(top5_share), 1))

# %%
rs = tr[tr.canc == 1].assign(reason=lambda d: d.CANCELLATION_REASON.astype(str).map({"A": "airline", "B": "weather", "C": "air system", "D": "security"}).fillna("unknown"))
rm = rs.groupby(["MONTH", "reason"]).w.sum().unstack(fill_value=0); rm = rm.div(rm.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(9.5, 3.9)); rm.plot.bar(stacked=True, ax=ax, rot=0, color=[BLUE, ORANGE, GREY, RED, "#59a14f"][:rm.shape[1]], width=.8)
ax.set_xlabel("month"); ax.set_ylabel("share of cancellations"); ax.legend(fontsize=8, ncol=4, loc="lower center"); ax.set_title("Why flights were cancelled")
ws = float(rm.loc[[1, 2], "weather"].mean()) if "weather" in rm else np.nan
sm = rm.loc[[m for m in (6, 7, 8, 9) if m in rm.index]]; lead_sum = sm.idxmax(axis=1).mode().iloc[0]
rep.fig(fig, "cancel_reasons", f"In January and February weather is {100*ws:.0f}% of cancellations on average. In June to September the most common reason is '{lead_sum}' ({100*sm[lead_sum].mean():.0f}% on average).", "7. Cancellations")
verdict("H8", (ws > .5) and (lead_sum == "airline"), f"weather share in January-February {100*ws:.1f}% (needed above 50%); main summer reason: {lead_sum}.")

# %%
jf = tr[tr.MONTH.isin([1, 2])]; cj = grp(jf, "origin", "canc"); cj = cj[cj.n >= (5 if SMOKE else 300)].sort_values("rate", ascending=False).head(15).iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
ax[0].barh(cj.index.astype(str), 100 * cj.rate, color=RED); ax[0].set_xlabel("% of flights cancelled, Jan-Feb"); ax[0].set_title("Worst airports in the winter storms")
cb = pd.cut(tr.origin_cancel_today, [-.001, 0, .02, .05, .15, 1.0]); cs = tr.assign(cb=cb).groupby("cb", observed=True).apply(lambda g: pd.Series({"rate": np.average(g.canc, weights=g.w), "n": len(g)}))
ax[1].bar(range(len(cs)), 100 * cs.rate, color=BLUE); ax[1].set_xticks(range(len(cs))); ax[1].set_xticklabels([str(i) for i in cs.index], rotation=20)
ax[1].set_xlabel("share of earlier flights today at the same airport already cancelled (known at T-2h)"); ax[1].set_ylabel("% of this flight cancelled"); ax[1].set_title("Does the day so far warn us?")
rep.fig(fig, "cancel_airports_signal", f"In January and February the worst airport is {cj.index[-1]} with {100*cj.rate.iloc[-1]:.1f}% of departures cancelled. Where {100*cs.index[-1].left:.0f}% or more of the airport's earlier flights that day were already cancelled, this flight is cancelled {100*cs.rate.iloc[-1]:.0f}% of the time, against {100*cs.rate.iloc[0]:.2f}% when none were.", "7. Cancellations")

# %% [markdown]
# ## 9. Distance and causes  (H9, H10)

# %%
db = pd.cut(tv.DISTANCE, [0, 300, 600, 1000, 1500, 2500, 6000]); tv["db"] = db
rec = tv.groupby("db", observed=True).apply(lambda g: pd.Series({"dep": np.average(g.DEPARTURE_DELAY.clip(-60, 300), weights=g.w), "arr": np.average(g.ARRIVAL_DELAY.clip(-60, 300), weights=g.w), "n": len(g)}))
rec["diff"] = rec.arr - rec.dep
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.bar([str(i) for i in rec.index], rec["diff"], color=[BLUE if v < 0 else RED for v in rec["diff"]])
ax.axhline(0, color="k", lw=.8); ax.set_xlabel("distance (miles)"); ax.set_ylabel("average arrival delay minus departure delay (min)"); ax.set_title("Minutes recovered in the air")
lo_d, hi_d = float(rec["diff"].iloc[0]), float(rec["diff"].iloc[-2:].mean()) if len(rec) > 4 else float(rec["diff"].iloc[-1])
long_d = rec["diff"].iloc[4] if len(rec) > 4 else rec["diff"].iloc[-1]
rep.fig(fig, "air_recovery", f"Flights under 300 miles land {lo_d:+.1f} minutes relative to their departure delay and flights over 1,500 miles {float(rec['diff'].iloc[-2:].mean()):+.1f} minutes.", "8. Distance and causes")
gap9 = lo_d - float(rec["diff"].iloc[-2:].mean())
verdict("H9", gap9 >= 5, f"the difference between short and long flights is {gap9:.1f} minutes (needed 5).")

# %%
lt = tv[tv.y15 == 1]; cs_ = ["LATE_AIRCRAFT_DELAY", "AIRLINE_DELAY", "AIR_SYSTEM_DELAY", "WEATHER_DELAY", "SECURITY_DELAY"]
tot = pd.Series({c: float((lt[c].fillna(0) * lt.w).sum()) for c in cs_}); tot_share = tot / tot.sum()
byh = lt[(lt.hour >= 5)].groupby("hour").apply(lambda g: pd.Series({c: (g[c].fillna(0) * g.w).sum() for c in cs_})); byh = byh.div(byh.sum(axis=1), axis=0)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
ax[0].bar([c.replace("_DELAY", "").replace("_", " ").lower() for c in cs_], 100 * tot_share.values, color=[RED, BLUE, ORANGE, GREY, "#59a14f"]); ax[0].set_ylabel("% of all late minutes (flights 15+ late)"); ax[0].tick_params(axis="x", rotation=25); ax[0].set_title("Minutes by reported cause")
byh.plot.area(ax=ax[1], color=[RED, BLUE, ORANGE, GREY, "#59a14f"], legend=False, alpha=.85); ax[1].set_xlabel("scheduled departure hour"); ax[1].set_ylabel("share of late minutes"); ax[1].set_title("Cause mix through the day")
top_cause = tot_share.idxmax()
rep.fig(fig, "causes", f"Reported causes (read only to describe the past, they are leaks for modelling): {top_cause.replace('_DELAY','').replace('_',' ').lower()} is the largest single cause with {100*tot_share.max():.0f}% of late minutes. Late aircraft takes {100*tot_share['LATE_AIRCRAFT_DELAY']:.0f}% overall and {100*byh['LATE_AIRCRAFT_DELAY'].loc[5:8].mean():.0f}% in the early morning against {100*byh['LATE_AIRCRAFT_DELAY'].loc[17:21].mean():.0f}% in the evening.", "8. Distance and causes")
verdict("H10", top_cause == "LATE_AIRCRAFT_DELAY", f"largest cause is {top_cause} with {100*tot_share.max():.1f}% of late minutes; late aircraft has {100*tot_share['LATE_AIRCRAFT_DELAY']:.1f}%.")
rep.result("share of late minutes reported as late aircraft %", round(100 * float(tot_share["LATE_AIRCRAFT_DELAY"]), 1))

# %% [markdown]
# ## 10. Screening the pre-departure features  (H11)
# **Why:** before building models, see which allowed columns carry signal one at a time (AUC alone) and which are close cousins (correlation). Only training months, only landed flights.

# %%
num = [f for f in FEATS if f not in ("airline", "origin", "dest")]
uni = []
for f in num:
    x = tv[f]; m = x.notna()
    if m.sum() > 100 and x[m].nunique() > 1:
        a = wauc(tv.y15[m], x[m], tv.w[m]); uni.append((f, max(a, 1 - a), a, 100 * m.mean()))
uni = pd.DataFrame(uni, columns=["feature", "auc", "raw_auc", "pct_known"]).sort_values("auc")
grp_of = {f: g for g, fs in GROUPS.items() for f in fs}
colr = {"schedule": BLUE, "airport state": ORANGE, "aircraft chain": RED}
fig, ax = plt.subplots(figsize=(9, 6.5)); ax.barh(uni.feature, uni.auc, color=[colr[grp_of[f]] for f in uni.feature]); ax.axvline(.5, color="k", lw=.8); ax.set_xlim(.45, max(.75, uni.auc.max() + .03))
for i, (v, k) in enumerate(zip(uni.auc, uni.pct_known)): ax.text(v, i, f" {v:.2f}  (known for {k:.0f}%)", va="center", fontsize=8)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=g) for g, c in colr.items()], loc="lower right"); ax.set_xlabel("AUC alone for 'lands 15+ late' (flipped above 0.5, computed where the feature is known)"); ax.set_title("Each allowed feature on its own")
best_f = uni.iloc[-1]; state_best = uni[uni.feature.isin(AIRPORT)].iloc[-1]
rep.fig(fig, "feature_auc", f"The strongest single feature is {best_f.feature} (AUC {best_f.auc:.2f}, known for {best_f.pct_known:.0f}% of flights). The best airport-state feature is {state_best.feature} ({state_best.auc:.2f}); the best aircraft-chain feature is {uni[uni.feature.isin(CASCADE)].iloc[-1].feature} ({uni[uni.feature.isin(CASCADE)].iloc[-1].auc:.2f}). Schedule columns alone reach at most {uni[uni.feature.isin(SCHEDULE)].auc.max():.2f}.", "9. Feature screening")
verdict("H11", best_f.feature in AIRPORT, f"the best single feature is {best_f.feature} (AUC {best_f.auc:.3f}); best airport-state feature {state_best.feature} ({state_best.auc:.3f}).")
rep.result("best single pre-departure feature", best_f.feature); rep.result("best single pre-departure feature AUC", round(float(best_f.auc), 3))

# %%
sm_ = tv.sample(min(len(tv), 30000), random_state=SEED)
mi_cols = [f for f in num if sm_[f].notna().mean() > 0.01]
mi = pd.Series(mutual_info_classif(sm_[mi_cols].fillna(-999), sm_.y15, random_state=SEED), index=mi_cols).sort_values()
corr = tv[mi_cols].corr(method="spearman")
fig, ax = plt.subplots(1, 2, figsize=(13, 5.8))
ax[0].barh(mi.index, mi.values, color=[colr[grp_of[f]] for f in mi.index]); ax[0].set_xlabel("mutual information with 'late 15+' (nats)"); ax[0].set_title("Mutual information (no straight-line assumption)")
sns.heatmap(corr, ax=ax[1], cmap="vlag", center=0, vmin=-1, vmax=1, xticklabels=True, yticklabels=True, cbar_kws={"label": "rank correlation"}); ax[1].set_title("Which features move together?")
ax[1].tick_params(labelsize=7)
cc = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack(); pair = cc.abs().idxmax()
rep.fig(fig, "feature_mi_corr", f"By mutual information the top features are {', '.join(mi.index[-3:][::-1])}. The most tightly linked pair is {pair[0]} and {pair[1]} (rank correlation {cc[pair]:+.2f}).", "9. Feature screening")

# %% [markdown]
# ## 11. What the questions tell me to do next
# The verdicts above are stored in `results.json` and quoted in the notebook text. In notebook 02 I use them as follows:
# * **Baseline to beat:** the airline-by-hour table (section 6), since the hour and airline effects are the clearest in the data.
# * **Three feature groups** (schedule, airport state, aircraft chain) get tested one at a time, so each group has to earn its place.
# * **Two targets:** late 15+ (classification) and minutes late with a range (quantiles), plus a rare-event model for cancellations.
# * **Time-ordered folds by whole months**, because storms hit everything on one day.

# %%
print("figures so far:", rep.count())
