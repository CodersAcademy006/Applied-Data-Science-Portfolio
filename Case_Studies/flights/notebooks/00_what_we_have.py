# %% [markdown]
# # 2015 US flights, part 0: what exists, and when does it exist?
#
# **The question.** About 5.8 million domestic flights in 2015. A flight is on the schedule weeks ahead. Two hours before it leaves, an airline operations desk has to decide: rebook people, hold a gate, add a crew? To decide, they want to know **will this flight land 15 or more minutes late, and by how many minutes?** I also look at cancellations as their own, rarer question.
#
# **The rule that shapes everything: the moment of prediction.** I pick one moment, **2 hours before the scheduled departure** (call it T-2h), and I only allow a model to see what exists at that moment. This file has many columns that are filled in *after* the flight (taxi time, departure delay, the cause of the delay). A model that reads them looks brilliant and is useless. So before any chart I list every column and say when it exists.
#
# **How I read the data in this notebook**
# 1. Draw the timeline of one flight and mark which columns appear when.
# 2. Eyeball real rows, units and empty cells. Note what looks odd.
# 3. Airport codes that turn into numbers part way through the year (a junk-code problem) and how I repaired them.
# 4. How the working sample was drawn and whether its weights recover the true totals.
# 5. The leak table, with proof of how much a late column cheats.
#
# **Words I use**
# * **Delay of 15+ minutes**: the US government's own line for a "delayed" flight. I use arrival delay (landing minus scheduled landing) because that is what a passenger feels.
# * **Tail number**: the registration of one physical aircraft. The same plane flies several legs a day, so one late leg can make the next leg late. I call that a **delay cascade**.
# * **Weight**: how many real flights one sample row stands for (1 for the three hub airports, 20 for the rest). Explained in section 4.
# * **AUC**: the chance that a randomly chosen late flight gets a higher score than a randomly chosen on-time flight. 0.5 is a coin flip, 1.0 is perfect.
# * **Leak**: a column that holds the answer, or something that only exists once the answer is known.
#
# **A rule I keep:** the last two months (November and December) are the final exam. Here I only count their rows. I never look at their delays until notebook 03.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from reportkit import Report, stage
from data import SMOKE, SAMPLE, POP, JUNK, AIRPORTS_F, AIRLINES_F, HUBS, LEAD, RATE
from features import prepare, LEAK_TABLE, LATE_COLS
from models import wauc
pd.set_option("display.width", 170, "display.max_columns", 40, "display.max_colwidth", 70)
sns.set_palette("deep")
rep = Report("/tmp/flights_smoke" if SMOKE else PROJ)
SPLIT_COL = {"train": "#4c78a8", "tune": "#f58518", "exam": "#b0b0b0"}
print("smoke (made-up frame)" if SMOKE else "full sample", "| reading", SAMPLE.name)
with stage("load", 900):
    df = prepare(pd.read_parquet(SAMPLE)); pop = json.loads(POP.read_text())
    junk = pd.read_parquet(JUNK); airports = pd.read_parquet(AIRPORTS_F); airlines = pd.read_parquet(AIRLINES_F)
dev = df[df.split != "exam"]                      # everything that looks at delays uses these months only
print(f"{len(df):,} sample rows stand for {pop['rows']:,} flights; development months (Jan-Oct): {len(dev):,} rows")

# %% [markdown]
# ## 1. One flight on a timeline: what exists when
# **Why draw it:** the whole project rests on this picture. Anything to the right of the red line is a leak.

# %%
fig, ax = plt.subplots(figsize=(12, 4.2))
ev = [(-14 * 24 * 60, "schedule published\n(weeks ahead)"), (-LEAD, f"T-2h\nPREDICT HERE"), (0, "scheduled\ndeparture"),
      (25, "pushback\n(DEPARTURE_DELAY)"), (45, "wheels off\n(TAXI_OUT, WHEELS_OFF)"), (200, "wheels on / landing\n(ARRIVAL_DELAY)"), (260, "cause reported\n(5 delay-cause columns)")]
xs = [-420, -LEAD, 0, 40, 95, 235, 300]; ys = [0.2, -0.2, 0.2, -0.2, 0.5, -0.2, 0.2]
ax.hlines(0, -450, 330, color="#999", lw=2)
for x, y, (_, lab) in zip(xs, ys, ev):
    ax.plot([x], [0], "o", color="#c0504d" if x > -LEAD else "#4c78a8", ms=11, zorder=3)
    if abs(y) > .3: ax.plot([x, x], [0, y], color="#bbb", lw=.8)
    ax.text(x, y, lab, ha="center", va="bottom" if y > 0 else "top", fontsize=9, bbox=dict(fc="white", ec="none", alpha=.85, pad=1.5), zorder=4)
ax.axvline(-LEAD, color="#c0504d", lw=2, ls="--"); ax.axvspan(-450, -LEAD, color="#4c78a8", alpha=.07); ax.axvspan(-LEAD, 330, color="#c0504d", alpha=.07)
ax.text(-440, 0.92, "allowed: schedule, the aircraft's earlier legs that\nhave already landed, delays already seen at the airport", fontsize=9, color="#2c5a8a", va="top")
ax.text(-90, -0.72, "forbidden: everything the flight itself produces", fontsize=9, color="#a03030", va="bottom")
ax.set_ylim(-0.75, 0.95); ax.set_xlim(-450, 330); ax.set_yticks([]); ax.set_xticks([]); ax.grid(False)
for s in ("left", "bottom"): ax.spines[s].set_visible(False)
ax.set_title("A flight's timeline (not to scale) and the moment I predict")
rep.fig(fig, "timeline", f"The prediction moment is {LEAD} minutes before scheduled departure. Left of the dashed line: the schedule, earlier legs of the same plane that had already landed, and delays already seen at the airport. Right of it: pushback, taxi, take-off, landing and the delay causes. None of those may reach a model.", "0. The moment of prediction")

# %% [markdown]
# ## 2. First look at the rows
# **Why:** read some real rows before any chart, so every later rule has a reason I can point to. I write what I notice as **Note** lines.

# %%
raw_view = ["MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "TAIL_NUMBER", "origin_raw", "dest_raw", "SCHEDULED_DEPARTURE", "DEPARTURE_TIME", "DEPARTURE_DELAY",
            "TAXI_OUT", "SCHEDULED_TIME", "DISTANCE", "SCHEDULED_ARRIVAL", "ARRIVAL_DELAY", "CANCELLED", "CANCELLATION_REASON", "LATE_AIRCRAFT_DELAY", "w"]
dev[raw_view].sample(10, random_state=3).sort_values(["MONTH", "DAY"])

# %%
dev[raw_view].dtypes.to_frame("type").join(dev[raw_view].isna().sum().rename("empty cells")).T

# %% [markdown]
# **Note 1.** Times like `SCHEDULED_DEPARTURE` are clock digits (HHMM), which are not minutes: 0930 means 9:30. Doing arithmetic on them gives nonsense (one minute after 0959 is 1000, and 0960 does not exist). I convert them to minutes since 1 January before any subtraction.
#
# **Note 2.** `DEPARTURE_DELAY` and `ARRIVAL_DELAY` are in minutes and can be negative (early). The target "15 or more" is read straight from `ARRIVAL_DELAY`.
#
# **Note 3.** `origin_raw` is the airport column exactly as it came in. Some values are numbers where letter codes belong. See section 3.

# %%
mins = (dev.SCHEDULED_DEPARTURE % 100)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(mins, bins=np.arange(0, 100, 1), color="#4c78a8"); ax[0].set_xlabel("minute part of SCHEDULED_DEPARTURE (the last two digits)"); ax[0].set_ylabel("flights in sample")
ax[0].axvspan(60, 100, color="#c0504d", alpha=.15); ax[0].set_title("The digits 60 to 99 never appear")
hh = (dev.SCHEDULED_DEPARTURE // 100)
ax[1].hist(hh, bins=np.arange(0, 25, 1), color="#4c78a8", weights=dev.w); ax[1].set_xlabel("hour part (first two digits)"); ax[1].set_ylabel("flights (weighted to all US flights)"); ax[1].set_title("Hour of day of scheduled departure")
round_share = float(mins.isin([0, 15, 30, 45]).mean()); maxmin = int(mins.max())
night = float(np.average((hh <= 4), weights=dev.w))
rep.fig(fig, "hhmm_check", f"The largest minute value is {maxmin}, so the digits are clock time (hours then minutes). {100*round_share:.0f}% of scheduled departures sit exactly on :00, :15, :30 or :45, because schedules are written on round numbers. Only {100*night:.1f}% of flights are scheduled between midnight and 4:59.", "1. First look")

# %% [markdown]
# ## 3. Empty cells: which are real gaps and which are rules?
# **Why:** an empty cell can mean "not recorded" or "does not apply". They need different treatment. I state each rule I expect, then check it in code.
#
# * **Rule A.** Cancelled flights have no departure or arrival times.
# * **Rule B.** The five delay-cause columns (air system, security, airline, late aircraft, weather) are only filled when the flight landed 15 or more minutes late.

# %%
cancelled = dev.CANCELLED == 1
A_empty = float(dev.loc[cancelled, "DEPARTURE_DELAY"].isna().mean()); A_other = float(dev.loc[~cancelled, "DEPARTURE_DELAY"].isna().mean())
landed = dev[dev.valid]
cause = ["AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]
filled = landed[cause].notna().any(axis=1)
late = landed.ARRIVAL_DELAY >= 15
B_late_filled, B_ontime_filled = float(filled[late].mean()), float(filled[~late].mean())
print(f"Rule A: departure delay empty for {100*A_empty:.1f}% of cancelled flights, {100*A_other:.2f}% of others")
print(f"Rule B: cause columns filled for {100*B_late_filled:.1f}% of flights 15+ late and {100*B_ontime_filled:.2f}% of flights less than 15 late")
rep.result("rule A: share of cancelled flights with empty DEPARTURE_DELAY %", round(100 * A_empty, 2))
rep.result("rule B: share of 15+ late flights with a cause filled %", round(100 * B_late_filled, 2)); rep.result("rule B: share of on-time flights with a cause filled %", round(100 * B_ontime_filled, 3))

# %%
miss = dev[[c for c in dev.columns if c in ["DEPARTURE_DELAY", "TAXI_OUT", "WHEELS_OFF", "AIR_TIME", "ELAPSED_TIME", "ARRIVAL_DELAY", "TAIL_NUMBER", "SCHEDULED_TIME",
                                           "AIR_SYSTEM_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY", "CANCELLATION_REASON"]]].isna().mean().sort_values()
fig, ax = plt.subplots(figsize=(9, 4.2))
cols = ["#c0504d" if c in cause or c == "CANCELLATION_REASON" else "#4c78a8" for c in miss.index]
ax.barh(miss.index, 100 * miss.values, color=cols)
for i, v in enumerate(miss.values): ax.text(100 * v, i, f" {100*v:.1f}%", va="center", fontsize=8)
ax.set_xlabel("share of rows with an empty cell (%)"); ax.set_title("Empty cells by column (blue: cancellations and diversions, red: only filled when the rule applies)")
no_tail = float(dev.TAIL_NUMBER.isna().mean())
rep.fig(fig, "empty_cells", f"Delay and time columns are empty for about {100*dev.CANCELLED.mean():.1f}% of rows (cancellations) plus diversions. The delay-cause columns are empty for {100*(1-filled.mean()):.0f}% of landed flights because they are only filled for flights 15+ minutes late (filled for {100*B_late_filled:.0f}% of late flights and {100*B_ontime_filled:.1f}% of the rest). {100*no_tail:.2f}% of rows have no tail number, so those flights cannot be chained.", "1. First look")

# %% [markdown]
# **Note 4.** Rule A and Rule B hold in the numbers above. Rule B matters a lot: a cause column that is filled tells you the flight was late. It is the answer written backwards, so it can never be a feature.
#
# **Note 5.** A few rows have no tail number. For those I cannot follow the aircraft's earlier legs, so the chain features stay empty. A model must cope with empty cells, which tree models do natively.

# %% [markdown]
# ## 4. Junk airport codes: letters that become numbers
# **Why check:** my sample keeps every departure from three hub airports (Atlanta ATL, Chicago ORD, Dallas DFW). If part of the year writes those airports as 5-digit numbers, a filter on "ATL" silently drops them. Worse, the dropped rows are all in the same months, which would bias the final exam.

# %%
raw_num = dev.origin_raw.astype(str).str.fullmatch(r"\d+")
allm = df.assign(num=df.origin_raw.astype(str).str.fullmatch(r"\d+")).groupby("MONTH").num.mean()
first_num_month = int(allm[allm > 0.001].index.min()) if (allm > 0.001).any() else None
acc = junk[junk.accepted] if len(junk) else junk
print(f"airport numbers seen: {len(junk)}; repaired: {int(junk.accepted.sum()) if len(junk) else 0}; first month with numbers: {first_num_month}")
junk.sort_values("total", ascending=False).head(12)

# %%
still = df.ORIGIN_AIRPORT.astype(str).str.fullmatch(r"\d+")
m_after = df.assign(s=still).groupby("MONTH").s.mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(allm.index - .2, 100 * allm.values, width=.4, color="#c0504d", label="as delivered"); ax[0].bar(m_after.index + .2, 100 * m_after.values, width=.4, color="#4c78a8", label="after repair")
ax[0].set_xlabel("month"); ax[0].set_ylabel("% of sample rows whose origin is a number"); ax[0].legend(); ax[0].set_title("Departure airport written as a number")
if len(junk):
    ax[1].hist(junk.share, bins=np.linspace(0, 1, 21), color="#4c78a8"); ax[1].axvline(0.9, color="#c0504d", ls="--"); ax[1].set_xlabel("agreement of the votes (share for the winning airport)"); ax[1].set_ylabel("airport numbers")
    ax[1].set_title("How sure was each repair? (dashed: required level)")
ok_share = float(junk.accepted.mean()) if len(junk) else 1.0
rows_fixed = 100 * (1 - still.mean() / max(raw_num.mean() if len(raw_num) else 1, 1e-9)) if still.any() else 100.0
rep.fig(fig, "junk_codes", (f"Numbers in place of letter codes first appear in month {first_num_month}. " if first_num_month else "No numeric codes appear. ")
        + f"Of {len(junk)} different numbers, {int(junk.accepted.sum()) if len(junk) else 0} ({100*ok_share:.0f}%) were matched to an airport letter code by letting the same scheduled flights from earlier months vote (at least 90% agreement and 5 votes). After repair, {100*still.mean():.2f}% of rows still have a numeric origin.", "2. Airport code repair")
rep.result("airport numbers found", int(len(junk))); rep.result("airport numbers repaired", int(junk.accepted.sum()) if len(junk) else 0)
rep.result("origin rows still numeric after repair %", round(100 * float(still.mean()), 3))

# %% [markdown]
# **Note 6.** The repair works because airlines repeat their schedule: flight 1234 leaves at 07:05 over 800 miles all year, so a row with a numeric code from the autumn matches earlier rows of the same flight with letters. Rows that could not be matched keep their number and are treated as one small unknown airport. I count them above.

# %% [markdown]
# ## 5. The sample: every hub departure plus a share of the rest
# **Why sample:** 5.8 million rows with many features make every experiment slow. **How:** all departures from ATL, ORD and DFW are kept (these three are big, and I want airport-level answers about them), plus a random 5% of every other departure. A kept row stands for **1 flight** at a hub and **20 flights** elsewhere (1 divided by 0.05). That number is the **weight**.
#
# **Why chain and airport features were built before sampling:** a flight's previous leg may be a flight I dropped. I built every chain feature on all 5.8 million rows first, then sampled, so a sampled flight still knows about its unsampled predecessor.
#
# **What weights buy:** without them, hub airports look 20 times more important than they are. With them, totals add up to the real file. I check that next.

# %%
mon = pd.DataFrame({"population": pd.Series(pop["rows_by_month"]).astype(float)})
mon.index = mon.index.astype(int)
mon["sample rows"] = df.groupby("MONTH").size(); mon["weighted sample"] = df.groupby("MONTH").w.sum()
err = (mon["weighted sample"] / mon.population - 1) * 100
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
x = np.arange(len(mon)); ax[0].bar(x - .27, mon.population / 1e3, .27, label="all flights (population)", color="#b0b0b0")
ax[0].bar(x, mon["weighted sample"] / 1e3, .27, label="sample, weighted", color="#4c78a8"); ax[0].bar(x + .27, mon["sample rows"] / 1e3, .27, label="sample rows (unweighted)", color="#f58518")
ax[0].set_xticks(x); ax[0].set_xticklabels(mon.index); ax[0].set_xlabel("month"); ax[0].set_ylabel("thousand flights"); ax[0].legend(fontsize=8); ax[0].set_title("Flights per month")
ax[1].bar(x, err.values, color="#4c78a8"); ax[1].axhline(0, color="k", lw=.8); ax[1].set_xticks(x); ax[1].set_xticklabels(mon.index); ax[1].set_xlabel("month"); ax[1].set_ylabel("weighted sample vs population (%)"); ax[1].set_title("Do the weights recover the monthly totals?")
rep.fig(fig, "weights_month_totals", f"The weighted sample matches the true monthly flight counts to within {np.abs(err).max():.1f}% in every month (average miss {np.abs(err).mean():.2f}%). The raw sample alone is {100*(1-mon['sample rows'].sum()/mon.population.sum()):.0f}% smaller than the real file, so the weights are what put the totals back.", "3. The sample and its weights")
rep.result("max monthly total error of weighted sample %", round(float(np.abs(err).max()), 2))

# %%
po = pd.Series(pop["rows_by_origin"]).astype(float)
smp = df.assign(o=df.ORIGIN_AIRPORT.astype(str)).groupby("o").w.sum().reindex(po.index)
smp_n = df.assign(o=df.ORIGIN_AIRPORT.astype(str)).groupby("o").size().reindex(po.index)
top = po.index[:40]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
hubm = np.array([t in HUBS for t in top])
ax[0].scatter(po[top], smp[top], c=np.where(hubm, "#c0504d", "#4c78a8"), s=28)
lim = [po[top].min() * .8, po[top].max() * 1.2]; ax[0].plot(lim, lim, "k--", lw=.8); ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("true departures in the file (top 40 airports)"); ax[0].set_ylabel("weighted sample count"); ax[0].set_title("Airport totals recovered (red = the three hubs)")
rel = (smp / po - 1).abs() * 100
ax[1].bar(["three hubs", "other top-40 airports"], [rel[[t for t in top if t in HUBS]].mean(), rel[[t for t in top if t not in HUBS]].mean()], color=["#c0504d", "#4c78a8"])
ax[1].set_ylabel("average miss of airport total (%)"); ax[1].set_title("Hubs are exact, the rest carry sampling noise")
rep.fig(fig, "weights_airport_totals", f"For the three hubs the weighted count is exact by construction (average miss {rel[[t for t in top if t in HUBS]].mean():.2f}%). For the other top-40 airports the average miss is {rel[[t for t in top if t not in HUBS]].mean():.1f}% and the smallest of them hold only {int(smp_n[top].min()):,} sample rows. That sampling noise is why airport-level results for small airports are shown with caution later.", "3. The sample and its weights")

# %%
mp = pd.Series(pop["delay15_rate_by_month"]); mp.index = mp.index.astype(int)
dm = dev[dev.valid].assign(y=lambda d: d.y15)
wr = dm.groupby("MONTH").apply(lambda g: np.average(g.y, weights=g.w)); ur = dm.groupby("MONTH").y.mean()
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(mp.loc[wr.index].index, 100 * mp.loc[wr.index], "o-", color="#808080", lw=2, label="true rate in the whole file")
ax.plot(wr.index, 100 * wr, "s--", color="#4c78a8", label="sample, weighted"); ax.plot(ur.index, 100 * ur, "^:", color="#f58518", label="sample, unweighted")
ax.set_xlabel("month (Jan to Oct)"); ax.set_ylabel("% of flights 15+ minutes late"); ax.legend(); ax.set_title("Share of flights landing 15+ minutes late, by month")
hub_m = dm.origin.astype(str).isin(HUBS); hub_r, oth_r = float(dm.y15[hub_m].mean()), float(np.average(dm.y15[~hub_m], weights=dm.w[~hub_m]))
e_w, e_u = float(np.abs(wr - mp.loc[wr.index]).mean() * 100), float(np.abs(ur - mp.loc[ur.index]).mean() * 100)
better = "weights bring the sample closer to the truth" if e_w < e_u else "weights do not improve on the raw sample here"
rep.fig(fig, "weights_delay_rate", f"Average miss against the true monthly late rate: {e_w:.2f} points with weights, {e_u:.2f} points without ({better}). Hub departures run at {100*hub_r:.1f}% and all other departures at {100*oth_r:.1f}% in these months, which is why unweighted counts lean toward hub behaviour.", "3. The sample and its weights")
rep.result("late-rate miss, weighted (points)", round(e_w, 3)); rep.result("late-rate miss, unweighted (points)", round(e_u, 3))

# %%
sp = df.groupby(["MONTH", "split"]).agg(rows=("w", "size"), flights=("w", "sum")).reset_index()
fig, ax = plt.subplots(figsize=(10, 3.6))
for s, g in sp.groupby("split"): ax.bar(g.MONTH, g.flights / 1e3, color=SPLIT_COL[s], label=f"{s} ({int(g.rows.sum()):,} rows)")
ax.set_xlabel("month"); ax.set_ylabel("thousand flights (weighted)"); ax.set_xticks(range(1, 13)); ax.legend(); ax.set_title("Splits by month block: train Jan-Sep, tune Oct, exam Nov-Dec")
tot = sp.groupby("split").flights.sum()
rep.fig(fig, "splits", f"Train (Jan-Sep) holds {100*tot['train']/tot.sum():.0f}% of all flights, tune (Oct) {100*tot['tune']/tot.sum():.0f}%, exam (Nov-Dec) {100*tot['exam']/tot.sum():.0f}%. Whole months go to one side, so the exam asks the question the airline really faces: how well does last year's behaviour predict the coming weeks? Thanksgiving and the December holidays sit in the exam.", "3. The sample and its weights")

# %% [markdown]
# **Note 7.** Month blocks are a deliberate choice over a random split. A random split would put flights from the same day on both sides: same storm, same crew problem, same congested airport. Scores would look better than they will in real use.

# %% [markdown]
# ## 6. The leak table, and proof that it matters
# **The table** lists every group of columns, when it exists, and whether it may be used at T-2h.

# %%
LEAK_TABLE

# %% [markdown]
# **Proof.** For each column that exists only after the flight starts, I measure how well it alone ranks flights as late (15+) or not. A column that scores far above what an honest model can reach is a leak. I use the development months only. For the delay-cause columns an empty cell becomes 0.

# %%
lv = dev[dev.valid]
res = []
for c in LATE_COLS:
    x = lv[c].fillna(0) if c in cause else lv[c]
    keep = x.notna()
    a = wauc(lv.y15[keep], x[keep], lv.w[keep]); res.append((c, max(a, 1 - a), a))
leak_auc = pd.DataFrame(res, columns=["column", "auc", "raw_auc"]).sort_values("auc")
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.barh(leak_auc.column, leak_auc.auc, color=["#c0504d" if a > .8 else "#f58518" if a > .6 else "#4c78a8" for a in leak_auc.auc])
ax.axvline(0.5, color="k", lw=.8); ax.set_xlim(0.45, 1.01); ax.set_xlabel("AUC for 'lands 15+ minutes late' using this single column")
for i, v in enumerate(leak_auc.auc): ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
ax.set_title("How much each after-the-fact column gives away on its own")
best = leak_auc.iloc[-1]
rep.fig(fig, "leak_auc", f"The strongest single leak is {best.column} with AUC {best.auc:.2f}; {int((leak_auc.auc > 0.9).sum())} of {len(leak_auc)} late columns exceed 0.90 alone. For comparison a coin flip is 0.50. A model allowed to read any of these would look excellent in a test and be useless at T-2h, because none of them exist yet.", "4. Leaks")
rep.result("best single leak column", best.column); rep.result("best single leak AUC", round(float(best.auc), 3))

# %%
bins = pd.cut(lv.ARRIVAL_DELAY, [-1e9, -1, 14, 29, 59, 1e9], labels=["early", "0-14", "15-29", "30-59", "60+"])
fill = pd.DataFrame({c: lv[c].notna().groupby(bins).mean() for c in cause}) * 100
fig, ax = plt.subplots(figsize=(9, 3.8)); fill.plot.bar(ax=ax, rot=0, width=.8)
ax.set_xlabel("minutes late on arrival"); ax.set_ylabel("% of flights with this cause column filled"); ax.set_title("A cause column is filled only for flights 15+ late"); ax.legend(fontsize=8, ncol=2)
rep.fig(fig, "cause_fill", f"Cause columns are filled for {fill.mean(axis=1).loc['15-29']:.0f}% of flights 15-29 minutes late on average and {fill.mean(axis=1).loc['0-14']:.1f}% of flights 0-14 minutes late. Being filled is itself the signal of lateness, which is why no cause column ever enters a model.", "4. Leaks")

# %% [markdown]
# ## 7. Where this leaves the project
# * Moment of prediction: **T-2h**. Allowed: schedule, the aircraft's previous leg *if it had already landed or left*, and delays already seen at the airport in the two full hours before T-2h. Section 1 of notebook 01 builds on this.
# * Two honest targets: **late 15+ minutes** (yes or no) and **minutes late** (with an 80% range).
# * Cancellations are a separate rare-event question.
# * Splits: train Jan-Sep, tune Oct, exam Nov-Dec (counted only so far).
# * Sample weights: 1 at the three hubs, 20 elsewhere. Chain and airport features were built on the full file first.

# %%
rep.result("sample rows", int(len(df))); rep.result("flights in the file", int(pop["rows"])); rep.result("sample rate outside the hubs", RATE)
rep.result("smoke run (made-up data)", bool(SMOKE))
print("figures so far:", rep.count())
