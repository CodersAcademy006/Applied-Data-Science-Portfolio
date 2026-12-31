# %% [markdown]
# # NYC yellow taxis, part 1: impossible trips, zone maps and the money trap
#
# Part 0 listed what looked odd. Here every oddity becomes a **named validity rule** with a count, the rules are applied in order (a waterfall), and then I look at the clean trips on a map and in time.
#
# **Questions behind the whole project**
# 1. How long will a ride take, given where and when it starts and ends? (regression on log minutes, with a likely range)
# 2. How much of the bill do card payers tip? (cash tips are never recorded, so cash rows are a trap)
# 3. What does a model know about the fare that the metered formula does not?
#
# **How this notebook works**
# * Audit: 16 rules, counted three ways (alone, overlapping, in a waterfall).
# * Hypotheses are written with numbers **before** I compute anything, and each gets a verdict from code.
# * From the maps on, only the training and tuning weeks are used. The final exam week was already set aside and is opened once, in part 3.
#
# **Words I use**
# * **Waterfall**: rules applied one after another; each row is charged to the first rule it breaks, so counts add up to the rows removed.
# * **Choropleth**: a map where each zone is coloured by a number.
# * **Origin-destination (OD) flow**: how many trips go from each start area to each end area.
# * **Tip share**: tip divided by the bill before the tip. The card screens offer buttons such as 20%, 25% and 30% of that bill.
# * **Skew**: a number for how lopsided a distribution is. 0 is symmetric; large positive means a long right tail.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, features as F, zones as Z
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/nyc_smoke" if D.SMOKE else PROJ); SEC1, SEC2, SEC3, SEC4, SEC5 = "1. Validity rules", "2. Maps and flows", "3. Time rhythms", "4. Airports and fares", "5. Tips and the cash trap"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SCORE = []
def verdict(tag, ok, text):
    SCORE.append((tag, "confirmed" if ok else "not confirmed", text))
    display(Markdown(f"**{tag}: {'confirmed' if ok else 'not confirmed'}.** {text}"))
def heat(ax, M, xl, yl, cmap="viridis", fmt=None, title="", cbar=None, fig=None, **kw):
    im = ax.imshow(M, aspect="auto", cmap=cmap, **kw)
    ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, rotation=90 if len(xl) > 12 else 0, fontsize=8)
    ax.set_yticks(range(len(yl))); ax.set_yticklabels(yl, fontsize=8); ax.set_title(title); ax.grid(False)
    if fmt:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isfinite(v): ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color="white" if v < np.nanmean(M) else "black")
    if fig is not None: fig.colorbar(im, ax=ax, label=cbar, shrink=.8)
    return im
with stage("load", 900): raw = D.load_raw()
print(raw.shape, "| smoke" if D.SMOKE else "| full")

# %% [markdown]
# ## 1. The 16 validity rules
# **Why:** a taxi file written by thousands of meters holds impossible rows. A model trained on them learns the junk. I want every removal to be a rule I can name, count and defend.

# %%
audit, M = D.audit(raw)
display(audit.drop(columns=[]).style.format({"rows failing": "{:,}", "share %": "{:.3f}", "rows failing only this rule": "{:,}"}))

# %%
a2 = audit.sort_values("rows failing")
fig, ax = plt.subplots(figsize=(10, 5.4))
ax.barh(a2.rule, a2["rows failing"], color="#c0504d", label="rows that fail this rule (all)")
ax.barh(a2.rule, a2["rows failing only this rule"], color="#4472c4", label="rows that fail only this rule")
for i, v in enumerate(a2["rows failing"]): ax.text(v, i, f" {v:,}", va="center", fontsize=8)
ax.set_xscale("symlog"); ax.set_xlabel("rows (symlog scale)"); ax.set_title("Each validity rule, counted alone"); ax.legend(loc="lower right")
top = audit.sort_values("rows failing", ascending=False).iloc[0]
overl = audit.assign(sh=lambda x: 1 - x["rows failing only this rule"] / x["rows failing"].replace(0, np.nan)).sort_values("sh", ascending=False).iloc[0]
rep.fig(fig, "rules_alone", f"The biggest rule is '{top.rule}' with {top['rows failing']:,} rows ({top['share %']:.2f}%). '{overl.rule}' overlaps most: {100*overl.sh:.0f}% of the rows that break it also break another rule, which is why order matters in the waterfall.", SEC1)

# %%
act = [k for k in M.columns if M[k].any()]
co = np.array([[ (M[a] & M[b]).sum() / max(M[a].sum(), 1) for b in act] for a in act])
fig, ax = plt.subplots(figsize=(8.5, 7))
heat(ax, co, act, act, cmap="magma_r", fmt="{:.2f}", title="If a row breaks the rule on the left, how often does it also break the one on top?", cbar="share", fig=fig, vmin=0, vmax=1)
off = co.copy(); np.fill_diagonal(off, 0); i, j = np.unravel_index(off.argmax(), off.shape)
rep.fig(fig, "rules_overlap", f"The strongest link: {100*co[i, j]:.0f}% of rows that break '{act[i]}' also break '{act[j]}'. Junk rows come in clusters, so one broken meter record usually breaks several rules at once.", SEC1)

# %%
dropped = M[[k for k in M.columns if k not in D.FLAG_ONLY]].any(axis=1)
clean, log = D.clean(raw)
assert len(clean) == int((~dropped).sum())
display(log.style.format({"rows failing alone or overlapping": "{:,}", "removed here": "{:,}", "rows left": "{:,}"}))
fig, ax = plt.subplots(figsize=(10, 5.4))
steps = log[log["removed here"] > 0]
ax.barh(steps.rule[::-1], steps["removed here"][::-1], color="#ed7d31")
for i, v in enumerate(steps["removed here"][::-1]): ax.text(v, i, f" {v:,}", va="center", fontsize=8)
ax.set_xscale("symlog"); ax.set_xlabel("rows removed at this step (symlog scale)"); ax.set_title(f"Waterfall: {len(raw):,} rows in, {len(clean):,} out")
rep.result("rows before cleaning", len(raw)); rep.result("rows after cleaning", len(clean)); rep.result("share removed %", round(100 * (1 - len(clean) / len(raw)), 2))
first = steps.sort_values("removed here", ascending=False).iloc[0]
rep.fig(fig, "waterfall", f"{100*(1-len(clean)/len(raw)):.1f}% of rows are removed ({len(raw)-len(clean):,} of {len(raw):,}). The largest single step is '{first.rule}' ({first['removed here']:,}); steps are counted in order, so earlier steps already took the rows that also fail this rule, which would remove {int(log.loc[first.name, 'rows failing alone or overlapping']):,} rows on its own. The rule 'total does not add up' is flagged but its rows stay, because only the money column is wrong and the trip is real.", SEC1)

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
h = raw.tpep_pickup_datetime.dt.hour
share_h = dropped.groupby(h).mean() * 100
axs[0].bar(share_h.index, share_h.values, color="#c0504d"); axs[0].set_xlabel("pickup hour"); axs[0].set_ylabel("% of rows removed"); axs[0].set_title("Junk by hour")
sv = dropped.groupby(raw.vendorid).agg(["mean", "size"]); sv = sv[sv["size"] >= 20]
axs[1].bar(sv.index.astype(str), sv["mean"] * 100, color="#7030a0"); axs[1].set_xlabel("vendor id"); axs[1].set_title("Junk by meter vendor")
pm = dropped.groupby(raw.payment_type).agg(["mean", "size"]); pm = pm[pm["size"] >= 20]
axs[2].bar([D.PAY.get(k, str(k)).split(" (")[0] for k in pm.index], pm["mean"] * 100, color="#4472c4"); axs[2].set_title("Junk by payment type"); axs[2].tick_params(axis="x", rotation=30)
vmax = sv["mean"].idxmax(); pmax = pm["mean"].idxmax()
rep.fig(fig, "junk_where", f"Removal rates by group: vendor {vmax} is highest ({100*sv['mean'].max():.1f}% against {100*sv['mean'].min():.1f}% for the lowest vendor), and payment type '{D.PAY.get(pmax, pmax)}' loses {100*pm['mean'].max():.0f}% of its rows. Hour of day moves it between {share_h.min():.1f}% and {share_h.max():.1f}%.", SEC1)

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
bins = np.linspace(0, 6, 80)
axs[0].hist(np.log10(raw.dur_min.where(raw.dur_min > 0.01).dropna()), bins=np.linspace(-2, 3.2, 100), color="#c0504d", alpha=.6, label="before cleaning")
axs[0].hist(np.log10(clean.dur_min), bins=np.linspace(-2, 3.2, 100), color="#4472c4", alpha=.7, label="after cleaning")
axs[0].set_xlabel("log10 of trip minutes (1 = 10 min, 2 = 100 min)"); axs[0].set_yscale("log"); axs[0].legend(); axs[0].set_title("Trip minutes")
axs[1].hist(raw.fare_amount.clip(-20, 120), bins=140, color="#c0504d", alpha=.6, label="before"); axs[1].hist(clean.fare_amount.clip(-20, 120), bins=140, color="#4472c4", alpha=.7, label="after")
axs[1].set_yscale("log"); axs[1].set_xlabel("fare dollars (clipped)"); axs[1].legend(); axs[1].set_title("Metered fare")
rep.fig(fig, "before_after", f"After cleaning, trip minutes run from {clean.dur_min.min():.1f} to {clean.dur_min.max():.0f} and fares from ${clean.fare_amount.min():.2f} to ${clean.fare_amount.max():.0f}. The tails that remain are long (the 99th percentile is {clean.dur_min.quantile(.99):.0f} minutes). The right panel clips fares at $120; {int((clean.fare_amount > 120).sum()):,} cleaned trips pay more than that and were kept because no rule calls a high fare impossible, so check them before using fares for money decisions.", SEC1)
clean.to_parquet(D.CLEAN); print("saved", D.CLEAN.name, len(clean))

# %% [markdown]
# ## 2. Hypotheses, written before the maps and charts
# I commit to numbers first so that I cannot bend the story afterwards. Each guess is tested in code below.
#
# | # | My guess (written before testing) |
# |---|---|
# | H1 | Late-night trips (3 to 5 am) run at least 40% faster than weekday evening trips (5 to 7 pm). |
# | H2 | More than half of the zero-distance rows last under 2 minutes (cancelled rides). |
# | H3 | JFK flat-fare trips (rate code 2) show a metered fare of exactly 70 dollars in over 90% of cases. |
# | H4 | Cash tips are recorded as zero: under 2% of cash trips show a tip, and over 60% of card trips do. |
# | H5 | Card tip shares pile up at 20%, 25% and 30%: each button holds at least twice the density of its neighbouring bands. |
# | H6 | More than 60% of trips start and end in Manhattan. |
# | H7 | Trip minutes are right-skewed (skew above 2) and the log of minutes is nearly symmetric (skew within 1 either way). |
# | H8 | Hour of day explains more of the spread in log minutes than weekday does. |
# | H9 | Higher fares carry a smaller tip share (rank correlation below zero among card payers). |
# | H10 | Trips that cross a borough line run faster than trips inside one borough (highways). |
# | H11 | The rush-hour surcharge (extra of $2.50 or more) shows up on over 90% of weekday 4 to 8 pm pickups. |

# %%
d, zt = F.build()                                           # train + tune weeks only; the exam week stays sealed
_, polys = Z.load_zones(); zname = zt.set_index("id").zone
d["speed"] = d.speed_mph
print(d.split.value_counts().to_dict(), "| exam rows held back:", int((D.time_split(clean) == "exam").sum()))
rep.result("rows used for exploration (train + tune weeks)", len(d))

# %%
# H1
nt = d[(d.hour.between(3, 4))].speed.median(); ev = d[(d.dow < 5) & d.hour.between(17, 18)].speed.median()
verdict("H1", nt / ev >= 1.4, f"median speed {nt:.1f} mph at 3 to 5 am against {ev:.1f} mph on weekdays 5 to 7 pm, a ratio of {nt/ev:.2f} (my bar was 1.40).")
# H2
z = raw[raw.trip_distance <= 0]; zs = float((z.dur_min < 2).mean()) if len(z) else np.nan
verdict("H2", zs > .5, f"{100*zs:.0f}% of the {len(z):,} zero-distance rows last under 2 minutes (median {z.dur_min.median():.1f} minutes).")
# H3
jf = clean[clean.ratecodeid == 2]; j70 = float((jf.fare_amount == 70).mean()) if len(jf) else np.nan
verdict("H3", j70 > .9, f"{100*j70:.1f}% of {len(jf):,} rate-code-2 trips have a metered fare of exactly $70.")
# H4
card, cash = d[d.payment_type == 1], d[d.payment_type == 2]
tc, tk = float((cash.tip_amount > 0).mean()), float((card.tip_amount > 0).mean())
verdict("H4", tc < .02 and tk > .6, f"{100*tc:.2f}% of {len(cash):,} cash trips show a tip against {100*tk:.0f}% of {len(card):,} card trips.")
# H5
ts = card.tip_share.dropna(); ts = ts[(ts >= 0) & (ts < 1)]
def dens(lo, hi): return float(((ts >= lo) & (ts < hi)).sum()) / (hi - lo)
rat = {}
for b in (.20, .25, .30):
    peak = dens(b - .005, b + .005); nb = (dens(b - .03, b - .015) + dens(b + .015, b + .03)) / 2; rat[b] = peak / nb
verdict("H5", all(v >= 2 for v in rat.values()), "density at the button against the bands next to it: " + ", ".join(f"{int(b*100)}% = {v:.1f} times" for b, v in rat.items()) + " (my bar was 2 times).")
# H6
mm = float(((d.pu_borough == "Manhattan") & (d.do_borough == "Manhattan")).mean())
verdict("H6", mm > .6, f"{100*mm:.1f}% of trips run from Manhattan to Manhattan.")
# H7
sk, sl = float(stats.skew(d.dur_min)), float(stats.skew(d.y_log))
verdict("H7", sk > 2 and abs(sl) < 1, f"skew of minutes {sk:.2f}; skew of log minutes {sl:.2f}.")
# H8
def eta2(g):
    gm = d.groupby(g).y_log.agg(["mean", "size"]); return float((gm["size"] * (gm["mean"] - d.y_log.mean()) ** 2).sum() / ((d.y_log - d.y_log.mean()) ** 2).sum())
eh, ed = eta2("hour"), eta2("dow")
verdict("H8", eh > ed, f"hour explains {100*eh:.1f}% of the spread in log minutes, weekday {100*ed:.1f}%. Both are small next to distance, which is where the model's strength comes from.")
# H9
cc = card.dropna(subset=["tip_share"]); cc = cc[(cc.tip_share < 1)]
rho = float(stats.spearmanr(cc.fare_amount, cc.tip_share)[0])
rep.result("H9 rank correlation fare and tip share", round(rho, 4))
verdict("H9", rho < 0, f"rank correlation between fare and tip share is {rho:+.3f} over {len(cc):,} card trips.")
# H10
cross = d[d.pu_b != d.do_b].speed.median(); same = d[d.pu_b == d.do_b].speed.median()
verdict("H10", cross > same, f"median speed {cross:.1f} mph across boroughs against {same:.1f} mph inside one borough.")
# H11
wk = d[(d.dow < 5) & d.hour.between(16, 19)]; ex = float((wk.extra >= 2.5).mean())
verdict("H11", ex > .9, f"{100*ex:.1f}% of {len(wk):,} weekday 4 to 8 pm pickups carry an extra of $2.50 or more.")
for t, v, _ in SCORE: rep.result(f"hypothesis {t}", v)

# %%
fig, ax = plt.subplots(figsize=(11, 5.2)); ax.axis("off")
import textwrap
tab = ax.table(cellText=[[t, v, textwrap.fill(x, 95)] for t, v, x in SCORE], colLabels=["", "verdict", "numbers from the data"], loc="center", cellLoc="left", colWidths=[.05, .12, .83])
tab.auto_set_font_size(False); tab.set_fontsize(8); tab.scale(1, 2.6)
for (r, c), cell in tab.get_celld().items():
    if r > 0 and c == 1: cell.set_facecolor("#d9ead3" if cell.get_text().get_text() == "confirmed" else "#f4cccc")
nconf = sum(v == "confirmed" for _, v, _ in SCORE)
wrong = [t for t, v, _ in SCORE if v != "confirmed"]
rep.fig(fig, "hypotheses_scoreboard", f"I was right on {nconf} of {len(SCORE)} guesses" + (f"; wrong on {', '.join(wrong)}. The wrong ones are the useful ones, they correct my picture of the data." if wrong else "."), SEC1)

# %% [markdown]
# ## 3. Maps: where do trips start, how fast are they, who tips
# The TLC file has zone ids, no street coordinates. I draw the 263 zone shapes from the TLC zone shapefile and colour each by a number. Zones with fewer than 30 trips stay grey, because a median of five rows is mostly noise.

# %%
g = d.groupby("pu").agg(n=("pu", "size"), speed=("speed", "median"), mins=("dur_min", "median"))
g30 = g[g.n >= 30]
import matplotlib as mpl
fig, ax = plt.subplots(figsize=(7.5, 8.5))
sm = Z.choropleth(ax, polys, np.log10(g.n), cmap="YlOrRd"); fig.colorbar(sm, ax=ax, shrink=.6, label="log10 of pickups")
ax.set_title("Pickups per zone")
topz = g.n.idxmax(); top5 = g.n.nlargest(10).sum() / g.n.sum()
rep.result("share of pickups in the 10 busiest zones %", round(100 * top5, 1))
rep.fig(fig, "map_pickups", f"The busiest pickup zone is {zname[topz]} ({100*g.n.max()/g.n.sum():.1f}% of trips). The 10 busiest zones hold {100*top5:.0f}% of all pickups; {int((g.n < 30).sum())} of {len(g)} zones that appear have under 30 trips.", SEC2)

# %%
fig, ax = plt.subplots(figsize=(7.5, 8.5))
sm = Z.choropleth(ax, polys, g30.speed, cmap="RdYlGn", vmin=g30.speed.quantile(.05), vmax=g30.speed.quantile(.95)); fig.colorbar(sm, ax=ax, shrink=.6, label="median mph of trips starting here")
ax.set_title("Median trip speed by pickup zone")
slow, fastz = g30.speed.idxmin(), g30.speed.idxmax()
rep.fig(fig, "map_speed", f"Slowest start zone: {zname[slow]} at {g30.speed.min():.1f} mph. Fastest: {zname[fastz]} at {g30.speed.max():.1f} mph. The spread of {g30.speed.max()/g30.speed.min():.1f} times across zones is large, so zone belongs in a duration model.", SEC2)

# %%
tz = card.groupby("pu").tip_share.agg(["median", "size"]); tz30 = tz[tz["size"] >= 30]["median"]
fig, ax = plt.subplots(figsize=(7.5, 8.5))
sm = Z.choropleth(ax, polys, tz30, cmap="PuBu", vmin=tz30.quantile(.05), vmax=tz30.quantile(.95)); fig.colorbar(sm, ax=ax, shrink=.6, label="median tip share, card trips")
ax.set_title("Median tip share by pickup zone (card payers)")
hi_z, lo_z = tz30.idxmax(), tz30.idxmin()
rep.fig(fig, "map_tip", f"Median card tip share runs from {100*tz30.min():.1f}% ({zname[lo_z]}) to {100*tz30.max():.1f}% ({zname[hi_z]}), a spread of {100*(tz30.max()-tz30.min()):.1f} percentage points across the {len(tz30)} zones with at least 30 card trips. The colour scale only covers the 5th to 95th percentile ({100*tz30.quantile(.05):.1f}% to {100*tz30.quantile(.95):.1f}%), so the map looks almost one colour: most riders press the 20% button in every zone. {100*float((tz30.sub(.20).abs() < .01).mean()):.0f}% of zones have a median within one point of the 20% button.", SEC2)

# %%
bo = [b for b in Z.BOROUGHS if (d.pu_borough == b).any()]
hb = pd.crosstab(d.pu_borough, d.hour).reindex(bo).fillna(0)
shr = (hb / hb.sum(axis=1).values[:, None]).values
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.set_xlabel("pickup hour"); heat(ax, shr * 100, range(24), bo, cmap="YlGnBu", title="Share of each borough's pickups by hour (rows add to 100%)", cbar="% of the borough's trips", fig=fig)
pk = {b: int(hb.loc[b].idxmax()) for b in bo}
rep.fig(fig, "heat_borough_hour", f"Peak pickup hour by borough: " + ", ".join(f"{b} {h}:00" for b, h in pk.items()) + f". The peak hours span {max(pk.values())-min(pk.values())} hours across boroughs, so the hour effect depends on the zone.", SEC2)

# %%
top25 = g.n.nlargest(25).index
hz = pd.crosstab(d.pu, d.hour).reindex(top25).fillna(0)
hz = (hz / hz.sum(axis=1).values[:, None]) * 100
fig, ax = plt.subplots(figsize=(10, 7.5))
heat(ax, hz.values, range(24), [zname[i][:28] for i in hz.index], cmap="rocket_r" if "rocket_r" in plt.colormaps() else "magma_r", title="Pickup hour profile of the 25 busiest zones (each row adds to 100%)", cbar="% of the zone's trips", fig=fig)
pkz = hz.idxmax(axis=1); late = pkz[pkz.between(0, 5)]
rep.fig(fig, "heat_zone_hour", f"The 25 busiest zones peak at hours from {int(pkz.min())}:00 to {int(pkz.max())}:00. {len(late)} of them peak in the small hours{(' (' + ', '.join(zname[i] for i in late.index[:3]) + ')') if len(late) else ''}.", SEC2)

# %%
f_b = pd.crosstab(d.pu_borough, d.do_borough).reindex(index=bo, columns=bo).fillna(0)
fig, ax = plt.subplots(figsize=(7, 5.5))
heat(ax, np.log10(f_b.values + 1), bo, bo, cmap="Blues", fmt=None, title="Trips from borough (rows) to borough (columns), log10 colour", cbar="log10 trips", fig=fig)
for i in range(len(bo)):
    for j in range(len(bo)): ax.text(j, i, f"{int(f_b.values[i, j]):,}", ha="center", va="center", fontsize=7, color="black")
ax.set_xticklabels(bo, rotation=30); ax.set_ylabel("pickup borough"); ax.set_xlabel("dropoff borough")
tot = f_b.values.sum(); diag = np.trace(f_b.values) / tot
rep.fig(fig, "flow_counts", f"{100*diag:.0f}% of trips start and end in the same borough and Manhattan to Manhattan alone is {100*f_b.loc['Manhattan','Manhattan']/tot:.0f}%. The other cells hold {100*(1-diag):.0f}% of trips between them, so each cross-borough pair has fewer rows to learn from.", SEC2)

# %%
f_r = f_b.div(f_b.sum(axis=1), axis=0).fillna(0) * 100
fig, ax = plt.subplots(figsize=(7, 5.5))
heat(ax, f_r.values, bo, bo, cmap="OrRd", fmt="{:.0f}%", title="Where do trips from each borough go? (each row adds to 100%)", cbar="% of the row", fig=fig)
ax.set_xticklabels(bo, rotation=30); ax.set_ylabel("pickup borough"); ax.set_xlabel("dropoff borough")
stay = {b: f_r.loc[b, b] for b in bo if f_b.loc[b].sum() >= 50}
lo_b = min(stay, key=stay.get); hi_b = max(stay, key=stay.get)
rep.fig(fig, "flow_rows", f"Trips that stay in their own borough: {hi_b} {stay[hi_b]:.0f}% (highest) down to {lo_b} {stay[lo_b]:.0f}% (lowest). {lo_b} sends {100-stay[lo_b]:.0f}% of its trips elsewhere, mostly to {f_r.loc[lo_b].drop(lo_b).idxmax()} ({f_r.loc[lo_b].drop(lo_b).max():.0f}%).", SEC2)

# %%
od = d.groupby(["pu", "do"]).size().nlargest(15).reset_index(name="n")
od["label"] = [f"{zname[a][:22]} to {zname[b][:22]}" for a, b in zip(od.pu, od["do"])]
fig, ax = plt.subplots(figsize=(9, 5.5)); ax.barh(od.label[::-1], od.n[::-1], color="#4472c4")
ax.set_xlabel("trips"); ax.set_title("The 15 busiest zone-to-zone pairs")
nz = d.groupby(["pu", "do"]).size(); thin = float((nz < 5).mean()); rows_in_thin = float(nz[nz < 5].sum() / nz.sum())
same_top = int((od.pu == od["do"]).sum())
rep.result("zone pairs seen", len(nz)); rep.result("share of seen zone pairs with under 5 trips %", round(100 * thin, 1))
rep.fig(fig, "top_od_pairs", f"{same_top} of the 15 busiest pairs start and end in the same zone. Of {len(nz):,} zone pairs seen, {100*thin:.0f}% have under 5 trips (they carry {100*rows_in_thin:.0f}% of trips), so a lookup table by zone pair will often have to fall back to something coarser.", SEC2)

# %% [markdown]
# ## 4. Time rhythms (no weather data in the file, so no rain or snow effects)

# %%
wh = pd.crosstab(d.dow, d.hour).reindex(range(7)).fillna(0)
fig, ax = plt.subplots(figsize=(11, 3.6))
heat(ax, wh.values, range(24), DAYS, cmap="YlOrRd", title="Trips by weekday and hour", cbar="trips", fig=fig)
pk = np.unravel_index(wh.values.argmax(), wh.shape); quiet = np.unravel_index(wh.values.argmin(), wh.shape)
rep.fig(fig, "heat_week_hour", f"Busiest slot: {DAYS[pk[0]]} {pk[1]}:00 with {int(wh.values.max()):,} trips; quietest: {DAYS[quiet[0]]} {quiet[1]}:00 with {int(wh.values.min()):,}. The ratio is {wh.values.max()/max(wh.values.min(),1):.0f} to 1.", SEC3)

# %%
sp = d.pivot_table(index="dow", columns="hour", values="speed", aggfunc="median").reindex(range(7))
fig, ax = plt.subplots(figsize=(11, 3.6))
heat(ax, sp.values, range(24), DAYS, cmap="RdYlGn", title="Median speed (mph) by weekday and hour", cbar="mph", fig=fig)
sl_ = np.unravel_index(np.nanargmin(sp.values), sp.shape); fa_ = np.unravel_index(np.nanargmax(sp.values), sp.shape)
rep.fig(fig, "heat_week_speed", f"Slowest slot: {DAYS[sl_[0]]} {sl_[1]}:00 at {np.nanmin(sp.values):.1f} mph. Fastest: {DAYS[fa_[0]]} {fa_[1]}:00 at {np.nanmax(sp.values):.1f} mph. Speed swings by a factor of {np.nanmax(sp.values)/np.nanmin(sp.values):.1f} within a week.", SEC3)

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for b, c in zip(bo, ["#4472c4", "#ed7d31", "#70ad47", "#c0504d", "#7030a0", "#999"]):
    s = d[d.pu_borough == b]
    if len(s) < 200: continue
    axs[0].plot(range(24), s.groupby("hour").speed.median().reindex(range(24)), color=c, label=b)
axs[0].set_xlabel("pickup hour"); axs[0].set_ylabel("median mph"); axs[0].legend(fontsize=8); axs[0].set_title("Speed by hour and pickup borough")
for lab, m, c in (("weekday", d.dow < 5, "#4472c4"), ("weekend", d.dow >= 5, "#ed7d31")):
    axs[1].plot(range(24), d[m].groupby("hour").dur_min.median().reindex(range(24)), color=c, label=lab)
axs[1].set_xlabel("pickup hour"); axs[1].set_ylabel("median trip minutes"); axs[1].legend(); axs[1].set_title("Trip minutes by hour")
wkd = d[d.dow < 5].groupby("hour").dur_min.median(); wke = d[d.dow >= 5].groupby("hour").dur_min.median()
rep.fig(fig, "speed_duration_hour", f"Weekday median trip minutes peak at {int(wkd.idxmax())}:00 ({wkd.max():.1f} min), weekends at {int(wke.idxmax())}:00 ({wke.max():.1f} min). The left panel shows the borough curves differ in level and shape, which is why the model gets hour and zone together.", SEC3)

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].hist(d.dur_min.clip(0, 90), bins=90, color="#c0504d"); axs[0].set_xlabel("minutes"); axs[0].set_title(f"Minutes, skew {sk:.1f}")
axs[1].hist(d.y_log, bins=90, color="#4472c4"); axs[1].set_xlabel("log of minutes"); axs[1].set_title(f"Log minutes, skew {sl:.1f}")
rep.fig(fig, "log_target", f"The log turns a lopsided shape (skew {sk:.2f}) into a nearly symmetric one (skew {sl:.2f}). Models for the log treat a 2-minute miss on a 5-minute trip as bigger than on a 50-minute trip, which matches how riders feel it.", SEC3)

# %%
bins_ = pd.cut(d.trip_distance, [0, .5, 1, 2, 3, 5, 8, 12, 20, 60]); q = d.groupby(bins_, observed=True).dur_min.quantile([.1, .5, .9]).unstack()
fig, ax = plt.subplots(figsize=(9, 4.2)); x = range(len(q))
ax.fill_between(x, q[.1], q[.9], color="#9dc3e6", label="middle 80% of trips"); ax.plot(x, q[.5], "o-", color="#1f4e79", label="median")
ax.set_xticks(list(x)); ax.set_xticklabels([str(i) for i in q.index], rotation=30, fontsize=8); ax.set_xlabel("meter miles"); ax.set_ylabel("trip minutes"); ax.legend(); ax.set_title("Same distance, very different times")
w = (q[.9] / q[.1]); rep.result("p90 over p10 duration ratio at 2 to 3 miles", round(float(w.iloc[3]), 2))
rep.fig(fig, "same_distance_spread", f"Trips of {q.index[3]} miles: the slowest tenth take {w.iloc[3]:.1f} times as long as the fastest tenth. One number per trip hides this spread, so the model also gets a likely range (10th to 90th percentile).", SEC3)

# %% [markdown]
# ## 5. Airports, flat fares and the metered formula

# %%
reg = d.groupby("regime").agg(n=("regime", "size"), fare=("fare_amount", "median"), mins=("dur_min", "median"), mile=("trip_distance", "median"))
order = reg.sort_values("n", ascending=False).index
fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for a, col, lab in zip(axs, ["fare_amount", "dur_min", "trip_distance"], ["fare dollars", "trip minutes", "meter miles"]):
    vals = [d.loc[d.regime == r, col].clip(upper=d[col].quantile(.995)).values for r in order]
    a.boxplot(vals, showfliers=False, vert=False); a.set_yticks(range(1, len(order) + 1), [f"{r} (n={reg.loc[r, 'n']:,})" for r in order]); a.set_xlabel(lab); a.tick_params(axis="y", labelsize=7)
rep.fig(fig, "regimes_box", f"JFK flat-fare trips have a median fare of ${reg.loc['JFK flat fare','fare'] if 'JFK flat fare' in reg.index else float('nan'):.0f}, standard metered city trips ${reg.loc['metered city trip','fare']:.1f}. Median fare per mile is ${(d[d.regime=='metered city trip'].fare_amount/d[d.regime=='metered city trip'].trip_distance.clip(lower=.1)).median():.1f} for city trips and the flat fares follow their own rule, so the regimes are scored separately.", SEC4)

# %%
fig, ax = plt.subplots(figsize=(8.5, 5.5))
sub_ = d[d.regime != "negotiated or out of town"]; sm_ = sub_.sample(min(len(sub_), 60000), random_state=0)
hb_ = ax.hexbin(sm_.trip_distance.clip(0, 30), sm_.fare_amount.clip(0, 150), gridsize=70, bins="log", cmap="viridis", mincnt=1)
xs = np.linspace(0, 30, 50); ax.plot(xs, 3 + 3.5 * xs, "r--", lw=1.2, label="3.00 + 3.50 per mile (fast driving)")
ax.axhline(70, color="orange", lw=1, ls=":", label="$70 JFK flat fare"); ax.set_xlabel("meter miles"); ax.set_ylabel("fare dollars"); ax.legend(loc="lower right", fontsize=8)
fig.colorbar(hb_, ax=ax, label="log10 trips"); ax.set_title("Fare against distance")
met = d[d.regime == "metered city trip"]; ab = float((met.fare_amount > 3 + 3.5 * met.trip_distance).mean())
rep.fig(fig, "fare_vs_distance", f"{100*ab:.0f}% of metered city trips pay more than the 'fast driving' line 3.00 + 3.50 per mile: slow traffic is charged by the minute. The flat $70 band is a separate horizontal stripe.", SEC4)

# %%
fig, ax = plt.subplots(figsize=(8, 4))
met = d[d.regime == "metered city trip"].copy(); met["f"] = 3 + .7 * np.maximum(met.dur_min, 5 * met.trip_distance)
resid = (met.fare_amount - met.f)
ax.hist(resid.clip(-10, 15), bins=100, color="#4472c4"); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("actual fare minus the published meter formula (dollars)"); ax.set_ylabel("trips"); ax.set_title("How close is the published meter formula?")
within = float((resid.abs() <= 1).mean()); rep.result("share of metered trips within $1 of the published formula %", round(100 * within, 1))
rep.fig(fig, "formula_residual", f"For metered city trips the published formula (3.00 + 0.70 per max of minutes and 5 times miles) lands within one dollar of the real fare {100*within:.0f}% of the time; the median gap is ${resid.median():+.2f}. Part 2 checks what a model adds on top.", SEC4)

# %% [markdown]
# ## 6. Tips: the cash trap

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
pp = d.groupby("pay").agg(any_tip=("tip_amount", lambda s: (s > 0).mean() * 100), n=("pay", "size")); pp = pp[pp.n >= 30].sort_values("n", ascending=False)
axs[0].bar(pp.index, pp.any_tip, color="#7030a0"); [axs[0].text(i, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=8) for i, v in enumerate(pp.any_tip)]; axs[0].set_ylabel("% of trips with a tip above $0"); axs[0].set_title("Any tip, by payment type"); axs[0].tick_params(axis="x", rotation=30)
allm = d.dropna(subset=["tip_share"]); allm = allm[allm.tip_share < 1]
naive, honest = allm.tip_share.mean() * 100, allm[allm.payment_type == 1].tip_share.mean() * 100
axs[1].bar(["all payment types", "card payers only"], [naive, honest], color=["#c0504d", "#70ad47"]); axs[1].set_ylabel("mean tip share %"); axs[1].set_title("Mean tip share")
for i, v in enumerate([naive, honest]): axs[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom")
bp = allm.groupby("pay").tip_share.mean() * 100
axs[2].bar(bp.index, bp.values, color="#4472c4"); [axs[2].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8) for i, v in enumerate(bp.values)]; axs[2].tick_params(axis="x", rotation=30); axs[2].set_title("Mean tip share by payment type"); axs[2].set_ylabel("%")
rep.result("mean tip share all payers %", round(naive, 2)); rep.result("mean tip share card payers %", round(honest, 2))
rep.fig(fig, "cash_trap", f"Averaging tips over every trip gives {naive:.2f}%; card payers alone give {honest:.2f}%. The gap of {honest-naive:.2f} points is the cash trap: the meter does not see cash tips, so cash rows show a tip of zero ({100*tc:.1f}% have any tip). The tip model uses card trips only.", SEC5)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(ts.clip(0, .6), bins=120, color="#7030a0")
for b in (.20, .25, .30): ax.axvline(b, color="orange", lw=.8, ls="--")
ax.set_xlabel("tip as a share of the bill before the tip"); ax.set_ylabel("card trips"); ax.set_title("Card tip share: spikes at the screen buttons")
zero_sh = float((ts == 0).mean())
rep.result("card trips with zero tip %", round(100 * zero_sh, 1))
rep.fig(fig, "tip_share_hist", f"Spikes sit on the 20%, 25% and 30% buttons ({', '.join(f'{int(b*100)}%: {v:.1f} times its neighbours' for b, v in rat.items())}); {100*zero_sh:.0f}% of card trips tip nothing. A model that predicts one smooth number will miss this lumpy shape, which is why I also score the share of trips it gets close.", SEC5)

# %%
bt = card.dropna(subset=["tip_share"]); bt = bt[bt.tip_share < 1].groupby("pu_borough").tip_share.agg(["mean", "std", "size"]); bt = bt[bt["size"] >= 30]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
se = np.clip(1.96 * bt["std"] / np.sqrt(bt["size"]), 0, None)
ax.bar(bt.index, bt["mean"] * 100, yerr=se * 100, color="#4472c4", capsize=4); ax.set_ylabel("mean tip share % (95% range)"); ax.set_title("Card tip share by pickup borough")
tb = bt["mean"].idxmax(); lb = bt["mean"].idxmin()
rep.fig(fig, "tip_borough", f"Mean card tip share is highest for pickups in {tb} ({100*bt['mean'].max():.1f}%) and lowest in {lb} ({100*bt['mean'].min():.1f}%). The whiskers show how well each mean is pinned down, they are wide where trips are few.", SEC5)

# %%
fig, ax = plt.subplots(figsize=(8, 4))
fb = cc.groupby(pd.cut(cc.fare_amount, [0, 6, 10, 15, 20, 30, 45, 70, 200]), observed=True).tip_share.agg(["mean", "size"])
ax.plot(range(len(fb)), fb["mean"] * 100, "o-", color="#7030a0"); ax.set_xticks(range(len(fb))); ax.set_xticklabels([str(i) for i in fb.index], rotation=30, fontsize=8)
ax.set_xlabel("metered fare dollars"); ax.set_ylabel("mean tip share %"); ax.set_title("Tip share by fare size (card payers)")
rep.fig(fig, "tip_vs_fare", f"Mean tip share goes from {100*fb['mean'].iloc[0]:.1f}% on the smallest fares to {100*fb['mean'].iloc[-1]:.1f}% on the largest; rank correlation {rho:+.3f}. This is the hypothesis H9 result drawn out.", SEC5)
print("figures:", rep.count())
