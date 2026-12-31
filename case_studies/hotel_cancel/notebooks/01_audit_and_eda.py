# %% [markdown]
# # Hotel cancellations, part 1: cleaning, then exploring with guesses
#
# Part 0 found the traps. Here I (A) clean the data with one logged reason and count per rule, then (B) explore it. For exploring I write my **guess first**, then test it, then say plainly whether I was right.
#
# **One rule I set for myself.** The final exam is every booking arriving in 2017. I split by date (arrivals up to 31 Dec 2016 are the *practice data*, arrivals in 2017 are the *exam*) and I explore only the practice data here. If I looked at the exam while exploring, my ideas would be tuned to it and its score would flatter me.
# **Why a date split and not a random one:** the hotel will use the model on bookings that have not happened yet. A random split lets the model learn from the future to predict the past, which is not possible in real life.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from reportkit import Report, stage
from data import load_raw, clean, audit, DEV_END, MONTHS, out_dir
from features import add_features, NUM, CAT, LATE_NUM
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report(out_dir(PROJ))
SEC = "1. Cleaning and exploring"
VERDICTS = {}
def V(h, holds, text):
    VERDICTS[h] = bool(holds)
    display(Markdown(f"**{h}: {'RIGHT' if holds else 'WRONG'}.** {text}"))
def rate(g): return 100 * g.mean()

# %% [markdown]
# ## A. The audit and the cleaning rules
# **Why log every rule:** a cleaning step that nobody counted is a step nobody can check. Each rule below has a reason and a number of rows.

# %%
with stage("load", 180): raw = load_raw()
print(pd.Series(audit(raw), name="count").to_frame())
df, log = clean(raw)
f = add_features(df)
lg = pd.DataFrame(log, columns=["rule", "rows"]); display(lg)
print("rows before:", len(raw), " rows after:", len(df))

# %%
fig, ax = plt.subplots(figsize=(10, 3.6)); lg2 = lg.iloc[::-1]
ax.barh(lg2.rule, lg2.rows, color=["C4" if "missing" in r else "C3" for r in lg2.rule]); ax.set_xscale("symlog"); ax.set_xlabel("rows affected (log scale)")
for i, v in enumerate(lg2.rows): ax.text(v + .3, i, f"{v:,}", va="center")
rep.fig(fig, "cleaning_log", f"Rows dropped (red): {int(lg.rows[:3].sum())} out of {len(raw):,} ({100*lg.rows[:3].sum()/len(raw):.2f}%). Gaps filled with a label or a flag (purple): the large ones are company ({int(lg.rows[lg.rule.str.startswith('company')].iloc[0]):,}) and agent ({int(lg.rows[lg.rule.str.startswith('agent')].iloc[0]):,}). Cleaning barely shrinks the data.", SEC)
rep.result("rows dropped by cleaning", int(lg.rows[:3].sum())); rep.result("rows after cleaning", len(df))

# %% [markdown]
# **Note A1 (duplicates).** A big number of rows are exact copies of another row in every column. I keep them. The reason: at a hotel, two people booking the same room type, from the same country, with the same price and lead time on the same day is normal (think of a tour group booking five identical rooms), and with no booking id I cannot prove any of them is a copy. Dropping them would delete real demand. I check in part 2 how much they change the score.

# %%
ndup = audit(raw)["exact duplicate rows"]
dup = raw.drop(columns=["arrival_date", "status_date"]).duplicated(keep=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
sg = raw.assign(d=dup).groupby("market_segment").d.mean().sort_values() * 100
ax[0].barh(sg.index, sg.values, color="C0"); ax[0].set_xlabel("% of rows that have an identical twin"); ax[0].set_title("which segments have twins?")
cr = raw.groupby(dup).is_canceled.mean() * 100; ax[1].bar(["no twin", "has twin"], cr.values, color=["C2", "C3"]); ax[1].set_ylabel("% cancelled"); ax[1].set_title("cancellation rate")
rep.fig(fig, "duplicates", f"{ndup:,} rows repeat an earlier row exactly ({100*ndup/len(raw):.0f}% of the file); they are most common in {sg.index[-1]} ({sg.iloc[-1]:.0f}% of its rows). Rows with a twin cancel {cr[True]:.0f}% of the time against {cr[False]:.0f}% for the rest, so they are not a harmless extra.", SEC)

# %% [markdown]
# **Note A2.** That chart changes how I read A1. Twins are common in group bookings (several identical rooms at once), which fits my explanation, and twins have a different cancellation rate, so removing them would change the answer. I keep them, and test the effect on the score in part 2.

# %% [markdown]
# ## B. Split by time, then look only at the practice data
# %%
dev = f[f.arrival_date <= DEV_END].reset_index(drop=True); exam_n = int((f.arrival_date > DEV_END).sum())
print(f"practice rows: {len(dev):,} (arrivals {dev.arrival_date.min():%Y-%m-%d} to {dev.arrival_date.max():%Y-%m-%d})   exam rows: {exam_n:,} (locked)")
rep.result("practice rows (arrivals to end 2016)", len(dev)); rep.result("exam rows (arrivals in 2017)", exam_n)
y = dev.is_canceled
print(f"practice cancellation rate: {rate(y):.1f}%")

# %% [markdown]
# ## C. The late-information columns (a second kind of leak)
# **Why before anything else:** `reservation_status` is the obvious leak. Part 0 hinted at quieter ones: columns that are filled in *after* the booking, so a model could not use them at booking time.
#
# **Guess C1:** parking spaces, room changes, booking changes and special requests each tell something about cancellation, and the first two look like leaks (a cancelled guest never parks a car or gets a room assigned).
# I test each column alone with AUC: the chance that a random cancelled booking scores higher on that column than a random kept one (0.5 = no information, above 0.5 = higher values mean more cancellation, below 0.5 = higher values mean fewer). Far from 0.5 either way = strong signal.

# %%
cand = {"parking spaces required": "required_car_parking_spaces", "room changed after booking": "room_changed", "booking changes": "booking_changes",
        "special requests": "total_of_special_requests", "lead time (known at booking)": "lead_time", "previous cancellations": "previous_cancellations",
        "price per night (adr)": "adr", "nights": "nights", "repeat guest": "is_repeated_guest"}
au = pd.Series({k: roc_auc_score(y, dev[v]) for k, v in cand.items()})
# the leak columns from part 0, turned into numbers
au["reservation_status (as 0/1/2)"] = roc_auc_score(y, dev.reservation_status.map({"Check-Out": 0, "Canceled": 1, "No-Show": 2}))
au["days from status date to arrival"] = roc_auc_score(y, (dev.arrival_date - dev.status_date).dt.days)
au = au.sort_values(); strength = (au - .5).abs()
fig, ax = plt.subplots(figsize=(9, 5)); col = ["C3" if k in ("reservation_status (as 0/1/2)", "days from status date to arrival") else "C1" if k in ("parking spaces required", "room changed after booking", "booking changes", "special requests") else "C0" for k in au.index]
ax.barh(au.index, au.values - .5, left=.5, color=col); ax.axvline(.5, color="k", lw=.8); ax.set_xlim(.2, 1.02); ax.set_xlabel("AUC of the single column (0.5 = no information)")
for i, v in enumerate(au.values): ax.text(v + (.01 if v >= .5 else -.01), i, f"{v:.2f}", va="center", ha="left" if v >= .5 else "right", fontsize=8)
rep.fig(fig, "single_column_auc", f"Alone, reservation_status reaches AUC {au['reservation_status (as 0/1/2)']:.2f} and the status-date gap {au['days from status date to arrival']:.2f} (red, the leaks). Of the late columns (orange), special requests ({au['special requests']:.2f}) sits furthest from 0.5, then room changes ({au['room changed after booking']:.2f}), booking changes ({au['booking changes']:.2f}) and parking spaces ({au['parking spaces required']:.2f}). Blue columns known at booking time are weaker: lead time {au['lead time (known at booking)']:.2f}, adr {au['price per night (adr)']:.2f}.", SEC)

# %%
pc = dev.groupby("is_canceled")[["required_car_parking_spaces", "total_of_special_requests", "booking_changes", "room_changed"]].mean().T
pc.columns = ["kept", "cancelled"]; display(pc.round(3))
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for a_, (c, t) in zip(ax, [("required_car_parking_spaces", "share asking for parking"), ("room_changed", "share with a different room"), ("booking_changes", "average booking changes"), ("total_of_special_requests", "average special requests")]):
    v = dev.groupby("is_canceled")[c].mean() * (100 if c in ("required_car_parking_spaces", "room_changed") else 1)
    if c == "required_car_parking_spaces": v = dev.assign(p=dev[c] > 0).groupby("is_canceled").p.mean() * 100
    a_.bar(["kept", "cancelled"], v.values, color=["C2", "C3"]); a_.set_title(t, fontsize=10)
    for i, x in enumerate(v.values): a_.text(i, x, f"{x:.2f}" if x < 5 else f"{x:.0f}", ha="center", va="bottom", fontsize=9)
rep.fig(fig, "late_columns", f"Among cancelled bookings {100*(dev[y==1].required_car_parking_spaces>0).mean():.1f}% asked for parking and {100*dev[y==1].room_changed.mean():.1f}% had a different room, against {100*(dev[y==0].required_car_parking_spaces>0).mean():.1f}% and {100*dev[y==0].room_changed.mean():.1f}% of kept bookings. Special requests average {dev[y==1].total_of_special_requests.mean():.2f} for cancelled and {dev[y==0].total_of_special_requests.mean():.2f} for kept.", SEC)

# %%
V("Guess C1", au["parking spaces required"] < .5 and au["room changed after booking"] < .5,
  f"Parking ({au['parking spaces required']:.2f}) and room changes ({au['room changed after booking']:.2f}) are strong signals in the direction I guessed. No cancelled booking at all asked for parking ({int((dev[y==1].required_car_parking_spaces>0).sum())} rows). Parking and a final room assignment only happen once the guest is really coming, so they describe the outcome. They are leaks of the quiet kind.")

# %% [markdown]
# **Decision C2.** I split the columns in two groups and decide it once, now, with the reason written down:
# * **Known at booking** (lead time, hotel, price, country, segment, deposit type, dates, guests, history): the main model uses only these. The hotel can score a booking the moment it arrives.
# * **Late information** (assigned room vs reserved room, booking changes, parking spaces, special requests): excluded from the main model. In part 2 I test one variant that adds them, only to show how much a model flatters itself when it is given them.
# Special requests is the hardest call: it can be entered at any time. I treat it as late because a request typed in the week before arrival is, in effect, a guest confirming they are coming.

# %% [markdown]
# ## D. Hypotheses about what drives cancellation
# I write the guess before each test. Rates below are the share cancelled, on the practice data.

# %% [markdown]
# **Guess D1:** the longer the gap between booking and arrival, the more likely a cancel (plans change; people book several hotels early and keep one).

# %%
bins = [-1, 7, 30, 60, 90, 180, 365, 800]; lab = ["0-7", "8-30", "31-60", "61-90", "91-180", "181-365", "366+"]
lb = pd.cut(dev.lead_time, bins, labels=lab); g = dev.groupby(lb, observed=True).is_canceled.agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(g.index.astype(str), 100 * g["mean"], color="C0"); ax[0].axhline(rate(y), color="k", ls="--", lw=1, label="overall"); ax[0].set_xlabel("lead time (days between booking and arrival)"); ax[0].set_ylabel("% cancelled"); ax[0].legend(); ax[0].set_title("cancellation rate by lead time")
for i, (m, n) in enumerate(zip(g["mean"], g["size"])): ax[0].text(i, 100 * m, f"n={n:,}", ha="center", va="bottom", fontsize=7, bbox=dict(fc="white", ec="none", pad=.5))
for v, c, n in [(0, "C2", "kept"), (1, "C3", "cancelled")]: ax[1].hist(np.log1p(dev.lead_time[y == v]), bins=60, alpha=.55, color=c, label=n, density=True)
ax[1].set_xlabel("log(1 + lead time)"); ax[1].set_ylabel("density"); ax[1].legend(); ax[1].set_title("shape of lead time by outcome")
rep.fig(fig, "lead_time", f"Cancellation climbs with lead time: {100*g['mean'].iloc[0]:.0f}% for bookings made within a week of arrival, {100*g['mean'].iloc[3]:.0f}% at 61-90 days and {100*g['mean'].iloc[-1]:.0f}% beyond a year. The median lead time is {dev.lead_time[y==1].median():.0f} days for cancelled and {dev.lead_time[y==0].median():.0f} for kept bookings.", SEC)
V("Guess D1", g["mean"].iloc[0] < g["mean"].iloc[3] < g["mean"].iloc[-1] or g["mean"].is_monotonic_increasing, f"The rate rises from {100*g['mean'].iloc[0]:.0f}% to {100*g['mean'].max():.0f}%. " + ("It rises steadily with every step." if g["mean"].is_monotonic_increasing else f"It does not rise at every step (the 181-365 and 366+ groups behave differently), so the pattern is a strong trend with bumps."))

# %% [markdown]
# **Guess D2:** bookings with a deposit cancel less, because the guest has money on the line. I expect Non Refund to be the lowest.

# %%
gd = dev.groupby("deposit_type", observed=True).is_canceled.agg(["mean", "size"])
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].bar(gd.index.astype(str), 100 * gd["mean"], color=["C0", "C3", "C1"]); ax[0].set_ylabel("% cancelled"); ax[0].set_title("cancellation rate by deposit type")
for i, (m, n) in enumerate(zip(gd["mean"], gd["size"])): ax[0].text(i, 100 * m, f"n={n:,}", ha="center", va="bottom", fontsize=8)
nr = dev[dev.deposit_type == "Non Refund"]
gs = nr.groupby("market_segment", observed=True).is_canceled.agg(["mean", "size"]).sort_values("size"); ax[1].barh(gs.index.astype(str), gs["size"], color="C4"); ax[1].set_xlabel("Non Refund bookings"); ax[1].set_title("who books Non Refund?")
gc = nr.groupby("country_grp", observed=True).is_canceled.agg(["mean", "size"]).sort_values("size"); ax[2].barh(gc.index.astype(str), 100 * gc["mean"], color="C3"); ax[2].set_xlabel("% cancelled among Non Refund"); ax[2].set_title("Non Refund cancel rate by country")
rep.fig(fig, "deposit_type", f"Non Refund bookings cancel {100*gd.loc['Non Refund','mean']:.0f}% of the time, the highest of all, against {100*gd.loc['No Deposit','mean']:.0f}% with No Deposit. {100*(nr.country_grp=='PRT').mean():.0f}% of Non Refund bookings are Portuguese and {100*(nr.market_segment.isin(['Groups','Offline TA/TO'])).mean():.0f}% come through Groups or Offline agents.", SEC)
V("Guess D2", gd.loc["Non Refund", "mean"] < gd.loc["No Deposit", "mean"], f"My guess was upside down. Non Refund is the highest, at {100*gd.loc['Non Refund','mean']:.0f}%. Cancelled non-refundable guests forfeit their money, which makes almost no commercial sense, so I do not read this as 'deposits cause cancellations'. It looks like a feature of how these two hotels record bookings (for example blocks of rooms held by agents and later released). I will not claim the deposit changes behaviour from this data.")

# %%
fig, ax = plt.subplots(figsize=(10, 4)); t = dev.groupby(["market_segment", "deposit_type"], observed=True).is_canceled.agg(["mean", "size"]).reset_index(); t = t[t["size"] >= 50]
pv = t.pivot(index="market_segment", columns="deposit_type", values="mean") * 100
nr_seg = pv["Non Refund"].dropna().index; nd_ = pv.loc[nr_seg, "No Deposit"]
sns.heatmap(pv, annot=True, fmt=".0f", cmap="RdYlGn_r", ax=ax, cbar_kws={"label": "% cancelled"}); ax.set_xlabel(""); ax.set_ylabel(""); ax.set_title("cancel rate by segment and deposit (cells with 50+ bookings)")
rep.fig(fig, "segment_deposit", f"Inside the same segment, Non Refund cancels {pv['Non Refund'].min():.0f}% to {pv['Non Refund'].max():.0f}% of the time, and No Deposit ranges {pv['No Deposit'].min():.0f}% to {pv['No Deposit'].max():.0f}%. Non Refund has 50 or more bookings in {len(nr_seg)} segments ({', '.join(nr_seg)}), where it cancels {pv.loc[nr_seg, 'Non Refund'].min():.0f}% to {pv.loc[nr_seg, 'Non Refund'].max():.0f}% against {nd_.min():.0f}% to {nd_.max():.0f}% for No Deposit. So the gap shows up in each of those {len(nr_seg)} segments and cannot be checked in the other {len(pv) - len(nr_seg)}.", SEC)

# %% [markdown]
# **Guess D3:** the City Hotel cancels more than the Resort (business and short trips are easier to drop than a holiday).

# %%
gh = dev.groupby("hotel", observed=True).is_canceled.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar(gh.index.astype(str), 100 * gh["mean"], color=["C0", "C1"]); ax.set_ylabel("% cancelled")
for i, (m, n) in enumerate(zip(gh["mean"], gh["size"])): ax.text(i, 100 * m, f"{100*m:.1f}%\nn={n:,}", ha="center", va="bottom")
ax.set_ylim(0, 100 * gh["mean"].max() * 1.25)
rep.fig(fig, "hotel_rate", f"The City Hotel cancels {100*gh.loc['City Hotel','mean']:.1f}% of bookings and the Resort Hotel {100*gh.loc['Resort Hotel','mean']:.1f}%, a gap of {100*(gh.loc['City Hotel','mean']-gh.loc['Resort Hotel','mean']):.1f} points.", SEC)
V("Guess D3", gh.loc["City Hotel", "mean"] > gh.loc["Resort Hotel", "mean"], f"The City Hotel is clearly higher ({100*gh.loc['City Hotel','mean']:.1f}% against {100*gh.loc['Resort Hotel','mean']:.1f}%). One model for both hotels would hide this, so hotel goes in as a feature, and I check the model per hotel in part 3.")

# %% [markdown]
# **Guess D4:** how the booking arrives matters. Online travel agents (Online TA) and Groups cancel most, Direct and Corporate least.

# %%
gm = dev.groupby("market_segment", observed=True).is_canceled.agg(["mean", "size"]).sort_values("mean"); gm = gm[gm["size"] >= 30]
gdc = dev.groupby("distribution_channel", observed=True).is_canceled.agg(["mean", "size"]).sort_values("mean"); gdc = gdc[gdc["size"] >= 30]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a_, gg, t in [(ax[0], gm, "market segment"), (ax[1], gdc, "distribution channel")]:
    a_.barh(gg.index.astype(str), 100 * gg["mean"], color="C0"); a_.axvline(rate(y), color="k", ls="--", lw=1); a_.set_xlabel("% cancelled"); a_.set_title(t)
    for i, (m, n) in enumerate(zip(gg["mean"], gg["size"])): a_.text(100 * m, i, f" n={n:,}", va="center", fontsize=8)
rep.fig(fig, "segment_channel", f"By market segment the cancel rate runs from {100*gm['mean'].min():.0f}% ({gm.index[0]}) to {100*gm['mean'].max():.0f}% ({gm.index[-1]}); the dashed line is the overall {rate(y):.0f}%. Online TA is {100*gm.loc['Online TA','mean']:.0f}% and Direct {100*gm.loc['Direct','mean']:.0f}%.", SEC)
V("Guess D4", gm.index[-1] in ("Groups", "Online TA") and gm.loc["Direct", "mean"] < gm.loc["Online TA", "mean"], f"The highest is {gm.index[-1]} ({100*gm['mean'].max():.0f}%), the lowest is {gm.index[0]} ({100*gm['mean'].min():.0f}%). Online TA ({100*gm.loc['Online TA','mean']:.0f}%) is well above Direct ({100*gm.loc['Direct','mean']:.0f}%) as guessed. " + ("Groups is also on the high side." if gm.loc["Groups", "mean"] > rate(y) / 100 else f"Groups ({100*gm.loc['Groups','mean']:.0f}%) is not as high as I expected."))

# %% [markdown]
# **Guess D5:** repeat guests and guests with no cancelling history cancel less; a past cancellation predicts another.

# %%
gr = dev.groupby("is_repeated_guest").is_canceled.agg(["mean", "size"])
pcb = pd.cut(dev.previous_cancellations, [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"]); gp = dev.groupby(pcb, observed=True).is_canceled.agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(["new guest", "repeat guest"], 100 * gr["mean"].values, color=["C0", "C2"]); ax[0].set_ylabel("% cancelled"); ax[0].set_title("repeat guest?")
for i, (m, n) in enumerate(zip(gr["mean"], gr["size"])): ax[0].text(i, 100 * m, f"n={n:,}", ha="center", va="bottom", fontsize=8)
ax[1].bar(gp.index.astype(str), 100 * gp["mean"], color="C3"); ax[1].set_xlabel("earlier cancellations by the same guest"); ax[1].set_title("history of cancelling")
for i, (m, n) in enumerate(zip(gp["mean"], gp["size"])): ax[1].text(i, 100 * m, f"n={n:,}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "guest_history", f"Repeat guests cancel {100*gr.loc[1,'mean']:.0f}% of the time against {100*gr.loc[0,'mean']:.0f}% for new guests. Guests with 1 earlier cancellation cancel {100*gp.loc['1','mean']:.0f}% of the time, and with no earlier cancellation {100*gp.loc['0','mean']:.0f}%.", SEC)
V("Guess D5", gr.loc[1, "mean"] < gr.loc[0, "mean"] and gp.loc["1", "mean"] > gp.loc["0", "mean"], f"Repeat guests are lower ({100*gr.loc[1,'mean']:.0f}% against {100*gr.loc[0,'mean']:.0f}%) and a past cancellation raises the rate to {100*gp.loc['1','mean']:.0f}%. Both halves of the guess hold. A rate of {100*gp.loc['1','mean']:.0f}% for guests with exactly one earlier cancellation is so high that I suspect it overlaps with the Non Refund group from D2, so I treat it as a data quirk to watch. Repeat guests are few (n={gr.loc[1,'size']:,}), so the effect has a small audience.")

# %% [markdown]
# **Guess D6:** price per night and length of stay: higher prices and longer stays mean a bigger commitment and more cancelling.

# %%
ab = pd.qcut(dev.adr[dev.adr > 0], 8, duplicates="drop"); ga = dev[dev.adr > 0].groupby(ab, observed=True).is_canceled.mean() * 100
nb = pd.cut(dev.nights, [-1, 0, 1, 2, 3, 5, 7, 100], labels=["0", "1", "2", "3", "4-5", "6-7", "8+"]); gn = dev.groupby(nb, observed=True).is_canceled.agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(range(len(ga)), ga.values, color="C0"); ax[0].set_xticks(range(len(ga)), [f"${int(i.left)}-{int(i.right)}" for i in ga.index], rotation=35); ax[0].set_ylabel("% cancelled"); ax[0].set_title("price per night (eight equal-sized groups)")
ax[1].bar(gn.index.astype(str), 100 * gn["mean"], color="C1"); ax[1].set_xlabel("nights booked"); ax[1].set_title("length of stay")
pl_ = [f"${int(i.left)}-{int(i.right)}" for i in ga.index]; pk_ = gn["mean"].idxmax()
rep.fig(fig, "price_and_nights", f"Neither curve climbs steadily. Across the eight price groups the rate is {ga.iloc[0]:.0f}% in the cheapest, {ga.iloc[-1]:.0f}% in the dearest and highest at {ga.max():.0f}% for {pl_[int(np.argmax(ga.values))]}. By nights booked it goes from {100*gn['mean'].iloc[1]:.0f}% for 1 night up to {100*gn['mean'].max():.0f}% for {pk_} and back to {100*gn['mean'].iloc[-1]:.0f}% for 8 or more.", SEC)
V("Guess D6", ga.iloc[-1] > ga.iloc[0] and gn["mean"].iloc[-1] > gn["mean"].iloc[1], f"Price group {ga.iloc[0]:.0f}% to {ga.iloc[-1]:.0f}%, nights {100*gn['mean'].iloc[1]:.0f}% to {100*gn['mean'].iloc[-1]:.0f}%. " + ("Both end higher than they start, though neither climbs steadily." if ga.iloc[-1] > ga.iloc[0] and gn['mean'].iloc[-1] > gn['mean'].iloc[1] else "At least one of the two does not rise, so my 'bigger commitment' idea is only partly right."))

# %% [markdown]
# **Guess D7:** country matters: Portuguese guests (the home market, easy to rebook) cancel more than foreign guests.

# %%
gcn = dev.groupby("country_grp", observed=True).is_canceled.agg(["mean", "size"]).sort_values("mean")
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh(gcn.index.astype(str), 100 * gcn["mean"], color=["C3" if c == "PRT" else "C0" for c in gcn.index]); ax.axvline(rate(y), color="k", ls="--", lw=1); ax.set_xlabel("% cancelled")
for i, (m, n) in enumerate(zip(gcn["mean"], gcn["size"])): ax.text(100 * m, i, f" n={n:,}", va="center", fontsize=8)
nonprt = dev[dev.country_grp != "PRT"].is_canceled.mean()
rep.fig(fig, "country_rate", f"Portugal cancels {100*gcn.loc['PRT','mean']:.0f}% of the time against {100*nonprt:.0f}% for everyone else combined. Among the ten biggest countries the rate runs from {100*gcn['mean'].drop('Other').min():.0f}% ({gcn['mean'].drop('Other').idxmin()}) to {100*gcn['mean'].drop('Other').max():.0f}% ({gcn['mean'].drop('Other').idxmax()}).", SEC)
V("Guess D7", gcn.loc["PRT", "mean"] > nonprt, f"Portugal is {100*gcn.loc['PRT','mean']:.0f}% against {100*nonprt:.0f}% for non-Portuguese guests, so the home market is the one that cancels most. Part of this is the Non Refund quirk from D2 (almost all of it is Portuguese).")

# %% [markdown]
# ## E. Drift: does cancellation behave the same over time?
# **Why this matters for the model:** a model learned on 2015-2016 is used in 2017. If cancellation rates move around, the 2017 score will be lower than the practice score. I look here only inside the practice data (2015 and 2016). The 2017 exam stays locked until part 3.
#
# **Guess E1:** the cancel rate is steady over time within each hotel, with a summer bump.

# %%
dev["ym"] = dev.arrival_date.dt.to_period("M")
tm = dev.groupby(["ym", "hotel"], observed=True).is_canceled.mean().unstack() * 100
fig, ax = plt.subplots(figsize=(11, 3.9)); tm.plot(ax=ax, marker="o", ms=3); ax.set_ylabel("% cancelled"); ax.set_xlabel("arrival month"); ax.set_title("cancellation rate by arrival month and hotel")
rep.fig(fig, "drift_by_month", f"Month by month the City Hotel rate ranges from {tm['City Hotel'].min():.0f}% to {tm['City Hotel'].max():.0f}% and the Resort from {tm['Resort Hotel'].min():.0f}% to {tm['Resort Hotel'].max():.0f}% (2015-2016 only). The City Hotel is above the Resort in {int((tm['City Hotel']>tm['Resort Hotel']).sum())} of {len(tm)} months.", SEC)

# %%
mm = dev.groupby([dev.arrival_date.dt.month, "hotel"], observed=True).is_canceled.mean().unstack() * 100
yy = dev.groupby(["arrival_date_year", "hotel"], observed=True).is_canceled.agg(["mean", "size"]).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); mm.plot(ax=ax[0], marker="o"); ax[0].set_xticks(range(1, 13), [m[:3] for m in MONTHS]); ax[0].set_xlabel("arrival month (2015 and 2016 pooled)"); ax[0].set_ylabel("% cancelled"); ax[0].set_title("seasonal shape")
pv2 = yy.pivot(index="arrival_date_year", columns="hotel", values="mean") * 100; pv2.plot.bar(ax=ax[1], rot=0); ax[1].set_ylabel("% cancelled"); ax[1].set_title("by arrival year (2015 covers only Jul-Dec)")
rep.fig(fig, "season_and_year", f"By calendar month the City Hotel peaks in {MONTHS[int(mm['City Hotel'].idxmax())-1]} ({mm['City Hotel'].max():.0f}%) and is lowest in {MONTHS[int(mm['City Hotel'].idxmin())-1]} ({mm['City Hotel'].min():.0f}%); the Resort peaks in {MONTHS[int(mm['Resort Hotel'].idxmax())-1]} ({mm['Resort Hotel'].max():.0f}%). City Hotel 2015 versus 2016: {pv2.loc[2015,'City Hotel']:.0f}% versus {pv2.loc[2016,'City Hotel']:.0f}%.", SEC)
span = (tm.max() - tm.min())
V("Guess E1", (span < 10).all(), f"The monthly rate is not steady: it swings by {span['City Hotel']:.0f} points at the City Hotel and {span['Resort Hotel']:.0f} points at the Resort within just two years. There is a seasonal pattern, and the hotels differ. Month and hotel go in as features, and the time-ordered cross-validation in part 2 will show whether a model trained on the past survives the shifts.")

# %% [markdown]
# **Guess E2:** the booking mix drifts too: lead times and price per night change over the months, even before cancellation does.

# %%
mix = dev.groupby(["ym", "hotel"], observed=True).agg(lead=("lead_time", "median"), adr=("adr", "median")).unstack()
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
mix["lead"].plot(ax=ax[0], marker="o", ms=3); ax[0].set_title("median lead time (days)"); ax[0].set_xlabel("arrival month")
mix["adr"].plot(ax=ax[1], marker="o", ms=3); ax[1].set_title("median price per night"); ax[1].set_xlabel("arrival month")
rep.fig(fig, "drift_mix", f"The median lead time of City Hotel bookings ranges from {mix['lead']['City Hotel'].min():.0f} to {mix['lead']['City Hotel'].max():.0f} days across months, and the median price per night from ${mix['adr']['City Hotel'].min():.0f} to ${mix['adr']['City Hotel'].max():.0f}. The inputs change with the season as well as the cancel rate.", SEC)
V("Guess E2", (mix["lead"].max() - mix["lead"].min()).max() > 20, f"Lead time medians move by up to {(mix['lead'].max()-mix['lead'].min()).max():.0f} days and price medians by up to ${(mix['adr'].max()-mix['adr'].min()).max():.0f}. The mix of bookings drifts, so I expect some loss of accuracy on future months.")

# %% [markdown]
# ## F. A model-free ranking of every booking-time column
# **Why:** one more independent way to see which columns carry signal, before any model. Mutual information measures how much knowing a column reduces the uncertainty about cancel or not (0 = nothing, bigger = more). Unlike a straight-line correlation it also catches curved and on/off patterns.

# %%
cols = NUM + CAT
Xm = dev[cols].copy()
for c in CAT: Xm[c] = Xm[c].cat.codes
smp = Xm.sample(min(len(Xm), 20000), random_state=0)
with stage("mutual information", 240): mi = pd.Series(mutual_info_classif(smp, dev.loc[smp.index, "is_canceled"], discrete_features=[c in CAT for c in cols], random_state=0), index=cols).sort_values()
fig, ax = plt.subplots(figsize=(8, 7)); ax.barh(mi.index, mi.values, color=["C3" if c in CAT else "C0" for c in mi.index]); ax.set_xlabel("mutual information with cancelled / kept"); ax.set_title("which columns carry signal? (red = categories)")
rep.fig(fig, "mutual_information", f"The three most informative columns are {', '.join(mi.index[::-1][:3])}; the least informative is {mi.index[0]}. The top column has {mi.max()/max(mi.median(),1e-6):.0f} times the signal of the median column.", SEC)
rep.result("top mutual-information column", mi.index[-1])

# %% [markdown]
# ## G. What I learned and take to part 2
# %%
said = {"Guess C1": "parking and room change are leaks", "Guess D1": "longer lead time, more cancelling", "Guess D2": "deposits cancel less", "Guess D3": "City cancels more than Resort", "Guess D4": "Online TA high, Direct low",
        "Guess D5": "repeat guests lower, past cancellation raises", "Guess D6": "higher price and longer stay, more cancelling", "Guess D7": "Portuguese guests cancel more", "Guess E1": "rate steady over time", "Guess E2": "booking mix drifts over months"}
vt = pd.DataFrame({"what I thought": pd.Series(said), "verdict": pd.Series({k: "right" if v else "wrong" for k, v in VERDICTS.items()})}); display(vt)
rep.result("guesses right / total", f"{sum(VERDICTS.values())} / {len(VERDICTS)}")
print("figures so far:", rep.count())

# %% [markdown]
# **What changes in part 2:**
# 1. Train only on columns known at booking time (decision C2). Late-information columns appear only in one clearly labelled experiment.
# 2. Deposit type is a strong column, and I will say in the write-up that it does not tell us why guests cancel.
# 3. Cross-validation goes forward in time (train on earlier months, test on the next block), to match the drift in section E.
# 4. Hotel and month are features. Both hotels are checked separately in part 3.
