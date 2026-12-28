# %% [markdown]
# # Inside Airbnb London, part 1: clean, look, and test my guesses
#
# **Plan.** (1) apply cleaning rules and count what each one removes, (2) draw maps and price/occupancy economics, (3) read the review text signals, (4) test guesses that I wrote down BEFORE looking.
#
# **The sealed exam.** Before any chart, I set aside whole boroughs for a final exam (chosen by a seeded shuffle). From here to the end of notebook 02, every statistic and every model uses only the other boroughs ("dev"). Maps show the sealed boroughs in grey. Exam rows whose host also has a dev listing are set aside too, so no host sits on both sides.
#
# **Words.** *Dormant* = a listing with zero bookable nights in the next 365 days. *Active* = at least one bookable night. *Commercial host* = a host with 5 or more listings.

# %%
import sys, pathlib, warnings, os
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from data import SMOKE, DATA, load_table, load_geo, load_meta, type_listings, clean, audit, borough_polygons
from features import get_table, exam_boroughs, GROUPS, AMEN, TOPIC_COLS
from text import TOPICS
from geo import choropleth, outline
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report("/tmp/airbnb_smoke" if SMOKE else PROJ)
SEC = {"A": "01 Cleaning and missing data", "B": "02 Maps", "C": "03 Price economics", "D": "04 Occupancy economics", "E": "05 Review text", "F": "06 Statistics and hypotheses"}
poly = borough_polygons(load_geo())

with stage("clean and build", 900):
    raw = load_table("listings")
    typed = type_listings(raw)
    audit_counts = audit(typed)
    cleaned, log = clean(typed)
    allrows = get_table(force=True)
sealed = set(exam_boroughs(allrows))
dev = allrows[allrows["split"] == "dev"].reset_index(drop=True)
dp = dev[dev["priced"]].reset_index(drop=True)
print("all listings", len(allrows), "| dev", len(dev), "| dev with price", len(dp), "| sealed boroughs", sorted(sealed))
print("split counts:", allrows["split"].value_counts().to_dict())
rep.result("listings after cleaning", int(len(allrows)))
rep.result("dev listings", int(len(dev))); rep.result("dev listings with a price", int(len(dp)))
rep.result("sealed exam boroughs", ", ".join(sorted(sealed)))

# %% [markdown]
# ## A. Cleaning, with a count for every rule
# **Why:** each rule is a decision. Counting what it removes shows whether the decision matters.

# %%
L = pd.DataFrame(log, columns=["rule", "rows"]); L = L[L["rows"] > 0] if (L["rows"] > 0).any() else L
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh([r[:70] for r in L["rule"]][::-1], L["rows"][::-1], color="#e45756"); ax.set_xlabel("listings removed")
ax.set_title("Cleaning rules and what each removes")
tot = int(sum(r for _, r in log))
rep.fig(fig, "cleaning_log", f"The rules removed {tot:,} of {len(typed):,} listings ({tot / len(typed):.2%}). The biggest rule is '{max(log, key=lambda x: x[1])[0][:60]}' with {max(r for _, r in log):,} rows." if tot else "No listing needed to be removed by the row rules in this run.", SEC["A"])
for k, v in audit_counts.items(): print(f"{v:>8,}  {k}")

# %%
gap = (allrows.groupby("priced")[[c for c in allrows.columns if allrows[c].dtype != "O" and str(allrows[c].dtype) not in ("category", "string") and c not in ("id", "host_id", "price", "log_price", "priced")]].apply(lambda g: g.isna().mean())).T
gap.columns = ["no price", "with price"];  gap["gap"] = (gap["no price"] - gap["with price"]).abs()
gap = gap.sort_values("gap", ascending=False).head(14)[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
y = np.arange(len(gap)); ax.barh(y - .2, gap["with price"] * 100, .4, label="has price", color="#4c78a8"); ax.barh(y + .2, gap["no price"] * 100, .4, label="no price", color="#f58518")
ax.set_yticks(y); ax.set_yticklabels(gap.index); ax.set_xlabel("% empty"); ax.legend(); ax.set_title("Which columns are empty differently when price is missing?")
top = gap.index[-1]
rep.fig(fig, "empty_by_price_status", f"The column whose emptiness differs most between priced and unpriced listings is '{top}' ({gap.loc[top, 'with price']:.0%} empty with a price, {gap.loc[top, 'no price']:.0%} without). Unpriced listings are a different population (mostly dormant).", SEC["A"])

# %%
dorm_p = allrows.loc[allrows["availability_365"] == 0, "priced"].mean(); act_p = allrows.loc[allrows["availability_365"] > 0, "priced"].mean()
band = pd.cut(allrows["availability_365"], [-1, 0, 30, 90, 200, 365], labels=["0", "1-30", "31-90", "91-200", "201-365"])
g = allrows.groupby(band, observed=True)["priced"].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(g.index.astype(str), g["mean"] * 100, color="#59a14f")
ax.set_xlabel("bookable nights in the next 365 days"); ax.set_ylabel("% of listings that show a price"); ax.set_title("Price is shown only for bookable homes")
rep.fig(fig, "priced_share_by_availability", f"{act_p:.0%} of active listings show a price against {dorm_p:.0%} of dormant ones. So the price model is trained on bookable homes and every price statement in this study is about them.", SEC["A"])

# %%
p = allrows["price"].dropna()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(p, bins=80, color="#4c78a8"); ax[0].set_xlabel("price per night (pounds)"); ax[0].set_ylabel("listings"); ax[0].set_title("Price: long right tail")
ax[1].hist(np.log(p), bins=60, color="#59a14f"); ax[1].set_xlabel("log of price"); ax[1].set_title("Log price: close to a bell")
sk, sk2 = stats.skew(p), stats.skew(np.log(p))
rep.fig(fig, "price_vs_log_price", f"Price has skew {sk:.1f}; its log has skew {sk2:.1f} (0 is symmetric). I model log price, so a miss of 10% costs the same at 50 pounds and at 500.", SEC["A"])

# %% [markdown]
# ## B. Maps (dev boroughs only; grey = sealed for the exam, or no data)
# **Why maps:** price and occupancy are place stories. A map shows structure a table of 33 numbers hides, and it tells me whether borough boundaries are a sensible unit for validation.

# %%
def map_fig(values, title, name, take, label, cmap="viridis", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    pc = choropleth(ax, poly, values, sealed=sealed, cmap=cmap, vmin=vmin, vmax=vmax)
    cb = fig.colorbar(pc, ax=ax, shrink=.7); cb.set_label(label); ax.set_title(title)
    rep.fig(fig, name, take, SEC["B"])

def top_bot(s, fmt="{:.0f}"):
    s = s.dropna()
    if not len(s): return "no borough has enough data in this run"
    return f"highest {s.idxmax()} ({fmt.format(s.max())}), lowest {s.idxmin()} ({fmt.format(s.min())})"

fig, ax = plt.subplots(figsize=(7.5, 6)); outline(ax, poly)
hb = ax.hexbin(dev["longitude"], dev["latitude"], gridsize=55, bins="log", cmap="magma_r", mincnt=1, linewidths=0)
fig.colorbar(hb, ax=ax, shrink=.7).set_label("listings (log scale)"); ax.set_title("Where the listings are (dev boroughs)")
rep.fig(fig, "map_density", f"The densest hexagon holds {int(hb.get_array().max()) if hb.get_array().size else 0} listings. Listings thin out with distance from the centre; {(dev['dist_centre_km'] <= 5).mean():.0%} of dev listings sit within 5 km of Charing Cross.", SEC["B"])

bor = dp.groupby("neighbourhood_cleansed")["price"].agg(["median", "size"]); bor = bor[bor["size"] >= 5]
map_fig(bor["median"].to_dict(), "Median nightly price by borough", "map_median_price", f"Median price by borough: {top_bot(bor['median'], '{:.0f} pounds')}. Only boroughs with at least 5 priced listings are coloured.", "pounds per night", "YlOrRd")
ent = dev.groupby("neighbourhood_cleansed")["room_type"].apply(lambda s: (s == "Entire home/apt").mean())
map_fig(ent.to_dict(), "Share of listings that are entire homes", "map_entire_share", f"Entire-home share by borough: {top_bot(ent * 100, '{:.0f}%')}.", "share of listings", "Blues", 0, 1)
dorm = dev.groupby("neighbourhood_cleansed")["availability_365"].apply(lambda s: (s == 0).mean())
map_fig(dorm.to_dict(), "Share of listings that are dormant", "map_dormant", f"Dormant share (no bookable night all year) by borough: {top_bot(dorm * 100, '{:.0f}%')}.", "share of listings", "Greys", 0, 1)
act = dev[dev["availability_365"] > 0]
un = act.groupby("neighbourhood_cleansed")["share_unavail"].median()
map_fig(un.to_dict(), "Typical unavailable share, active listings", "map_unavailable", f"Median share of nights unavailable among active listings: {top_bot(un * 100, '{:.0f}%')}. Unavailable = booked or blocked.", "share of nights", "PuBu", 0, 1)
nz = dev.groupby("neighbourhood_cleansed")["tx_noise"].median()
map_fig(nz.to_dict(), "How often reviews mention noise", "map_noise", f"Median share of reviews mentioning noise by borough: {top_bot(nz * 100, '{:.1f}%')} (needs 3+ English reviews per listing)." if nz.notna().any() else "Too few listings carry review text in this run to colour the map.", "share of reviews", "Oranges")

# %%
fig, ax = plt.subplots(figsize=(7.5, 6)); outline(ax, poly)
hb = ax.hexbin(dp["longitude"], dp["latitude"], C=dp["log_price"], reduce_C_function=np.median, gridsize=45, mincnt=4, cmap="YlOrRd", linewidths=0)
fig.colorbar(hb, ax=ax, shrink=.7).set_label("median log price"); ax.set_title("Median price on a fine grid (cells with 4+ listings)")
core = dp.loc[dp["dist_centre_km"] <= 3, "price"].median(); outer = dp.loc[dp["dist_centre_km"] > 12, "price"].median()
rep.fig(fig, "map_grid_price", f"On the grid, the median price within 3 km of the centre is {core:.0f} pounds against {outer:.0f} beyond 12 km. Price changes inside one borough too, so a borough is a coarse unit.", SEC["B"])

fig, ax = plt.subplots(figsize=(8, 4.4))
h = ax.hexbin(dp["dist_centre_km"], dp["log_price"], gridsize=40, bins="log", cmap="Blues", mincnt=1)
bins = pd.cut(dp["dist_centre_km"], np.arange(0, 32, 2)); m = dp.groupby(bins, observed=True)["log_price"].median()
ax.plot([i.mid for i in m.index], m.values, color="#d62728", lw=2, label="median per 2 km"); ax.legend()
ax.set_xlabel("distance to Charing Cross (km)"); ax.set_ylabel("log price"); ax.set_title("Price against distance to the centre")
rho = stats.spearmanr(dp["dist_centre_km"], dp["log_price"])[0]
rep.fig(fig, "price_vs_distance", f"Rank correlation between distance to the centre and price is {rho:.2f} (-1 = price always falls with distance). The median line {'falls' if np.exp(m.dropna().iloc[-1]) < np.exp(m.iloc[0]) else 'rises'} from {np.exp(m.iloc[0]):.0f} pounds in the first 2 km to {np.exp(m.dropna().iloc[-1]):.0f} pounds in the last band shown.", SEC["B"])

# %% [markdown]
# ## C. Price economics
# **Why:** before modelling, I want to know which simple facts explain most of the price. A model that cannot beat these facts is not worth building.

# %%
order = [r for r in ["Entire home/apt", "Hotel room", "Private room", "Shared room"] if r in dp["room_type"].astype(str).unique()]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.boxplot([dp.loc[dp["room_type"].astype(str) == r, "price"] for r in order], showfliers=False)
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels([f"{r}\n(n={int((dp['room_type'].astype(str) == r).sum()):,})" for r in order])
ax.set_yscale("log"); ax.set_ylabel("price per night (log scale)"); ax.set_title("Price by room type")
med = dp.groupby(dp["room_type"].astype(str))["price"].median()
ratio = med.get("Entire home/apt", np.nan) / med.get("Private room", np.nan)
rep.fig(fig, "price_by_room_type", f"Median price: entire home {med.get('Entire home/apt', np.nan):.0f} pounds, private room {med.get('Private room', np.nan):.0f} pounds, so an entire home costs {ratio:.1f} times a private room.", SEC["C"])

ent_p = dp[dp["room_type"].astype(str) == "Entire home/apt"].copy(); ent_p["ppg"] = ent_p["price"] / ent_p["accommodates"]
a = ent_p.groupby(ent_p["accommodates"].clip(upper=10))["ppg"].quantile([.25, .5, .75]).unstack()
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.fill_between(a.index, a[.25], a[.75], alpha=.25, color="#4c78a8"); ax.plot(a.index, a[.5], marker="o", color="#4c78a8")
ax.set_xlabel("guests the home sleeps (10 = 10 or more)"); ax.set_ylabel("price per guest per night"); ax.set_title("Entire homes: price per guest falls as homes get bigger")
small = a.loc[a.index <= 2, .5].mean(); big = a.loc[a.index >= 6, .5].mean() if (a.index >= 6).any() else np.nan
rep.fig(fig, "price_per_guest", f"For entire homes the median price per guest is about {small:.0f} pounds for homes sleeping 1-2 and {big:.0f} pounds for homes sleeping 6 or more ({'cheaper' if big < small else 'not cheaper'} per head).", SEC["C"])

bb = dp.groupby("neighbourhood_cleansed")["price"].describe(percentiles=[.25, .5, .75]); bb = bb[bb["count"] >= 5].sort_values("50%")
fig, ax = plt.subplots(figsize=(7.5, max(4, .25 * len(bb)) + .5))
ax.hlines(range(len(bb)), bb["25%"], bb["75%"], color="#4c78a8", lw=4, alpha=.5); ax.plot(bb["50%"], range(len(bb)), "o", color="#d62728")
ax.set_yticks(range(len(bb))); ax.set_yticklabels(bb.index, fontsize=8); ax.set_xlabel("price per night (bar = middle half, dot = median)"); ax.set_title("Price range inside each dev borough")
spread = (bb["75%"] / bb["25%"]).median()
rep.fig(fig, "price_by_borough", f"Medians run from {bb['50%'].min():.0f} ({bb['50%'].idxmin()}) to {bb['50%'].max():.0f} pounds ({bb['50%'].idxmax()}). Inside a typical borough the upper quartile is {spread:.1f} times the lower quartile, so most price variation sits inside boroughs.", SEC["C"])

pv = dp.assign(beds=dp["bedrooms"].clip(0, 4)).pivot_table(index="beds", columns=dp["room_type"].astype(str), values="price", aggfunc="median")
fig, ax = plt.subplots(figsize=(7, 3.6)); im = ax.imshow(pv.values, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(pv.columns, fontsize=8); ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels([f"{int(i)}{'+' if i == 4 else ''} bedrooms" for i in pv.index]); ax.grid(False)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        if np.isfinite(pv.values[i, j]): ax.text(j, i, f"{pv.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax).set_label("median price"); ax.set_title("Median price by bedrooms and room type")
e = pv["Entire home/apt"].dropna() if "Entire home/apt" in pv else pd.Series(dtype=float)
rep.fig(fig, "price_bedrooms_room", f"For entire homes the median goes from {e.iloc[0]:.0f} pounds (fewest bedrooms) to {e.iloc[-1]:.0f} pounds (most shown)." if len(e) > 1 else "Too few entire homes to read the bedroom ladder in this run.", SEC["C"])

# amenity premium inside same room type and size
cell = dp["room_type"].astype(str) + "|" + dp["accommodates"].clip(upper=8).astype(str)
prem = {}
for k in AMEN:
    c = dp[f"am_{k}"]
    df_ = pd.DataFrame({"cell": cell, "has": c, "y": dp["log_price"]})
    gg = df_.groupby(["cell", "has"])["y"].agg(["mean", "size"]).unstack("has")
    if gg.shape[1] < 4: continue
    ok = gg[("size", 0)].ge(10) & gg[("size", 1)].ge(10)
    if ok.sum() == 0: continue
    w = np.minimum(gg.loc[ok, ("size", 0)], gg.loc[ok, ("size", 1)])
    prem[k] = float(np.average(gg.loc[ok, ("mean", 1)] - gg.loc[ok, ("mean", 0)], weights=w))
prem = pd.Series(prem).sort_values()
fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(prem.index, prem.values * 100, color=["#59a14f" if v > 0 else "#e45756" for v in prem.values])
ax.set_xlabel("price difference with vs without (%, same room type and size)"); ax.set_title("Amenity price differences")
rep.fig(fig, "amenity_premium", f"Within the same room type and guest count, the biggest positive gap is {prem.index[-1]} ({prem.iloc[-1] * 100:+.0f}%) and the biggest negative is {prem.index[0]} ({prem.iloc[0] * 100:+.0f}%). These are associations, because pricey homes tend to have more of everything.", SEC["C"])

hc = dev.groupby("host_id").size().sort_values(ascending=False)
cum = hc.cumsum() / hc.sum(); xs = np.arange(1, len(hc) + 1) / len(hc)
fig, ax = plt.subplots(figsize=(6, 4.5)); ax.plot(xs * 100, cum.values * 100, color="#4c78a8"); ax.plot([0, 100], [0, 100], "--", color="#999")
ax.set_xlabel("% of hosts (largest first)"); ax.set_ylabel("% of listings held"); ax.set_title("Host concentration")
top10 = float(cum.iloc[max(int(.1 * len(hc)) - 1, 0)])
rep.fig(fig, "host_concentration", f"The largest 10% of hosts hold {top10:.0%} of dev listings. {(hc >= 5).sum():,} hosts have 5 or more listings and hold {hc[hc >= 5].sum() / hc.sum():.0%} of listings.", SEC["C"])

comm = dev.groupby("neighbourhood_cleansed")["host_commercial"].mean().sort_values()
fig, ax = plt.subplots(figsize=(7, max(4, .22 * len(comm)))); ax.barh(comm.index, comm.values * 100, color="#f58518"); ax.tick_params(axis="y", labelsize=8)
ax.set_xlabel("% of listings run by a host with 5+ listings"); ax.set_title("Commercial hosts by borough")
rep.fig(fig, "commercial_by_borough", f"Commercial-host share by borough: {top_bot(comm * 100, '{:.0f}%')}.", SEC["C"])

# %% [markdown]
# ## D. Occupancy economics (from the calendar)
# **Why:** price alone says nothing about earnings. The calendar tells how many nights are unavailable. That is booked PLUS host-blocked, so I call it a busy proxy, never true occupancy.

# %%
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(dev["availability_365"], bins=73, color="#4c78a8")
ax.set_xlabel("bookable nights in the next 365"); ax.set_ylabel("listings"); ax.set_title("A spike at zero: dormant listings")
rep.fig(fig, "availability_hist", f"{(dev['availability_365'] == 0).mean():.0%} of dev listings have no bookable night at all, and {(dev['availability_365'] >= 360).mean():.0%} are open almost every night. Occupancy has two populations.", SEC["D"])

cm = load_table("calendar_month"); cm = cm[cm["listing_id"].isin(act["id"])].merge(act[["id", "neighbourhood_cleansed"]], left_on="listing_id", right_on="id")
hm = cm.groupby(["neighbourhood_cleansed", "ym"])[["days", "unavail"]].sum(); hm = (hm["unavail"] / hm["days"]).unstack("ym")
hm = hm.loc[hm.notna().sum(axis=1) > 0].sort_values(hm.columns[len(hm.columns) // 2])
fig, ax = plt.subplots(figsize=(9, max(4, .22 * len(hm)) + .6)); im = ax.imshow(hm.values, aspect="auto", cmap="PuBu", vmin=0, vmax=1)
ax.set_yticks(range(len(hm))); ax.set_yticklabels(hm.index, fontsize=7); ax.set_xticks(range(hm.shape[1])); ax.set_xticklabels([str(c) for c in hm.columns], rotation=70, fontsize=7); ax.grid(False)
fig.colorbar(im, ax=ax).set_label("share of nights unavailable"); ax.set_title("Active listings: unavailable share by borough and month")
mon = (cm.groupby("ym")[["days", "unavail"]].sum().pipe(lambda x: x["unavail"] / x["days"]))
rep.fig(fig, "calendar_borough_month", f"Over all active dev listings the unavailable share runs from {mon.min():.0%} ({str(mon.idxmin())[:4]}-{str(mon.idxmin())[4:]}) to {mon.max():.0%} ({str(mon.idxmax())[:4]}-{str(mon.idxmax())[4:]}). Months far ahead fill up less because guests book late.", SEC["D"])

cd = load_table("calendar_dow"); cd = cd[cd["listing_id"].isin(act["id"])]
dw = cd.groupby("dow")[["days", "unavail"]].sum(); dw = dw["unavail"] / dw["days"]; DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: len(dw)], dw.values * 100, color="#4c78a8"); ax.set_ylim(dw.min() * 90, dw.max() * 105)
ax.set_ylabel("% of nights unavailable"); ax.set_title("Unavailable share by weekday (active listings)")
rep.fig(fig, "calendar_weekday", f"The busiest night of the week is {DAYS[int(dw.idxmax())]} at {dw.max():.1%} unavailable and the quietest is {DAYS[int(dw.idxmin())]} at {dw.min():.1%}; the weekday swing is {(dw.max() - dw.min()) * 100:.1f} points.", SEC["D"])

mn = dev["minimum_nights"].clip(upper=100)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); ax[0].hist(mn, bins=np.arange(0, 101, 2), color="#4c78a8"); ax[0].set_xlabel("minimum nights (100 = 100 or more)"); ax[0].set_ylabel("listings"); ax[0].set_yscale("log"); ax[0].set_title("Minimum stay")
ll = dev.groupby(dev["room_type"].astype(str))["long_let"].mean(); ax[1].bar(ll.index, ll.values * 100, color="#f58518"); ax[1].set_ylabel("% needing 28+ nights"); ax[1].tick_params(axis="x", labelsize=7); ax[1].set_title("Long-let share by room type")
rep.fig(fig, "minimum_nights", f"{dev['long_let'].mean():.0%} of dev listings need a stay of 28 nights or more, which is a rental by another name. The share is highest for {ll.idxmax()} ({ll.max():.0%}).", SEC["D"])

blk = act["long_block_share"].dropna()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.hist(blk, bins=40, color="#59a14f"); ax.set_xlabel("share of unavailable nights that sit in runs of 14+ nights"); ax.set_ylabel("active listings"); ax.set_title("Long blocks versus short bookings")
rep.fig(fig, "long_block_share", f"For {(blk > .5).mean():.0%} of active listings more than half of the unavailable nights sit in blocks of 14+ nights, which looks like host blocking or long stays. The unavailable share therefore overstates real bookings.", SEC["D"])

rv = dp.assign(proxy=dp["price"] * (365 - dp["availability_365"])).groupby("neighbourhood_cleansed")["proxy"].median()
cnt = dp.groupby("neighbourhood_cleansed").size(); rv = rv[cnt >= 5].sort_values()
fig, ax = plt.subplots(figsize=(7, max(4, .22 * len(rv)))); ax.barh(rv.index, rv.values, color="#4c78a8"); ax.tick_params(axis="y", labelsize=8)
ax.set_xlabel("pounds a year: price x unavailable nights (an upper bound)"); ax.set_title("Revenue ceiling by borough")
rep.fig(fig, "revenue_ceiling", f"If every unavailable night were a paid booking, the typical listing would earn {rv.median():,.0f} pounds a year; the highest borough is {rv.idxmax()} ({rv.max():,.0f}), the lowest {rv.idxmin()} ({rv.min():,.0f}). Real earnings are lower because blocked nights earn nothing.", SEC["D"])

e_ = dev[dev["estimated_occupancy_l365d"].notna() & dev["number_of_reviews_ltm"].notna()]
fig, ax = plt.subplots(figsize=(6, 4.5)); ax.scatter(e_["number_of_reviews_ltm"].clip(upper=200), e_["estimated_occupancy_l365d"], s=3, alpha=.2, color="#4c78a8")
ax.set_xlabel("reviews in the last 12 months (200 = 200 or more)"); ax.set_ylabel("estimated nights booked (Inside Airbnb)"); ax.set_title("The 'estimated occupancy' follows review counts")
rho_o = stats.spearmanr(e_["number_of_reviews_ltm"], e_["estimated_occupancy_l365d"])[0]
zero_ok = float((e_.loc[e_["number_of_reviews_ltm"] == 0, "estimated_occupancy_l365d"] == 0).mean())
rep.fig(fig, "estimated_occupancy_vs_reviews", f"Estimated nights booked has rank correlation {rho_o:.2f} with last-year review count, and {zero_ok:.0%} of listings with no review in the last year get 0 estimated nights. It is a review-count formula that adds no independent measurement, so it cannot test an occupancy model.", SEC["D"])
rep.result("rank correlation estimated occupancy vs reviews last year", float(rho_o))

# %% [markdown]
# ## E. Review text signals
# **Why:** reviews hold things no column has: noise, stairs, dirt, the host. I count simple word lists over all reviews (done in `get_data.py`), then check the counts against the star ratings.

# %%
rm = load_table("reviews_month"); rm["month"] = pd.to_datetime(rm["ym"].astype(str), format="%Y%m", errors="coerce"); rm = rm.dropna().sort_values("month")
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.plot(rm["month"], rm["n"], color="#4c78a8"); ax.set_ylabel("reviews written"); ax.set_title("Reviews per month, whole city")
def at(y, m):
    s = rm.loc[rm["month"] == pd.Timestamp(y, m, 1), "n"]; return float(s.iloc[0]) if len(s) else np.nan
a19, a20 = at(2019, 7), at(2020, 7)
rep.fig(fig, "reviews_per_month", f"Reviews peak at {int(rm['n'].max()):,} in {rm.loc[rm['n'].idxmax(), 'month']:%b %Y}. July 2020 had {a20:,.0f} against {a19:,.0f} in July 2019 ({a20 / a19:.0%})." if np.isfinite(a19) and np.isfinite(a20) and a19 > 0 else f"Reviews peak at {int(rm['n'].max()):,} in {rm.loc[rm['n'].idxmax(), 'month']:%b %Y}. This run covers {rm['month'].min():%b %Y} to {rm['month'].max():%b %Y}, so the 2020 dip cannot be read here.", SEC["E"])

sc = dev["review_scores_rating"].dropna()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.hist(sc, bins=40, color="#59a14f"); ax.set_xlabel("overall rating (0-5)"); ax.set_ylabel("listings"); ax.set_title("Ratings pile up at the top")
rep.fig(fig, "rating_ceiling", f"{(sc >= 4.8).mean():.0%} of rated listings score 4.8 or more and the median is {sc.median():.2f}. A scale that crowded mostly separates bad listings from the rest.", SEC["E"])

dpb = dp.assign(band=pd.qcut(dp["price"], 4, labels=["cheapest 25%", "25-50%", "50-75%", "priciest 25%"], duplicates="drop"))
fig, ax = plt.subplots(figsize=(7, 4)); gs = [g["review_scores_rating"].dropna() for _, g in dpb.groupby("band", observed=True)]
ax.boxplot(gs, showfliers=False); ax.set_xticks(range(1, len(gs) + 1)); ax.set_xticklabels([str(b) for b in dpb["band"].cat.categories[: len(gs)]]); ax.set_ylabel("overall rating"); ax.set_title("Rating by price quarter")
rep.fig(fig, "rating_by_price", f"Median rating by price quarter: {', '.join(f'{g.median():.2f}' for g in gs)} (cheapest to priciest). The gap from lowest to highest is {max(g.median() for g in gs) - min(g.median() for g in gs):.2f} stars.", SEC["E"])

rl = load_table("reviews_listing"); totals = rl.drop(columns="listing_id").sum()
tp = pd.Series({k: totals[f"t_{k}"] / totals["n_text"] for k in TOPICS if k != "auto_cancel"}).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5)); ax.barh(tp.index, tp.values * 100, color="#4c78a8"); ax.set_xlabel("% of English reviews that mention it"); ax.set_title("What reviews talk about")
rep.fig(fig, "topic_rates", f"The most mentioned topic is '{tp.idxmax()}' ({tp.max():.0%} of English reviews); the least is '{tp.idxmin()}' ({tp.min():.1%}). English reviews are {totals['english'] / totals['n']:.0%} of all review rows in the file.", SEC["E"])

t3 = dev.dropna(subset=["tx_noise", "tx_dirty", "review_scores_rating"])
res = {}
for c in ["tx_noise", "tx_dirty", "tx_stairs", "tx_small"]:
    if len(t3) > 30 and t3[c].nunique() > 3:
        q = pd.qcut(t3[c].rank(method="first"), 3, labels=["low", "mid", "high"]); res[c[3:]] = t3.groupby(q, observed=True)["review_scores_rating"].mean()
fig, ax = plt.subplots(figsize=(7, 3.8))
if res:
    R = pd.DataFrame(res); R.plot.bar(ax=ax, width=.8); ax.set_ylim(R.min().min() - .1, R.max().max() + .05); ax.set_xlabel("how often the topic is mentioned (terciles)"); ax.set_ylabel("mean rating"); ax.set_title("Rating when a complaint topic is mentioned more")
    drop = (R.loc["low"] - R.loc["high"]).sort_values(ascending=False)
    cap = f"Moving from the least to the most mentioned third, mean rating changes by {-drop.iloc[0]:+.2f} for '{drop.index[0]}' (the largest fall) and by {-drop.iloc[-1]:+.2f} for '{drop.index[-1]}' (the smallest)."
else:
    cap = "Too few listings carry 3+ English reviews in this run to compare topic terciles."
rep.fig(fig, "topic_vs_rating", cap, SEC["E"])

tb = dev.dropna(subset=["rev_net_words", "review_scores_rating"])
fig, ax = plt.subplots(figsize=(6.5, 4.2)); ax.scatter(tb["rev_net_words"], tb["review_scores_rating"], s=4, alpha=.3, color="#59a14f")
ax.set_xlabel("positive minus negative words per review"); ax.set_ylabel("overall rating"); ax.set_title("Word-list sentiment against stars")
rho_s = stats.spearmanr(tb["rev_net_words"], tb["review_scores_rating"])[0] if len(tb) > 5 else np.nan
rep.fig(fig, "sentiment_vs_rating", f"Rank correlation between the word-list score and the star rating is {rho_s:.2f} over {len(tb):,} listings. A weak value means the lists miss most of what drives stars.", SEC["E"])
rep.result("rank correlation word-list sentiment vs rating", float(rho_s))

eb = dev.groupby("neighbourhood_cleansed")["rev_english_share"].mean().dropna().sort_values()
fig, ax = plt.subplots(figsize=(7, max(3.5, .22 * len(eb)))); ax.barh(eb.index, eb.values * 100, color="#b07aa1"); ax.tick_params(axis="y", labelsize=8); ax.set_xlabel("% of reviews that look English")
ax.set_title("Review language by borough")
rep.fig(fig, "english_share", f"English-looking reviews run from {eb.min():.0%} ({eb.idxmin()}) to {eb.max():.0%} ({eb.idxmax()}) by borough, so word-list signals are stronger in some boroughs than others." if len(eb) else "No borough has review text in this run.", SEC["E"])

ry = load_table("reviews_year"); ry = ry.groupby("year")[["n", "n_auto"]].sum(); ry = ry[ry["n"] > 0]
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.plot(ry.index, ry["n_auto"] / ry["n"] * 100, marker="o", color="#e45756"); ax.set_ylabel("% of reviews that are automated cancellation notes"); ax.set_title("Automated notes among reviews")
rep.fig(fig, "auto_cancel_by_year", f"Automated host-cancelled notes are {ry['n_auto'].sum() / ry['n'].sum():.1%} of all review rows (peak {(ry['n_auto'] / ry['n']).max():.1%} in {int((ry['n_auto'] / ry['n']).idxmax())}). They are left out of the word counts.", SEC["E"])

# %% [markdown]
# ## F. Hypotheses, written before the tests
# I wrote these guesses with the direction I expect. Each verdict below is computed, then the next notebook uses what held.
#
# * **H1** Price falls with distance to the centre (rank correlation below -0.3, entire homes).
# * **H2** An entire home costs at least 1.5 times a private room (median ratio).
# * **H3** Price per guest is lower for big entire homes (6+ guests) than small ones (1-2 guests).
# * **H4** Commercial hosts (5+ listings) charge more than single-listing hosts in the same room type and size (average gap above +5%).
# * **H5** Superhosts have higher ratings than other hosts (gap above 0.05 stars).
# * **H6** Listings with no review in the last year are mostly dormant (above 70% dormant).
# * **H7** More nights are unavailable in June to August than in January to February.
# * **H8** Ratings are crowded at the top (at least half of rated listings at 4.8 or more).
# * **H9** Listings whose reviews mention noise more often have lower ratings (rank correlation below -0.05).
# * **H10** Borough explains more of the price differences than room type does.
# * **H11** Long lets (28+ nights minimum) cost less per night than short lets in the same room type and size.
# * **H12** Estimated occupancy is a function of review counts (rank correlation above 0.9).

# %%
H = []
def verdict(h, claim, value, ok, detail):
    H.append({"h": h, "claim": claim, "value": float(value) if pd.notna(value) else np.nan, "supported": bool(ok) if pd.notna(value) else None, "detail": detail})
    print(f"{h}: {'SUPPORTED' if ok else 'REJECTED'} - {detail}")

def cell_gap(frame, flag):
    """Average log-price gap flag=1 versus flag=0 inside same room type x guests cells (weighted by the smaller side)."""
    c = frame["room_type"].astype(str) + "|" + frame["accommodates"].clip(upper=8).astype(str)
    g = pd.DataFrame({"c": c, "f": flag.to_numpy(), "y": frame["log_price"].to_numpy()}).groupby(["c", "f"])["y"].agg(["mean", "size"]).unstack("f")
    if g.shape[1] < 4: return np.nan
    ok = g[("size", 0)].ge(10) & g[("size", 1)].ge(10)
    return float(np.average(g.loc[ok, ("mean", 1)] - g.loc[ok, ("mean", 0)], weights=np.minimum(g.loc[ok, ("size", 0)], g.loc[ok, ("size", 1)]))) if ok.any() else np.nan

en = dp[dp["room_type"].astype(str) == "Entire home/apt"]
v = stats.spearmanr(en["dist_centre_km"], en["price"])[0]; verdict("H1", "price falls with distance", v, v < -.3, f"rank correlation {v:.2f} over {len(en):,} entire homes")
v = ratio; verdict("H2", "entire home >= 1.5x private room", v, v >= 1.5, f"median ratio {v:.2f}")
v = (big / small) if small else np.nan; verdict("H3", "big homes cheaper per guest", v, v < 1, f"per-guest price ratio big/small {v:.2f}")
v = cell_gap(dp, dp["host_commercial"]); verdict("H4", "commercial hosts charge more", np.exp(v) - 1 if pd.notna(v) else v, pd.notna(v) and np.exp(v) - 1 > .05, f"average gap {np.exp(v) - 1:+.1%} in matched cells" if pd.notna(v) else "no matched cells")
s_ = dev.dropna(subset=["review_scores_rating", "host_superhost"]); v = s_.loc[s_["host_superhost"] == 1, "review_scores_rating"].mean() - s_.loc[s_["host_superhost"] == 0, "review_scores_rating"].mean()
verdict("H5", "superhosts rated higher", v, v > .05, f"gap {v:+.2f} stars ({int((s_['host_superhost'] == 1).sum()):,} superhost listings)")
z = dev[dev["number_of_reviews_ltm"] == 0]; v = (z["availability_365"] == 0).mean(); verdict("H6", "no recent reviews means dormant", v, v > .7, f"{v:.0%} of {len(z):,} listings with no review last year are dormant")
mm_ = cm.assign(mo=(cm["ym"] % 100)).groupby("mo")[["days", "unavail"]].sum(); mm_ = mm_["unavail"] / mm_["days"]
summ = mm_[mm_.index.isin([6, 7, 8])].mean() if mm_.index.isin([6, 7, 8]).any() else np.nan; wint = mm_[mm_.index.isin([1, 2])].mean() if mm_.index.isin([1, 2]).any() else np.nan
verdict("H7", "summer more unavailable than winter", summ - wint, summ > wint, f"Jun-Aug {summ:.1%} against Jan-Feb {wint:.1%}")
v = (sc >= 4.8).mean(); verdict("H8", "ratings crowded at the top", v, v >= .5, f"{v:.0%} of rated listings at 4.8 or more")
n_ = dev.dropna(subset=["tx_noise", "review_scores_rating"]); v = stats.spearmanr(n_["tx_noise"], n_["review_scores_rating"])[0] if len(n_) > 20 else np.nan
verdict("H9", "noise mentions lower ratings", v, v < -.05, f"rank correlation {v:.2f} over {len(n_):,} listings")
def eta2(col, y=dp["log_price"]):
    g = dp.groupby(col, observed=True)["log_price"]; return float(((g.mean() - y.mean()) ** 2 * g.size()).sum() / ((y - y.mean()) ** 2).sum())
E2 = {"borough": eta2("neighbourhood_cleansed"), "room type": eta2("room_type"), "property type": eta2("property_type"), "guests (1-8+)": eta2(dp["accommodates"].clip(upper=8)), "bedrooms (0-5+)": eta2(dp["bedrooms"].clip(0, 5).fillna(-1))}
verdict("H10", "borough explains more than room type", E2["borough"] - E2["room type"], E2["borough"] > E2["room type"], f"share of price variation: borough {E2['borough']:.0%}, room type {E2['room type']:.0%}")
v = cell_gap(dp, dp["long_let"]); verdict("H11", "long lets cheaper per night", np.exp(v) - 1 if pd.notna(v) else v, pd.notna(v) and v < 0, f"average gap {np.exp(v) - 1:+.1%} in matched cells" if pd.notna(v) else "no matched cells (too few long lets with a price)")
verdict("H12", "estimated occupancy follows reviews", rho_o, rho_o > .9, f"rank correlation {rho_o:.2f}")
Hdf = pd.DataFrame(H); Hdf[["h", "claim", "detail"]].assign(verdict=Hdf["supported"].map({True: "supported", False: "rejected", None: "no data"}))
rep.result("hypotheses supported", f"{int(Hdf['supported'].fillna(False).sum())} of {len(Hdf)}")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.2)); e = pd.Series(E2).sort_values()
ax.barh(e.index, e.values * 100, color="#4c78a8"); ax.set_xlabel("% of log-price variation explained by the grouping alone"); ax.set_title("How much each grouping explains on its own")
rep.fig(fig, "eta_squared", f"On its own, {e.index[-1]} explains {e.iloc[-1]:.0%} of price variation and {e.index[0]} explains {e.iloc[0]:.0%}. H10 is {'supported' if E2['borough'] > E2['room type'] else 'rejected'} (borough {E2['borough']:.0%} against room type {E2['room type']:.0%}).", SEC["F"])

num = ["log_price", "dist_centre_km", "accommodates", "bedrooms", "bathrooms_n", "n_amenities", "minimum_nights", "number_of_reviews", "review_scores_rating", "review_scores_location", "review_scores_value", "host_n_listings", "availability_365", "n_in_cell", "description_len", "host_years"]
C = dp[num].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.5, 7)); im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=75, fontsize=7); ax.set_yticks(range(len(num))); ax.set_yticklabels(num, fontsize=7); fig.colorbar(im, ax=ax, shrink=.7)
ax.set_title("Rank correlations (priced dev listings)")
ct = C["log_price"].drop("log_price").abs().sort_values(ascending=False)
rep.fig(fig, "correlation_heatmap", f"Strongest rank links with log price: {ct.index[0]} ({C.loc['log_price', ct.index[0]]:+.2f}), {ct.index[1]} ({C.loc['log_price', ct.index[1]]:+.2f}) and {ct.index[2]} ({C.loc['log_price', ct.index[2]]:+.2f}). Bedrooms, guests and bathrooms move together, so they share the same information.", SEC["F"])

from sklearn.feature_selection import mutual_info_regression
fs = [c for c in num if c != "log_price"]; sm = dp.sample(min(len(dp), 6000), random_state=42)
mi = pd.Series(mutual_info_regression(sm[fs].fillna(sm[fs].median()), sm["log_price"], random_state=42), index=fs).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.8)); ax.barh(mi.index, mi.values, color="#59a14f"); ax.set_xlabel("mutual information with log price"); ax.set_title("Which columns carry information about price (any shape)")
rep.fig(fig, "mutual_information", f"Mutual information picks {mi.index[-1]} first ({mi.iloc[-1]:.2f}), then {mi.index[-2]} ({mi.iloc[-2]:.2f}). It sees non-straight links that rank correlation can miss; {mi.index[0]} carries the least ({mi.iloc[0]:.2f}).", SEC["F"])

fig, ax = plt.subplots(figsize=(8, 4.5)); Hp = Hdf.dropna(subset=["supported"])
ax.barh(Hp["h"][::-1], [1 if s else 0.35 for s in Hp["supported"]][::-1], color=["#59a14f" if s else "#e45756" for s in Hp["supported"]][::-1])
for i, (h, d_) in enumerate(zip(Hp["h"][::-1], Hp["detail"][::-1])): ax.text(.02, i, d_[:80], va="center", fontsize=7, color="white" if True else "k")
ax.set_xticks([]); ax.set_title("Hypothesis verdicts (green = supported, red = rejected)")
rep.fig(fig, "hypothesis_verdicts", f"{int(Hp['supported'].sum())} of {len(Hp)} hypotheses with data were supported. Rejected: {', '.join(Hp.loc[~Hp['supported'].astype(bool), 'h']) or 'none'}.", SEC["F"])
Hdf.to_csv((rep.dir / "hypotheses.csv"), index=False)
print("figures so far:", rep.count())
