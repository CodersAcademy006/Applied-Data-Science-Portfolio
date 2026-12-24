# %% [markdown]
# # Inside Airbnb London, part 0: what is actually in these files?
#
# **The question.** London has tens of thousands of short-let listings. What decides the nightly price, how busy are the homes, and is a price model fair to every part of the city? This study asks that with price and occupancy economics, maps, and the words guests write in reviews.
#
# **The data.** Three public files from insideairbnb.com for one scrape of London (url date in `meta.json`): `listings` (one row per home), `calendar` (one row per home per night for the next year, only "available or not"), `reviews` (one row per guest review, with text). Licence CC BY 4.0, credit Inside Airbnb.
#
# **Why start by reading rows.** Charts and models hide odd rows. Reading real rows first means every cleaning rule later has a reason I can point to. Findings are written as **Note** lines.
#
# **Words used here**
# * **Listing**: one home or room on the site.
# * **Borough**: one of London's 33 local authority areas (the `neighbourhood_cleansed` column).
# * **Available / unavailable night**: the calendar only says whether a night can be booked. Unavailable means booked by a guest OR blocked by the host. The file cannot tell the two apart.
#
# **Run size.** The full files are about 420 MB compressed. `get_data.py` streams them into small tables so the notebooks stay light.

# %%
import sys, pathlib, warnings, os
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import SMOKE, DATA, load_table, load_geo, load_meta, type_listings, audit, borough_polygons
from geo import outline
pd.set_option("display.width", 170, "display.max_columns", 40, "display.max_colwidth", 40)
rep = Report("/tmp/airbnb_smoke" if SMOKE else PROJ)
print("smoke sample" if SMOKE else "full data", "| folder", DATA)
meta = load_meta(); print(meta)
raw = load_table("listings")
print(raw.shape)
raw.head(6).T.head(34)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows tell me what one row means and whether anything is already strange.

# %%
raw.dtypes.value_counts()

# %%
raw.sample(8, random_state=1)[["id", "neighbourhood_cleansed", "room_type", "property_type", "accommodates", "bedrooms", "bathrooms_text", "price", "availability_365", "number_of_reviews", "review_scores_rating", "estimated_occupancy_l365d", "estimated_revenue_l365d"]]

# %% [markdown]
# **Note 1.** One row is one listing. `price` is a text like `$267.50`, so it needs parsing. `bathrooms_text` is text too (`1 shared bath`). Amenities are a JSON-looking list in one text cell.
#
# **Note 2.** Two columns look like measurements but are model outputs added by Inside Airbnb: `estimated_occupancy_l365d` and `estimated_revenue_l365d`. I check below how they are made, because a feature built from the answer would make a price model look perfect.

# %% [markdown]
# ## 2. Which columns are empty?
# **Why:** an empty column cannot be used, and a half-empty one can hide a selection effect (the rows that have a value may be a special group).

# %%
miss = raw.isna().mean().sort_values(ascending=False)
full_empty = list(miss[miss == 1].index)
fig, ax = plt.subplots(figsize=(9, 8))
top = miss.head(30)[::-1]
ax.barh(top.index, top.values * 100, color=["#d62728" if v == 1 else "#4c78a8" for v in top.values])
ax.set_xlabel("% of listings with an empty cell"); ax.set_title("The 30 emptiest columns (red = 100% empty)")
price_empty = raw["price"].isna().mean()
rep.fig(fig, "empty_by_column", f"{len(full_empty)} of {raw.shape[1]} columns are completely empty in this scrape ({', '.join(full_empty[:5])}{', ...' if len(full_empty) > 5 else ''}). The key column price is empty for {price_empty:.0%} of listings.", "00 What we have")

# %% [markdown]
# **Note 3.** Columns that other Inside Airbnb scrapes had (host response rate, host since, licence, instant bookable) are empty here, so they cannot be used. Calendar prices are also absent: the calendar only says available or not.

# %% [markdown]
# ## 3. Why is price empty so often?
# **Why:** two thirds of the target missing is not random noise. I check whether it lines up with the number of bookable nights in the next 365 days (`availability_365`).

# %%
t = type_listings(raw)
band = pd.cut(t["availability_365"], [-1, 0, 30, 90, 200, 365], labels=["0", "1-30", "31-90", "91-200", "201-365"])
g = t.groupby(band, observed=True)["price"].agg(share_empty=lambda s: s.isna().mean(), n="size")
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(g.index.astype(str), g["share_empty"] * 100, color="#4c78a8")
for i, (s, n) in enumerate(zip(g["share_empty"], g["n"])):
    ax.text(i, s * 100 + 1, f"n={n:,}", ha="center", fontsize=8)
ax.set_xlabel("bookable nights in the next 365 days"); ax.set_ylabel("% of listings with no price"); ax.set_title("No price shown: it tracks having zero bookable nights")
zero = g.iloc[0]["share_empty"]; rest = t.loc[t["availability_365"] > 0, "price"].isna().mean()
rep.fig(fig, "price_empty_by_availability", f"Among listings with no bookable night ahead, {zero:.0%} have no price; among the rest only {rest:.0%} do. Price is only observed for listings that can be booked, so a price model describes bookable homes only.", "00 What we have")
rep.result("share of listings with empty price", float(t["price"].isna().mean()))
rep.result("share with no price, among listings with zero bookable nights", float(zero))
rep.result("share with no price, among listings with some bookable night", float(rest))

# %% [markdown]
# **Note 4.** Price exists only when a guest could book the home. Listings with zero bookable nights ("dormant" listings) have no price, so every price result in this study speaks about bookable homes. Dormant homes are studied on their own in the occupancy part.

# %% [markdown]
# ## 4. The leak I want to see with my own eyes
# `estimated_revenue_l365d` should equal price times `estimated_occupancy_l365d` (nights). If it does, dividing one by the other gives the price back, and using either column as a model input would leak the answer.

# %%
x = t[t["price"].notna() & (t["estimated_occupancy_l365d"] > 0) & t["estimated_revenue_l365d"].notna()]
ratio = x["estimated_revenue_l365d"] / (x["price"] * x["estimated_occupancy_l365d"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(ratio.clip(.9, 1.1), bins=60, color="#4c78a8"); ax.set_xlabel("estimated revenue / (price x estimated nights booked)"); ax.set_ylabel("listings")
ax.set_title("Revenue is price times nights, to the penny")
within = float(((ratio - 1).abs() < 0.001).mean()) if len(ratio) else float("nan")
rep.fig(fig, "revenue_equals_price_times_nights", f"For {within:.1%} of the {len(x):,} listings checked, estimated revenue equals price times estimated nights within 0.1%. Revenue is therefore the price in disguise and is kept out of every price model.", "00 What we have")
rep.result("share where revenue = price x nights (within 0.1%)", within)

# %% [markdown]
# ## 5. Junk codes and odd values
# **Why:** impossible or placeholder values (a price of 0, a score of 0 on a 0-5 scale) would pull every average.

# %%
print(audit(t))
pd.DataFrame({"bathrooms_text": raw["bathrooms_text"].value_counts().head(8).index, "count": raw["bathrooms_text"].value_counts().head(8).values})

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
p = t["price"].dropna()
ax[0].hist(np.log10(p[p > 0]), bins=70, color="#4c78a8"); ax[0].set_xlabel("log10(price per night)"); ax[0].set_ylabel("listings"); ax[0].set_title("Price as shown (raw, before cleaning)")
q = p.quantile([.01, .5, .99])
for v in q: ax[0].axvline(np.log10(v), color="#d62728", lw=.8)
ax[1].hist(t["review_scores_rating"].dropna(), bins=50, color="#59a14f"); ax[1].set_xlabel("overall rating (0-5)"); ax[1].set_title("Overall rating as shown")
n0 = int((t["review_scores_rating"] == 0).sum())
rep.fig(fig, "raw_price_and_rating", f"Raw prices run from {p.min():,.0f} to {p.max():,.0f} a night, with 1% below {q.iloc[0]:,.0f} and 1% above {q.iloc[2]:,.0f} (median {q.iloc[1]:,.0f}). Ratings pile up near 5; {n0} listings show a rating of exactly 0, which on a 0-5 scale means 'no score' rather than a real zero.", "00 What we have")

# %% [markdown]
# **Note 5.** Prices have a long right tail (a few thousand pounds a night) and a few typing-slip values. The cleaning notebook sets the limits with a count for each rule. A rating of 0 is a placeholder.

# %% [markdown]
# ## 6. Where are the listings?
# **Why:** location will be the strongest driver of price, and the geo validation needs sensible borough groups. I draw the raw points over the borough outlines to check the coordinates fit London.

# %%
poly = borough_polygons(load_geo())
fig, ax = plt.subplots(figsize=(8, 6.5))
outline(ax, poly)
cols = {"Entire home/apt": "#4c78a8", "Private room": "#f58518", "Hotel room": "#e45756", "Shared room": "#72b7b2"}
for rt, c in cols.items():
    s = t[t["room_type"] == rt]
    ax.scatter(s["longitude"], s["latitude"], s=1.5, c=c, alpha=.35, label=f"{rt} ({len(s):,})")
ax.legend(markerscale=6, loc="lower left", fontsize=8); ax.set_title("Every listing, by room type")
inside = float(t["latitude"].between(51.28, 51.70).mean())
rep.fig(fig, "raw_points_map", f"{len(t):,} listings drawn on the {len(poly)} borough outlines. {inside:.1%} fall inside the Greater London box; entire homes make up {(t['room_type'] == 'Entire home/apt').mean():.0%} of listings.", "00 What we have")

# %% [markdown]
# ## 7. The calendar and the reviews
# **Why:** the calendar gives the occupancy side, the reviews give the text side. I check their shape and how much of each file I can join to listings.

# %%
cl = load_table("calendar_listing"); cm = load_table("calendar_month"); rl = load_table("reviews_listing"); rs = load_table("reviews_sample")
print("calendar listings:", len(cl), "| with a listing row:", int(cl["listing_id"].isin(t["id"]).sum()), "| window", meta.get("calendar_start"))
print("review listings:", len(rl), "| reviews counted:", int(rl["n"].sum()))
cm["month"] = pd.to_datetime(cm["ym"].astype(str), format="%Y%m")
mm = cm.groupby("month")[["days", "unavail"]].sum(); mm["share"] = mm["unavail"] / mm["days"]
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(mm.index.strftime("%Y-%m"), mm["share"] * 100, color="#4c78a8"); ax.tick_params(axis="x", rotation=60)
ax.set_ylabel("% of listing-nights unavailable"); ax.set_title("Unavailable nights by calendar month (all listings in the file)")
hi = mm["share"].idxmax(); lo = mm["share"].idxmin()
rep.fig(fig, "calendar_unavailable_by_month", f"Across all listing-nights, {mm['unavail'].sum() / mm['days'].sum():.0%} are unavailable. The month with the highest unavailable share is {hi:%b %Y} ({mm['share'].max():.0%}) and the lowest is {lo:%b %Y} ({mm['share'].min():.0%}). Booked and blocked nights cannot be told apart.", "00 What we have")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(np.log10(rs["text"].str.len().clip(lower=1)), bins=40, color="#59a14f"); ax[0].set_xlabel("log10(characters in review, cut at 300 by me)"); ax[0].set_ylabel("sampled reviews"); ax[0].set_title("Review text length")
hs = t["calculated_host_listings_count"].clip(upper=30)
ax[1].hist(hs, bins=30, color="#f58518"); ax[1].set_xlabel("listings held by the same host (30 = 30 or more)"); ax[1].set_title("How many homes one host runs")
multi = float((t["calculated_host_listings_count"] > 1).mean())
eng = float(rs["english"].mean()) if len(rs) else float("nan")
rep.fig(fig, "review_length_and_host_size", f"{multi:.0%} of listings belong to a host with more than one listing. In the text sample, {eng:.0%} of reviews look English by a simple common-word test, so the word lists in this study describe English reviews only.", "00 What we have")

# %% [markdown]
# **Note 6.** The calendar joins to listings by id and covers about a year ahead. Review rows are far more numerous than listings; `get_data.py` already turned them into per-listing counts and a 1-in-25 text sample so the notebooks stay fast. Review words are matched in English only.
#
# **Note 7.** Listing ids are the join key everywhere; I keep a count of unmatched ids in the next notebook.

# %%
rep.result("listings in file", int(len(t)))
rep.result("columns that are 100% empty", len(full_empty))
rep.result("figures so far", rep.count())
print("figures so far:", rep.count())
