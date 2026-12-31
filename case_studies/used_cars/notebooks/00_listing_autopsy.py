# %% [markdown]
# # Used cars, part 0: reading the listings like a shopper
#
# **The question.** People post used cars on Craigslist with a price, a year, a mileage and a few free-form fields. Can we predict a fair asking price from the listing, and then spot listings that look cheap or dear for what they are, in each state and region?
#
# **The data.** Craigslist car and truck listings posted in the US (the public file has about 295,000 rows in the copy used here, posted over about five weeks in autumn 2026, see the dates in figure 4; Kaggle dataset `austinreese/craigslist-carstrucks-data`, licence CC0). One row is one listing.
#
# **Why start by reading.** Anybody can type a price into a listing, including `1` or `123456789`. If I read the raw rows first, every rule I write later has a reason I can point to. My findings are written as **Note** lines.
#
# **Words used here**
# * **Asking price**: the number the seller typed. We never see what the car sold for.
# * **Odometer**: miles driven, typed by the seller.
# * **Repost**: the same car listed again, often in several nearby regions, so one car can show up many times.
# * **Heaping**: people round numbers (5,000 for 4,873), so some values pile up.

# %%
import os, sys, pathlib, warnings
if os.environ.get("USEDCARS_SAMPLE") == "1": os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import load_raw, SMOKE, RAW
from nbutil import paths, say, usd
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 40)
_, OUT = paths(HERE); rep = Report(OUT)
print("smoke sample (made-up or small real sample)" if SMOKE else "full data", "| reading", RAW.name)
raw = load_raw(); n = len(raw); print(raw.shape)
raw.head(6)

# %% [markdown]
# ## 1. Ten random rows
# **Why:** a random handful shows what one row means and which columns look odd, before any chart.

# %%
raw.sample(10, random_state=3)[["region", "price", "year", "manufacturer", "model", "condition", "odometer", "title_status", "state", "posting_date"]]

# %% [markdown]
# **Note 0.1.** Every row is one listing. Many fields are empty (a seller can skip them), and the price is whatever the seller typed. I treat the price as a claim that needs checking.
#
# ## 2. What sellers leave blank
# **Why:** the blanks are part of the story. If a field is mostly empty, a model cannot lean on it, and the habit of leaving it empty may itself say something about the listing.

# %%
miss = raw.isna().mean().sort_values() * 100
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(miss.index, miss.values, color=["#c0504d" if v > 50 else "#4c78a8" for v in miss.values]); ax.set_xlabel("% of listings with this field empty")
worst = miss.index[-1]
rep.fig(fig, "empty_fields", f"{(miss > 50).sum()} of {len(miss)} columns are empty in more than half the listings. The emptiest is '{worst}' ({miss.iloc[-1]:.0f}% empty); condition is empty in {miss.get('condition', np.nan):.0f}% and the car type in {miss.get('type', np.nan):.0f}%.", "0. First look at the raw listings")

# %% [markdown]
# **Note 0.2.** A column that is empty in every row (the `county` column) carries nothing and is dropped. Condition, size and drive are skipped by a large share of sellers, so I will keep "was it left blank" as information and leave the blanks unfilled.
#
# ## 3. The asking price, as typed
# **Why:** the price is the thing to predict. I look at it on a log scale (each step right is ten times the price) because car prices range from a few hundred dollars to six figures.

# %%
p = raw.price.dropna()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(np.log10(p + 1), bins=120, color="#4c78a8"); ax[0].set_xlabel(r"log10(price + 1)   (0 = \$0, 3 = \$1,000, 4 = \$10,000, 9 = \$1 billion)"); ax[0].set_xlim(-.5, 10); ax[0].set_ylabel("listings")
ax[1].hist(p[p.between(1, 80000)], bins=160, color="#f58518"); ax[1].set_xlabel(r"price in dollars, \$1 to \$80,000 only"); ax[1].set_ylabel("listings")
rep.fig(fig, "raw_price_hist", f"Real prices form one hump around {usd(p[p.between(1000, 100000)].median())}, but the raw file also has {int((p == 0).sum()):,} listings at $0 and prices as high as {usd(p.max())}. A mean computed on this column would be meaningless (mean {usd(p.mean())}).", "0. First look at the raw listings")

# %%
top = raw.price.value_counts().head(15)
fig, ax = plt.subplots(figsize=(9, 4)); ax.bar([f"{int(i):,}" for i in top.index], top.values, color="#4c78a8"); plt.setp(ax.get_xticklabels(), rotation=45, ha="right"); ax.set_ylabel("listings"); ax.set_xlabel("asking price ($)")
rep.fig(fig, "most_common_prices", f"The most common single price is ${int(top.index[0]):,} ({top.iloc[0]:,} listings, {100*top.iloc[0]/n:.1f}% of all). {int(top.index.isin([0, 1, 123456, 12345678, 1234567890, 111111]).sum())} of the 15 most common prices are placeholders such as $0.", "0. First look at the raw listings")

# %% [markdown]
# **Note 0.3.** Prices of `0`, `1`, `123456789`, `1234567890` are placeholders. Sellers (often dealers) type them to get past the form and put the real price in the text, or ask people to call. These rows would wreck any model trained to match prices, so notebook 01 hunts them with named rules.
#
# ## 4. The other numbers, as typed

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
y = raw.year.dropna(); ax[0].hist(y[y > 1900], bins=60, color="#4c78a8"); ax[0].set_xlabel("model year (after 1900)")
o = raw.odometer.dropna(); ax[1].hist(np.log10(o + 1), bins=100, color="#f58518"); ax[1].set_xlabel("log10(odometer + 1)  (5 = 100,000 mi)")
d = raw.posting_date.dt.floor("D").value_counts().sort_index(); ax[2].bar(d.index, d.values, width=.9, color="#54a24b"); ax[2].set_xlabel("posting day"); ax[2].xaxis.set_major_locator(plt.matplotlib.dates.DayLocator(interval=7)); plt.setp(ax[2].get_xticklabels(), rotation=30, ha="right")
rep.fig(fig, "raw_year_odometer_dates", f"Most cars are from {int(y.quantile(.1))} to {int(y.quantile(.9))} (10th to 90th percentile), but years go back to {int(y.min())} and forward to {int(y.max())}. The odometer tops out at {o.max():,.0f} miles, and all listings fall between {raw.posting_date.min().date()} and {raw.posting_date.max().date()}.", "0. First look at the raw listings")

# %% [markdown]
# **Note 0.4.** All listings were posted in a short window (the right panel), so the file says nothing about price changes over many months. It is a snapshot. Odometer values in the millions are typing junk, and years before about 1990 are mostly collector cars priced by different rules.
#
# ## 5. Where the listings are

# %%
by_state = raw.state.value_counts()
fig, ax = plt.subplots(figsize=(11, 3.8)); ax.bar(by_state.index.astype(str), by_state.values, color="#4c78a8"); ax.set_ylabel("listings"); plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
rep.fig(fig, "listings_by_state", f"'{by_state.index[0]}' has the most listings ({by_state.iloc[0]:,}, {100*by_state.iloc[0]/n:.0f}% of all) and '{by_state.index[-1]}' the fewest ({by_state.iloc[-1]:,}). The top 5 states hold {100*by_state.head(5).sum()/n:.0f}% of listings, so small states will give noisy error estimates later.", "0. First look at the raw listings")
geo = raw.dropna(subset=["lat", "long"]); geo = geo.sample(min(40000, len(geo)), random_state=0)
fig, ax = plt.subplots(figsize=(9, 5)); ax.scatter(geo.long, geo.lat, s=2, alpha=.25, color="#4c78a8"); ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.grid(False)
off = ~(geo.lat.between(24, 50) & geo.long.between(-125, -66))
rep.fig(fig, "listing_map", f"{int(off.sum())} of {len(geo):,} plotted listings ({100*off.mean():.2f}%) have coordinates outside the lower 48 states. {int((off & geo.state.isin(['ak', 'hi'])).sum())} of them are listed in Alaska or Hawaii, where that is expected; the other {int((off & ~geo.state.isin(['ak', 'hi'])).sum())} are wrong pins or typos.", "0. First look at the raw listings")

# %% [markdown]
# **Note 0.5.** Listings follow where people live. Coordinates outside the US box are wrong, so they are set to empty in the cleaning step and the rest of the row is kept.
#
# ## 6. Same car, many posts
# **Why this matters most for honest testing:** if a car is posted in five regions and I put two of the posts in training and three in the test set, the model has already seen the car. Scores will look great and mean nothing.

# %%
key = ["price", "year", "manufacturer", "model", "odometer", "state", "paint_color", "transmission", "fuel"]
ex = raw.dropna(subset=["manufacturer", "model", "year", "odometer"])
cnt = ex.groupby(key, dropna=False).size()
vcount = raw.VIN.dropna().value_counts()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
c1 = cnt.clip(upper=10).value_counts().sort_index(); ax[0].bar(c1.index.astype(str), c1.values, color="#4c78a8"); ax[0].set_xlabel("times the same price/year/make/model/miles/state combination appears (10 = 10 or more)"); ax[0].set_ylabel("distinct cars")
c2 = vcount.clip(upper=10).value_counts().sort_index(); ax[1].bar(c2.index.astype(str), c2.values, color="#f58518"); ax[1].set_xlabel("times the same VIN appears"); ax[1].set_ylabel("distinct VINs")
dup_rows = int(raw.duplicated(key).sum())
rep.fig(fig, "reposts", f"{dup_rows:,} rows ({100*dup_rows/n:.1f}%) repeat another row on price, year, make, model, miles, state, colour, gearbox and fuel. {int((vcount > 1).sum()):,} VINs appear more than once, the most often {int(vcount.max()) if len(vcount) else 0} times.", "0. First look at the raw listings")

# %% [markdown]
# **Note 0.6.** Reposts are common. I will (1) drop exact repeats, and (2) keep every car (VIN, or make+model+year+mileage when there is no VIN) on one side of every train/test split. Notebook 02 measures how much a careless split would have flattered the model.
#
# ## 7. Messy text: the model name
# **Why:** `model` is typed by hand. "F-150", "f150", "F150 XLT 4x4" are one truck written three ways. If I treat each spelling as a different car, the model sees many thin groups where one solid group exists.

# %%
m = raw.dropna(subset=["manufacturer", "model"]).copy()
m["norm"] = m.model.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
m["first"] = m.model.str.lower().str.split().str[0].str.replace(r"[^a-z0-9]", "", regex=True)
big = m.manufacturer.value_counts().head(12).index
t = pd.DataFrame({"typed spellings": m[m.manufacturer.isin(big)].groupby("manufacturer").model.nunique(),
                  "after dropping punctuation and case": m[m.manufacturer.isin(big)].groupby("manufacturer").norm.nunique(),
                  "first word only": m[m.manufacturer.isin(big)].groupby("manufacturer")["first"].nunique()}).loc[big]
fig, ax = plt.subplots(figsize=(11, 4)); t.plot.bar(ax=ax, width=.85); ax.set_ylabel("distinct model names"); ax.set_xlabel("")
rep.fig(fig, "model_name_mess", f"For '{big[0]}', {t.iloc[0, 0]:,} typed model spellings shrink to {t.iloc[0, 1]:,} after removing case and punctuation and to {t.iloc[0, 2]:,} by keeping only the first word. Across the 12 biggest brands the typed names are {t.iloc[:, 0].sum() / t.iloc[:, 2].sum():.1f} times as many as first words.", "0. First look at the raw listings")
top_models = m.model.value_counts().head(8).to_frame("listings"); top_models

# %% [markdown]
# **Note 0.7.** Model names are long-tailed: a few hundred names cover most listings and thousands appear once or twice. The model will use the 200 most common names and put the rest in "other". I will not try to clean free text beyond that, because a typo-fixing rule I cannot test would add risk without a known gain.
#
# ## 8. How long the seller's text is
# **Why:** a careful seller writes more. If description length tells us about price, it is a free feature. I keep only the length and drop the text itself.

# %%
dl = raw[["desc_len", "price"]].dropna(); dl = dl[dl.price.between(500, 150000)]
dl["bucket"] = pd.qcut(dl.desc_len, 8, duplicates="drop")
g = dl.groupby("bucket", observed=True).price.median()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); ax[0].hist(np.log10(raw.desc_len + 1), bins=60, color="#4c78a8"); ax[0].set_xlabel("log10(description length in characters + 1)")
ax[1].bar(range(len(g)), g.values, color="#f58518"); ax[1].set_xlabel("description length, 8 equal groups (short to long)"); ax[1].set_ylabel("median price of listings with a real price ($)")
rep.fig(fig, "description_length", f"Median price moves from {usd(g.iloc[0])} for the shortest descriptions to {usd(g.iloc[-1])} for the longest, and the median length is {raw.desc_len.median():,.0f} characters. " + ("Length moves price, but it may only stand for 'a more careful seller'." if g.iloc[-1] / g.iloc[0] > 1.1 or g.iloc[-1] / g.iloc[0] < .9 else "Price barely moves with length."), "0. First look at the raw listings")

# %% [markdown]
# **Note 0.8.** Description length is kept as a feature. It is cheap and the data shows it moves with price, but I do not read it as a cause.
#
# ## What I take into notebook 01
# 1. Placeholder prices ($0, $1, 123456789) and impossible odometers and years must be found with named rules and counted.
# 2. Reposts must be dropped, and cars must be kept together in every split.
# 3. Empty fields stay as information. Coordinates outside the US are set to empty.
# 4. I write my guesses about listing behaviour down **before** testing them.

# %%
rep.result("raw listings", n)
rep.result("raw: share of rows repeating another row (%)", round(100 * dup_rows / n, 2))
print("figures so far:", rep.count())
