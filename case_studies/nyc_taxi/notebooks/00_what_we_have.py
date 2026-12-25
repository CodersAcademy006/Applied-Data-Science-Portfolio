# %% [markdown]
# # NYC yellow taxis, part 0: what is actually in the file?
#
# New York's Taxi and Limousine Commission (TLC) publishes one file of yellow-cab trips per month. Each row is one paid ride: when it started and ended, which of 263 city zones it started and ended in, how far the meter says it went, and the money (fare, extras, tip, tolls).
#
# **Why this notebook exists.** Before any cleaning or modelling I look at raw rows and write down what looks odd. The next notebook turns each oddity into a counted rule.
#
# **Words I use**
# * **Zone (LocationID)**: the TLC cut the city into 263 areas. A trip knows its pickup zone and its dropoff zone. The file has no street coordinates, only these zone numbers.
# * **Fare amount**: the metered part of the price. Extras, tolls and the tip are separate columns.
# * **Row group**: a parquet file is stored in big blocks; I can read a few blocks without the rest.
# * **Log scale**: each tick on the axis multiplies the value, used when a few huge values would squash the rest.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/nyc_smoke" if D.SMOKE else PROJ); SEC = "0. What we have"
with stage("load", 600): raw = D.load_raw()
lo, hi = D.study_window()
print("mode:", "SMOKE sample" if D.SMOKE else "full run", "| rows:", f"{len(raw):,}", "| study window:", lo.date(), "to", (hi - pd.Timedelta(days=1)).date())
meta = PROJ / "data" / "meta.json"
if meta.exists() and not D.SMOKE:
    import json; m = json.loads(meta.read_text()); print("full files hold", f"{m['rows_in_files']:,}", "rows; this study works on a random", f"{m['frac']:.0%}", "of them:", f"{m['rows_kept']:,}")
    rep.result("rows in the monthly files", m["rows_in_files"]); rep.result("rows in the working sample", m["rows_kept"])
assert len(raw) > 5000, "file looks too small"

# %% [markdown]
# ## 1. The first rows, the types, the units
# **Why:** a column called `fare_amount` could be dollars or cents, a date could be text. I check before trusting anything.

# %%
display(raw.drop(columns=["dur_min", "speed_mph", "parts_sum"]).head(8))
dtypes = raw.dtypes.astype(str).to_frame("type"); dtypes["missing"] = raw.isna().sum(); dtypes["example"] = raw.iloc[0].astype(str)
display(dtypes)

# %%
dictionary = pd.DataFrame([
    ("vendorid", "which meter company filed the record (1, 2, 6, 7)", "code"),
    ("tpep_pickup_datetime / tpep_dropoff_datetime", "meter start and stop time, New York local time", "timestamp"),
    ("passenger_count", "riders, typed in by the driver", "people"),
    ("trip_distance", "distance the meter measured", "miles"),
    ("ratecodeid", "1 standard, 2 JFK flat fare, 3 Newark, 4 Nassau or Westchester, 5 negotiated, 6 group ride, 99 unknown", "code"),
    ("pulocationid / dolocationid", "pickup and dropoff zone, 1 to 263 (264 and 265 mean unknown)", "zone id"),
    ("payment_type", "0 flex fare, 1 card, 2 cash, 3 no charge, 4 dispute, 5 unknown, 6 voided", "code"),
    ("fare_amount", "metered price before extras, tolls and tip", "dollars"),
    ("extra", "rush-hour and overnight surcharge", "dollars"),
    ("mta_tax, improvement_surcharge, congestion_surcharge, airport_fee", "flat surcharges added by rule", "dollars"),
    ("tip_amount", "tip typed or tapped on the card machine; cash tips are NOT recorded", "dollars"),
    ("tolls_amount", "tolls paid on the trip", "dollars"),
    ("total_amount", "everything charged to the passenger", "dollars"),
], columns=["column", "meaning (from the TLC data dictionary)", "unit"])
display(dictionary)

# %% [markdown]
# ## 2. Twelve random rows and the five strangest
# I read raw rows by eye because a row that looks wrong to a person is the quickest way to find a rule.

# %%
cols = ["tpep_pickup_datetime", "dur_min", "trip_distance", "pulocationid", "dolocationid", "passenger_count", "payment_type", "fare_amount", "tip_amount", "total_amount"]
display(raw.sample(12, random_state=1)[cols].round(2))
strange = pd.concat([raw.nsmallest(1, "tpep_pickup_datetime"), raw.nlargest(1, "dur_min"), raw.nsmallest(1, "fare_amount"), raw.nlargest(1, "trip_distance"), raw.nlargest(1, "fare_amount")])
display(strange[cols].round(2))

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
miss = (raw[D.MONEY + ["passenger_count", "ratecodeid", "store_and_fwd_flag"]].isna().mean() * 100).sort_values()
miss = miss[miss > 0]
if len(miss):
    ax.barh(miss.index, miss.values, color="#c0504d")
    for i, v in enumerate(miss.values): ax.text(v, i, f" {v:.1f}%", va="center")
else: ax.text(.5, .5, "no missing values", ha="center")
ax.set_xlabel("share of rows empty (%)"); ax.set_title("Which columns have holes?")
group = raw.passenger_count.isna() & raw.ratecodeid.isna() & raw.congestion_surcharge.isna()
pay0 = raw.loc[group, "payment_type"].value_counts(normalize=True)
rep.result("rows with passenger, rate code and congestion surcharge all empty %", round(100 * group.mean(), 2))
rep.fig(fig, "missing_columns", f"{100*group.mean():.1f}% of rows leave passenger count, rate code and congestion surcharge empty together, and {100*pay0.get(0, 0):.0f}% of those rows have payment type 0 (flex fare). The holes come as one block, so they belong to one kind of record.", SEC)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
day = raw.tpep_pickup_datetime.dt.floor("D").value_counts().sort_index()
inside = (day.index >= lo) & (day.index < hi)
ax.bar(day.index[inside], day.values[inside], color="#4472c4", width=.9, label="inside study months")
ax.bar(day.index[~inside], day.values[~inside], color="#c0504d", width=.9, label="outside (junk dates)")
ax.set_yscale("log"); ax.set_ylabel("trips per day (log scale)"); ax.set_title("Trips per pickup date, every date in the file"); ax.legend()
out_n = int((~inside).sum() and day.values[~inside].sum())
yrs = [int(y) for y in sorted(raw.tpep_pickup_datetime.dt.year.unique())]
stray = f"The file is mostly clean at the month level but {out_n} rows are strays." if out_n else "In this sample every pickup lies inside the study months."
rep.result("rows dated outside the study months", out_n)
rep.fig(fig, "pickup_dates", f"{out_n} rows carry a pickup date outside the study months ({lo:%b %Y} to {(hi - pd.Timedelta(days=1)):%b %Y}); the years in the file are {yrs}. {stray}", SEC)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
d = raw.dur_min
axs[0].hist(d.clip(-10, 90), bins=100, color="#4472c4"); axs[0].set_yscale("log")
axs[0].set_xlabel("trip minutes (clipped to -10 and 90)"); axs[0].set_ylabel("trips (log)"); axs[0].set_title("Trip length")
axs[1].hist(raw.trip_distance.clip(0, 30), bins=100, color="#70ad47"); axs[1].set_yscale("log")
axs[1].set_xlabel("meter miles (clipped to 30)"); axs[1].set_title("Trip distance")
neg, over3h, zero_d = int((d <= 0).sum()), int((d > 180).sum()), int((raw.trip_distance <= 0).sum())
rep.fig(fig, "duration_distance_raw", f"{neg} trips end at or before they start, {over3h} last over three hours, and {zero_d} have zero meter distance. A bell-shaped main body (median {d.median():.1f} minutes, {raw.trip_distance.median():.1f} miles) sits next to a long tail of impossible values.", SEC)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].hist(raw.fare_amount.clip(-60, 150), bins=120, color="#ed7d31"); axs[0].set_yscale("log"); axs[0].set_xlabel("fare dollars (clipped to -60 and 150)"); axs[0].set_title("Metered fare")
axs[1].hist(raw.tip_amount.clip(0, 40), bins=120, color="#7030a0"); axs[1].set_yscale("log"); axs[1].set_xlabel("tip dollars (clipped to 40)"); axs[1].set_title("Tip")
nf = int((raw.fare_amount < 0).sum()); zf = int((raw.fare_amount == 0).sum()); zt_ = float((raw.tip_amount == 0).mean())
rep.fig(fig, "fare_tip_raw", f"{nf} fares are negative and {zf} are exactly zero. {100*zt_:.0f}% of all rows show a tip of exactly zero, a huge spike that the cash-payment rows will explain later.", SEC)

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
pc = raw.passenger_count.value_counts(dropna=False).sort_index()
axs[0].bar([str(int(i)) if pd.notna(i) else "empty" for i in pc.index], pc.values, color="#4472c4"); axs[0].set_title("Passengers"); axs[0].set_yscale("log")
rc = raw.ratecodeid.value_counts(dropna=False).sort_index()
axs[1].bar([str(int(i)) if pd.notna(i) else "empty" for i in rc.index], rc.values, color="#70ad47"); axs[1].set_title("Rate code"); axs[1].set_yscale("log")
pt = raw.payment_type.value_counts().sort_index()
axs[2].bar([str(i) for i in pt.index], pt.values, color="#ed7d31"); axs[2].set_title("Payment type"); axs[2].set_yscale("log")
for a in axs: a.set_ylabel("trips (log)")
card, cash = pt.get(1, 0) / len(raw), pt.get(2, 0) / len(raw)
rep.fig(fig, "code_columns", f"Cards pay {100*card:.0f}% of trips and cash {100*cash:.0f}%. Passenger count has {int((raw.passenger_count == 0).sum())} zeros and {int(raw.passenger_count.isna().sum())} empties; rate code has {int((raw.ratecodeid == 99).sum())} rows with the made-up code 99.", SEC)

# %%
fig, ax = plt.subplots(figsize=(11, 3.8))
for col, c, lab in (("pulocationid", "#4472c4", "pickup"), ("dolocationid", "#ed7d31", "dropoff")):
    v = raw[col].value_counts().sort_index(); ax.plot(v.index, v.values, ".-", color=c, ms=3, lw=.6, label=lab)
ax.set_yscale("log"); ax.set_xlabel("zone id"); ax.set_ylabel("trips (log)"); ax.legend(); ax.set_title("Trips per zone id")
unk_p = int(raw.pulocationid.isin([264, 265]).sum()); unk_d = int(raw.dolocationid.isin([264, 265]).sum())
zmax = raw.pulocationid.value_counts().idxmax()
rep.fig(fig, "zone_ids_raw", f"Zone {zmax} is the busiest pickup. Ids 264 and 265 mean 'unknown': {unk_p} trips start there and {unk_d} end there. Many zones are quiet, so a model must handle thin zones.", SEC)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
diff = (raw.total_amount - raw.parts_sum).round(2)
vc = diff.value_counts().head(8)
axs[0].bar([f"{v:+.2f}" for v in vc.index], vc.values, color="#c0504d"); axs[0].set_yscale("log"); axs[0].set_title("total minus sum of its parts"); axs[0].set_xlabel("dollars"); axs[0].set_ylabel("trips (log)")
cs = raw.congestion_surcharge.fillna(-1).round(2).value_counts().sort_index()
axs[1].bar([("empty" if k == -1 else f"{k:.2f}") for k in cs.index], cs.values, color="#7030a0"); axs[1].set_yscale("log"); axs[1].set_title("congestion_surcharge values"); axs[1].set_xlabel("dollars")
bad = float((diff.abs() > .05).mean()); top2 = diff[diff.abs() > .05].round(2).value_counts().head(3)
rep.result("share of rows where total differs from sum of parts %", round(100 * bad, 2))
rep.fig(fig, "total_vs_parts", f"{100*bad:.1f}% of rows have a total that differs from fare plus all extras by more than 5 cents, almost always by an exact amount ({', '.join(f'{k:+.2f}' for k in top2.index)}). The surcharge columns and the total disagree, so I never use total_amount as an input.", SEC)

# %% [markdown]
# ## 3. What I wrote down
# These are the oddities that become named rules in part 1. Each number below is computed, so it stays right when the data changes.

# %%
odd = {
    "pickup date outside the study months": out_n,
    "dropoff at or before pickup": neg,
    "trip longer than three hours": over3h,
    "zero meter distance": zero_d,
    "fare zero or negative": nf + zf,
    "zone 264 or 265 as pickup or dropoff": int((raw.pulocationid.isin([264, 265]) | raw.dolocationid.isin([264, 265])).sum()),
    "rate code 99": int((raw.ratecodeid == 99).sum()),
    "passenger count zero": int((raw.passenger_count == 0).sum()),
    "payment type 0 (flex fare, many empty columns)": int((raw.payment_type == 0).sum()),
    "total differs from sum of parts": int((diff.abs() > .05).sum()),
}
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(list(odd)[::-1], list(odd.values())[::-1], color="#c0504d")
for i, v in enumerate(list(odd.values())[::-1]): ax.text(v, i, f" {v:,}", va="center")
ax.set_xlabel("rows"); ax.set_title("Oddities written down before cleaning (a row can have several)")
big = max(odd, key=odd.get)
rep.fig(fig, "oddities_list", f"The longest bar is '{big}' with {odd[big]:,} rows ({100*odd[big]/len(raw):.1f}% of the sample). Part 1 gives each of these a precise rule and counts the overlap.", SEC)
print("figures so far:", rep.count())
