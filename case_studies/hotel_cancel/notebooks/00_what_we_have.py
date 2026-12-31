# %% [markdown]
# # Hotel cancellations, part 0: what do we have?
#
# The question: **which bookings get cancelled, what drives it, and what should a hotel do about overbooking and deposits?**
# The data: 119,390 real bookings from two Portuguese hotels (a city hotel and a resort), guests arriving between July 2015 and August 2017. Each row is one booking and `is_canceled` says whether it was cancelled (1) or the guest came (0).
#
# **Why start by reading rows:** charts summarise, and summaries hide odd rows. Reading raw rows first is how I notice things like a price of 5,400 per night or a column that gives away the answer. Every later choice then has a reason I can point to.
#
# I keep notes as I go (the cells that say **Note**). They are also saved in `NOTES.md`.

# %% [markdown]
# ### A few words I'll use
# * **Cancellation rate**: the share of bookings that were cancelled.
# * **Leak**: a column that already contains the answer (or is only filled in after the answer is known). A model that uses it looks brilliant on paper and is useless in real life, because at the time you need the prediction that column does not exist yet.
# * **Lead time**: days between the day the guest booked and the day they are due to arrive.
# * **ADR (average daily rate)**: the price per night of the booking.
# * **Baseline**: a very dumb guess that any real model has to beat.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import load_raw, audit, MONTHS, read_plain, out_dir
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report(out_dir(PROJ))
with stage("load", 120): raw = read_plain()
print(raw.shape)
raw.head(3).T

# %% [markdown]
# I read the file with `keep_default_na=False` first so that pandas does not quietly turn text such as "NULL" and "NA" into empty cells. I want to see exactly what the file says.

# %%
raw.sample(15, random_state=5)

# %% [markdown]
# **Note A1.** Fifteen random rows. Many have `agent` or `company` written as the text **NULL** (not an empty cell, the word NULL). Pandas normally hides this by turning it into missing. I will count them in a moment. The `reservation_status` column says `Check-Out` or `Canceled` or `No-Show`, which looks suspiciously like the answer to `is_canceled`. The arrival date is spread over three columns (year, month name, day) plus a week number.

# %% [markdown]
# ## A. The target and the first trap: reservation_status
# **Why:** if `reservation_status` is just a different spelling of `is_canceled`, I must keep it out of the model. Let me count it against the target.

# %%
ct = pd.crosstab(raw.reservation_status, raw.is_canceled); display(ct)
rate = raw.is_canceled.mean(); print(f"overall cancellation rate: {100*rate:.1f}%")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
ax[0].bar(["kept (0)", "cancelled (1)"], raw.is_canceled.value_counts().sort_index().values, color=["C2", "C3"]); ax[0].set_ylabel("bookings"); ax[0].set_title("how many bookings were cancelled?")
ct.plot.barh(stacked=True, ax=ax[1], color=["C2", "C3"], legend=False); ax[1].set_xlabel("bookings"); ax[1].set_title("reservation_status against the target")
mix = int(((ct[0] > 0) & (ct[1] > 0)).sum())
rep.fig(fig, "target_and_status", f"{100*rate:.1f}% of the {len(raw):,} bookings were cancelled. The column reservation_status matches the target perfectly: every Canceled ({ct.loc['Canceled',1]:,}) and No-Show ({ct.loc['No-Show',1]:,}) row is a 1 and every Check-Out ({ct.loc['Check-Out',0]:,}) row is a 0, with {mix} statuses mixed. It is a copy of the answer.", "0. What we have")
rep.result("cancellation rate (%)", float(100 * rate)); rep.result("rows", len(raw))

# %% [markdown]
# **Note A2.** `reservation_status` is the target spelled differently, so it is a pure leak. There is nothing to learn from it. I exclude it.
# Its partner `reservation_status_date` is the date that status was set. For a cancelled booking that is the day of cancellation, which only exists after the cancel happened. Let me check that against the arrival date.

# %%
rd = pd.to_datetime(raw.reservation_status_date); mi = {m: i + 1 for i, m in enumerate(MONTHS)}
arr = pd.to_datetime(dict(year=raw.arrival_date_year, month=raw.arrival_date_month.map(mi), day=raw.arrival_date_day_of_month))
gap = (arr - rd).dt.days
before = gap.groupby(raw.is_canceled).apply(lambda s: 100 * (s > 0).mean())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for v, c, n in [(0, "C2", "kept"), (1, "C3", "cancelled")]: ax[0].hist(gap[raw.is_canceled == v].clip(-30, 400), bins=80, alpha=.6, color=c, label=n)
ax[0].set_xlabel("days between status date and arrival date (negative = after arrival)"); ax[0].set_ylabel("bookings"); ax[0].legend(); ax[0].set_title("when was the status written?")
ax[1].bar(["kept", "cancelled"], before.values, color=["C2", "C3"]); ax[1].set_ylabel("% with status date BEFORE arrival"); ax[1].set_title("status date before arrival?")
rep.fig(fig, "status_date_leak", f"For {before[1]:.0f}% of cancelled bookings the status date is before the arrival date (it is the day they cancelled) and for {before[0]:.0f}% of kept bookings (their date is the day the guest checked out, on or after arrival). Knowing this date separates the two groups almost perfectly, so it leaks the answer too.", "0. What we have")
rep.result("share of cancelled with status date before arrival (%)", float(before[1]))

# %% [markdown]
# **Note A3.** Same verdict for `reservation_status_date`: it is a leak and I exclude it. These two columns are the biggest trap in this dataset. A model trained on them would score close to 100% and would be worthless.

# %% [markdown]
# ## B. Prices (adr): zeros, a negative, a huge outlier
# **Why:** price per night should be a positive number in the tens or low hundreds. Let me look at the extremes.

# %%
print("the 5 highest adr"); display(raw.sort_values("adr").tail(5)[["hotel", "is_canceled", "lead_time", "adults", "market_segment", "deposit_type", "adr", "arrival_date_year", "arrival_date_month"]])
print("the lowest adr"); display(raw.sort_values("adr").head(3)[["hotel", "is_canceled", "adults", "market_segment", "deposit_type", "adr", "arrival_date_year"]])
n0, nneg, nbig = int((raw.adr == 0).sum()), int((raw.adr < 0).sum()), int((raw.adr > 1000).sum())
print("adr == 0:", n0, " adr < 0:", nneg, " adr > 1000:", nbig)
print("adr == 0 by market segment:"); print(raw[raw.adr == 0].market_segment.value_counts().to_dict())

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].hist(raw.adr, bins=100, color="C0"); ax[0].set_yscale("log"); ax[0].set_xlabel("price per night (adr)"); ax[0].set_ylabel("bookings (log scale)"); ax[0].set_title("all values: one lonely bar far right")
ax[1].hist(raw.adr[(raw.adr > 0) & (raw.adr < 400)], bins=100, color="C0"); ax[1].set_xlabel("price per night, between 0 and 400"); ax[1].set_title("the normal range")
z = raw.assign(zero=raw.adr == 0).groupby("market_segment").zero.mean().sort_values() * 100
ax[2].barh(z.index, z.values, color="C1"); ax[2].set_xlabel("% of bookings with adr = 0"); ax[2].set_title("who has a zero price?")
rep.fig(fig, "adr_traps", f"adr has {n0:,} zeros, {nneg} negative value (minimum {raw.adr.min():.2f}) and {nbig} value above 1000 (the maximum is {raw.adr.max():,.0f}, while the median is {raw.adr.median():.0f}). The zeros are concentrated in the {z.index[-1]} segment ({z.iloc[-1]:.0f}% of its bookings), which fits free stays.", "0. What we have")

# %% [markdown]
# **Note B1.** One entry of 5,400 per night: almost certainly a typo (the next highest is 510). One negative price (-6.38). Both are impossible and I will drop them. The 1,959 zeros are real: free stays, mostly in the Complementary segment, so zero means "no charge". I keep them and add a flag column `adr_zero`.

# %% [markdown]
# ## C. Guests and missing values
# **Why:** a booking with no adults, or empty cells that are really text, needs a decision.

# %%
a = audit(load_raw())
miss_txt = {c: int((raw[c].astype(str).isin(["NULL", "NA"])).sum()) for c in raw.columns}; miss_txt = {k: v for k, v in miss_txt.items() if v}
print("columns holding the text NULL or NA:", miss_txt)
print("adults == 0:", a["adults == 0"], " no guests at all:", a["no guests at all"], " children missing:", a["children missing"])
display(raw[raw.adults == 0].sample(6, random_state=1)[["hotel", "adults", "children", "babies", "market_segment", "adr", "is_canceled"]])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
s = pd.Series(miss_txt).sort_values(); ax[0].barh(s.index, 100 * s.values / len(raw), color="C4"); ax[0].set_xlabel("% of rows where the cell says NULL or NA"); ax[0].set_title("missing data hiding as text")
ga = raw.groupby("adults").is_canceled.agg(["mean", "size"]).loc[:4]; ax[1].bar(ga.index.astype(str), 100 * ga["mean"], color="C0"); ax[1].set_xlabel("number of adults"); ax[1].set_ylabel("% cancelled"); ax[1].set_title("cancellation rate by number of adults")
for i, (m, n) in enumerate(zip(ga["mean"], ga["size"])): ax[1].text(i, 100 * m, f"n={n:,}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "missing_and_adults", f"The text NULL hides {miss_txt['company']/len(raw)*100:.0f}% of company cells, {miss_txt['agent']/len(raw)*100:.0f}% of agent cells and {miss_txt['country']} country cells; children has {miss_txt['children']} NA cells. Bookings with 0 adults number {a['adults == 0']}, and {a['no guests at all']} of them have no guests at all.", "0. What we have")

# %% [markdown]
# **Note C1.** `company` is NULL in about 94% of rows and `agent` in about 14%. That is not noise: not having an agent or a company is itself information (a walk-in or direct booking), so I turn each into a yes/no flag (`has_agent`, `has_company`) and drop the long id numbers. Company and agent ids could be used as categories, but with hundreds of values and many used a handful of times they would just memorise the training data.
# **Note C2.** 403 rows have 0 adults. 223 of them list children or babies (a child cannot be the only guest, so that looks like a data entry slip) and 180 have no guest of any kind. Rooms with nobody in them are not real bookings, so I drop those 180 and keep the others.

# %% [markdown]
# ## D. Country and lead time
# **Why:** a few categories can dominate, and very long lead times need a decision.

# %%
cc = raw.country.value_counts(); top = cc.head(10); share = 100 * cc / len(raw)
lt = raw.lead_time; n365 = int((lt > 365).sum())
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].barh(top.index[::-1], share.head(10).values[::-1], color="C0"); ax[0].set_xlabel("% of all bookings"); ax[0].set_title("ten biggest countries")
ax[1].hist(lt, bins=100, color="C1"); ax[1].set_yscale("log"); ax[1].axvline(365, color="r", ls="--"); ax[1].set_xlabel("lead time (days between booking and arrival)"); ax[1].set_ylabel("bookings (log scale)"); ax[1].set_title("lead time has a long right tail")
rep.fig(fig, "country_leadtime", f"Portugal (PRT) alone is {share['PRT']:.0f}% of bookings, and the top 5 countries make up {share.head(5).sum():.0f}%, out of {cc.size} codes. Lead time runs from {lt.min()} to {lt.max()} days (median {lt.median():.0f}); {n365:,} bookings ({100*n365/len(raw):.1f}%) were made more than a year ahead.", "0. What we have")

# %% [markdown]
# **Note D1.** Five countries cover about 73% of bookings and many codes appear a handful of times. I will keep the 10 biggest and group the rest as "Other", so rare codes cannot be memorised.
# **Note D2.** Lead times above a year are real in this business (group and tour bookings made far ahead), so I keep them. I use the log of lead time for the simple model (it squashes the long tail) and the raw number for tree models, which do not care about scale.

# %% [markdown]
# ## E. Time: arrival date is in pieces, and the data covers two and a bit years
# **Why:** if cancellations change over time, a fair test must train on the past and test on the future.

# %%
d = raw.assign(arrival=arr); ym = d.arrival.dt.to_period("M"); vol = d.groupby([ym, "hotel"]).size().unstack()
print("first arrival:", arr.min().date(), " last arrival:", arr.max().date())
print("months present per year:", raw.groupby("arrival_date_year").arrival_date_month.nunique().to_dict())
fig, ax = plt.subplots(figsize=(11, 3.8))
vol.plot(ax=ax, marker="o", ms=3); ax.set_ylabel("bookings arriving that month"); ax.set_xlabel(""); ax.set_title("bookings by arrival month")
rep.fig(fig, "volume_by_month", f"Arrivals run from {arr.min():%b %Y} to {arr.max():%b %Y} ({ym.nunique()} months). The first year covers only {raw.groupby('arrival_date_year').arrival_date_month.nunique()[2015]} months (July to December 2015), so seasons are not equally represented; the busiest month is {vol.sum(axis=1).idxmax()} with {vol.sum(axis=1).max():,} bookings.", "0. What we have")

# %% [markdown]
# **Note E1.** Arrival date is in three columns (year, month name, day) plus a week number. I rebuild a proper date from year, month and day. 2015 has only July to December, so its months differ from the other years: that is one more reason not to shuffle rows randomly.
# **Note E2.** Because the hotel will use the model on future bookings, I will train on earlier arrivals and test on later ones (time-based split). A random split would let the model peek at the future.

# %% [markdown]
# ## F. What I take into part 1
# 1. `reservation_status` and `reservation_status_date` are leaks. Exclude (A2, A3).
# 2. Drop adr < 0 (1 row), adr > 1000 (1 row) and bookings with no guests (180 rows). Keep zeros with a flag (B1, C2).
# 3. NULL text becomes missing. Agent and company turn into yes/no flags, country keeps the top 10 (C1, D1).
# 4. Time split by arrival date, with a look at drift by hotel and month (E2).
# 5. Other columns that may also be late information: parking spaces, room changes, special requests, booking changes. These get checked in part 1.

# %%
rep.result("zero-price bookings (adr = 0)", n0); rep.result("bookings with lead time over 365 days", n365)
print("figures so far:", rep.count())
