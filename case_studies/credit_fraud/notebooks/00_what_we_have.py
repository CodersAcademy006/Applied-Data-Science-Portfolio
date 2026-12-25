# %% [markdown]
# # Credit card fraud, part 0: what do we have?
#
# **The question for the whole project:** how well can fraud be caught when it is this rare, and what does catching it cost?
#
# This notebook only reads. No model, no chart until I have looked at real rows. *Why:* every later choice (how to split, which score to trust, what to do with odd values) should come from something I saw with my own eyes.
#
# **Where the data comes from.** The ULB Machine Learning Group published 284,807 real card transactions made by European cardholders over two days in September 2013. 492 are frauds (0.17%). Licence: ODbL for the database, DbCL for the contents. There is no older project to review here, so the starting point is the raw file.
#
# ### Words I will use
# * **Fraud / Class = 1**: a transaction the card owner later reported as not theirs. Class 0 is a normal transaction.
# * **Imbalance**: one group is far bigger than the other. Here normal rows outnumber fraud about 580 to 1.
# * **PCA**: a maths trick that mixes the original columns into new ones (V1 to V28) that are uncorrelated with each other. The bank did this to hide the real columns (card type, merchant and so on). The V columns carry signal but have no readable meaning.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report, stage
from data import load_raw, audit, V
pd.set_option("display.width", 200, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
rep = Report(PROJ)
df = load_raw()
print(df.shape, "| MB in memory:", round(df.memory_usage().sum() / 1e6, 1))

# %% [markdown]
# ## A. First look: shape, types, head
# **Why:** confirm the file is what the Kaggle page says before trusting anything.

# %%
print(df.dtypes.value_counts().to_string())
print("\nclass counts:\n", df.Class.value_counts().to_string())
df.iloc[:, [0, 1, 2, 3, 4, 28, 29, 30]].head(8)

# %% [markdown]
# **Note A1.** 284,807 rows, 31 columns: `Time`, `V1`..`V28`, `Amount`, `Class`. All numbers, no missing cells (checked in part 1 with a count). `Class` has 492 ones.
#
# **Note A2.** `Time` is whole seconds since the first transaction (row 0 is time 0). Many rows share a second, so the file is ordered by time but time alone does not give a unique row id.

# %% [markdown]
# ## B. A random sample of normal rows and the extremes
# **Why:** a random sample shows what "typical" looks like, and the largest and smallest values show what is odd.

# %%
sub = df[["Time", "V1", "V2", "V3", "V17", "Amount", "Class"]]
print("random 10 rows"); print(sub.sample(10, random_state=1).sort_index().to_string())
print("\n5 largest Amounts"); print(sub.sort_values("Amount").tail(5).to_string())
print("\nmost common Amounts:"); print(df.Amount.round(2).value_counts().head(8).to_string())

# %% [markdown]
# **Note B1.** Amounts range from 0 to 25,691.16. The typical row is small (median 22). The most common Amount is exactly 1.00 (13,688 rows), then 1.98, 0.89, 9.99. Prices like 9.99 and 1.98 look like real shop prices.
#
# **Note B2.** Exactly 1,825 rows have an Amount of 0. Zero is probably a card check or a failed authorisation, which would make it a non-sale. I will check later whether zeros are more common among frauds.
#
# **Note B3.** The V columns have big outliers: V1 goes down to -56 and V7 up to 121 while most values sit near 0 to 2. These came out of PCA, so a large value means "far from usual" and is not an entry error.

# %% [markdown]
# ## C. All 492 frauds next to normal rows
# **Why:** the whole project is about these 492 rows, so I read them directly. First the Amounts, then the V columns, then the timing.

# %%
fr, ok = df[df.Class == 1], df[df.Class == 0]
print("fraud Amounts:\n", fr.Amount.describe().round(2).to_string())
print("\nmost common fraud Amounts:\n", fr.Amount.round(2).value_counts().head(6).to_string())
print(f"\nshare of rows with Amount <= 1:  fraud {(fr.Amount <= 1).mean():.1%}   normal {(ok.Amount <= 1).mean():.1%}")
print(f"largest fraud Amount: {fr.Amount.max():.2f}   largest normal Amount: {ok.Amount.max():.2f}")
print("\nall 492 frauds, first 12 and last 6 (selected columns)")
pd.concat([fr[["Time", "V1", "V3", "V4", "V12", "V14", "V17", "Amount"]].head(12), fr[["Time", "V1", "V3", "V4", "V12", "V14", "V17", "Amount"]].tail(6)])

# %%
print("average of each V column, fraud vs normal (rounded to 1 decimal):")
m = pd.DataFrame({"fraud": fr[V].mean(), "normal": ok[V].mean()}).T.round(1); m.iloc[:, :14]

# %% [markdown]
# **Note C1.** Fraud Amounts are mostly small. Median 9.25, but the biggest is 2,125.87. Normal rows reach 25,691. So the biggest money is not in the fraud rows. Exactly 1.00 is the single most common fraud amount (113 of 492 rows) and 99.99 appears 27 times. Likely card testing: a thief tries a tiny charge to see if the card works.
#
# **Note C2.** 36.8% of frauds have an Amount of 1 or less, against 10.7% of normal rows. That is a readable signal, so `Amount` will matter.
#
# **Note C3.** In the V columns, the normal rows average about 0 in every column (that is what PCA does). Fraud rows do not: V1, V3, V5, V7, V10, V12, V14, V16, V17 are far negative (about -5 to -7) and V2, V4, V11 are positive. The frauds sit in a different place in V-space. This is the main reason models will find them.
#
# **Note C4.** Because V1..V28 are anonymised, I cannot say what "V14" means in real life. I can say which ones separate fraud from normal, and nothing about why. Only `Time` and `Amount` are readable. That limits every explanation later: I can tell the bank which transactions look odd, but not what the pattern is in words.

# %% [markdown]
# ## D. Timing
# **Why:** `Time` covers 48 hours. If fraud is not spread evenly, a model that learns the early part may not work on the late part, and that decides how I split the data.

# %%
df["hour"] = (df.Time // 3600).astype(int)
hr = df.groupby("hour").Class.agg(n="size", frauds="sum"); hr["rate_per_10k"] = 1e4 * hr.frauds / hr.n
print("hours with the most frauds:\n", hr.sort_values("frauds", ascending=False).head(5).to_string())
print("\nhours with the highest fraud rate (per 10,000):\n", hr[hr.n > 1000].sort_values("rate_per_10k", ascending=False).head(5).to_string())
print(f"\nlast time: {df.Time.max():.0f} s = {df.Time.max() / 3600:.2f} hours; frauds in first 24h {fr.Time.lt(86400).sum()}, in second 24h {fr.Time.ge(86400).sum()}")

# %% [markdown]
# **Note D1.** The data runs 47.998 hours. Traffic follows the day: quiet hours (about 1,000 to 2,000 rows per hour) and busy hours (about 8,000). Fraud does not follow traffic. The busiest fraud hour (11) has 43 frauds; hours 2 and 26 have 21 and 36 in a quiet time. So the fraud *rate* is much higher at night. I'll test this in part 1.
#
# **Note D2.** Time is not a repeating clock but a counter. I can build "hour of day" from it (the first transaction hour is unknown, so it is an hour of day only up to a shift). I will not feed raw `Time` as a number to the models, since the test period lies after every training time and a tree cannot extrapolate.

# %% [markdown]
# ## E. Plan after reading (so that later steps have reasons)
# 1. Accuracy is useless for 0.17% fraud. Show it with numbers in part 1.
# 2. Split by time: train on the first 80% of rows, test on the last 20%. The test set is kept sealed until part 3.
# 3. Duplicates: 1,081 exact copies. Part 1 decides what to do.
# 4. Main score is precision-recall AUC, plus a money view with assumed costs.
#
# Figures below are drawn after the notes above on purpose.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(["normal", "fraud"], [len(ok), len(fr)], color=["#4c78a8", "#e45756"]); ax[0].set_yscale("log")
for i, v in enumerate([len(ok), len(fr)]): ax[0].text(i, v * 1.2, f"{v:,}", ha="center")
ax[0].set_ylabel("rows (log scale)"); ax[0].set_title("How many of each")
ax[1].pie([len(ok), len(fr)], colors=["#4c78a8", "#e45756"], wedgeprops=dict(width=.35), startangle=90)
ax[1].set_title("Share of rows (the red sliver is the fraud)"); ax[1].text(0, 0, f"{100*len(fr)/len(df):.2f}%\nfraud", ha="center", va="center")
rep.fig(fig, "class_balance", f"Only {len(fr)} of {len(df):,} rows ({100*len(fr)/len(df):.3f}%) are fraud, about {len(ok)/len(fr):.0f} normal rows for each fraud.", "0. What we have")

# %%
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.bar(hr.index, hr.n, color="#9ecae1", label="all transactions"); ax.set_ylabel("transactions per hour"); ax.set_xlabel("hours since the first transaction")
ax2 = ax.twinx(); ax2.plot(hr.index, hr.frauds, color="#e45756", marker="o", label="frauds"); ax2.set_ylabel("frauds per hour"); ax2.grid(False)
ax.set_title("Traffic follows the day, fraud does not follow traffic")
rep.fig(fig, "traffic_vs_fraud_by_hour", f"Hour {int(hr.frauds.idxmax())} has the most frauds ({int(hr.frauds.max())}); quiet night hours like hour 2 still hold {int(hr.frauds[2])} frauds in only {int(hr.n[2]):,} transactions.", "0. What we have")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
bins = np.logspace(-2, np.log10(26000), 40)
ax[0].hist(ok.Amount.clip(lower=.01), bins=bins, alpha=.6, density=True, label="normal", color="#4c78a8")
ax[0].hist(fr.Amount.clip(lower=.01), bins=bins, alpha=.6, density=True, label="fraud", color="#e45756")
ax[0].set_xscale("log"); ax[0].set_xlabel("Amount (log scale)"); ax[0].set_ylabel("share of rows"); ax[0].legend(); ax[0].set_title("Amounts: fraud leans small")
top = fr.Amount.round(2).value_counts().head(6)
ax[1].barh(top.index.astype(str)[::-1], top.values[::-1], color="#e45756"); ax[1].set_xlabel("number of frauds"); ax[1].set_ylabel("Amount"); ax[1].set_title("Most common fraud Amounts")
rep.fig(fig, "amount_fraud_vs_normal", f"Median fraud Amount is {fr.Amount.median():.2f} against {ok.Amount.median():.2f} for normal rows, and {(fr.Amount<=1).mean():.0%} of frauds are 1 or less ({(fr.Amount==1).sum()} are exactly 1.00).", "0. What we have")

# %%
fig, ax = plt.subplots(figsize=(11, 3.8))
d = (fr[V].mean() - ok[V].mean()); order = d.abs().sort_values(ascending=False).index
ax.bar(order, d[order], color=["#e45756" if x > 0 else "#4c78a8" for x in d[order]]); ax.set_ylabel("average for fraud minus average for normal")
ax.set_title("Which anonymous columns differ most for fraud (V columns sorted by gap)"); ax.tick_params(axis="x", rotation=60)
rep.fig(fig, "v_mean_gap", f"{', '.join(order[:4])} show the biggest gaps between fraud and normal averages (largest gap {d[order[0]]:+.1f}); the columns have no readable meaning, only a direction.", "0. What we have")

# %%
rep.result("rows", len(df)); rep.result("frauds", int(len(fr))); rep.result("fraud_rate_pct", float(100 * len(fr) / len(df)))
print("figures so far:", rep.count())
