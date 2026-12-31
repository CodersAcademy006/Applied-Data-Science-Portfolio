# %% [markdown]
# # Used cars, part 1: the junk hunt
#
# **The question.** Which listings carry a price or a mileage that no real car could have, how many are there, and what do they look like? A model that learns from `$1` and `$123456789` prices learns nonsense, so I find them with named rules before I model anything.
#
# **How this notebook works.** For each kind of junk I (1) write a rule with a plain reason, (2) count it, (3) write a guess about who posts it **before** I test the guess, (4) let the code give the verdict. The verdict text is built from the computed numbers, so it cannot drift from the data.
#
# **Rule of the exam.** The newest 15% of cleaned listings (by posting time) are locked away as the final exam. Everything after the cleaning step in this notebook looks at the older listings only. The junk counts themselves use all raw rows, because they describe the file and involve no price model.
#
# **Words used here**
# * **Placeholder price**: a number typed only to get past the form ($0, $1, $123456789).
# * **Ladder digits**: 1234, 123456789 and so on, the keyboard-mash price.
# * **Heaping**: values pile up on round numbers because people round.
# * **Median**: the middle value. Half the listings are cheaper, half dearer. One huge fake price cannot move it, unlike the mean (the plain average).

# %%
import os, sys, pathlib, warnings
if os.environ.get("USEDCARS_SAMPLE") == "1": os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report, stage
from data import load_raw, audit, clean, price_reason, odo_reason, SMOKE, CLEAN, POST_YEAR
from features import add_features, fit_vocab, split_exam, CATS
from nbutil import paths, say, verdict, usd
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep"); _, OUT = paths(HERE); rep = Report(OUT)
raw = load_raw(); n = len(raw)
raw["age"] = POST_YEAR - raw.year
raw["p_reason"] = price_reason(raw.price); raw["o_reason"] = odo_reason(raw.odometer, raw.year)
raw["junk_price"] = raw.p_reason != "ok"; raw["junk_odo"] = raw.o_reason != "ok"
aud = pd.Series(audit(raw)); print(n, "raw rows"); aud.to_frame("rows").T

# %% [markdown]
# ## 1. Every kind of junk, counted
# **Why:** one table of counts shows which problems matter and which are rare.

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
pc = raw.p_reason[raw.junk_price].value_counts(); ax[0].barh(pc.index, pc.values, color="#c0504d"); ax[0].set_xlabel("listings"); ax[0].set_title("Price rules that fire"); ax[0].invert_yaxis()
oc = raw.o_reason[raw.junk_odo].value_counts(); ax[1].barh(oc.index, oc.values, color="#f58518"); ax[1].yaxis.tick_right(); ax[1].set_xlabel("listings"); ax[1].set_title("Odometer rules that fire"); ax[1].invert_yaxis()
rep.fig(fig, "junk_by_rule", f"{raw.junk_price.sum():,} listings ({100*raw.junk_price.mean():.1f}%) fail a price rule and {raw.junk_odo.sum():,} ({100*raw.junk_odo.mean():.1f}%) fail an odometer rule. The biggest price culprit is '{pc.index[0]}' with {pc.iloc[0]:,} listings.", "1. The junk hunt: counting the impossible")

# %% [markdown]
# **Note 1.1.** The rules are deliberately plain. A price under $500 or over $150,000 is outside what ordinary used cars ask. An odometer above 500,000 miles or exactly 123456 is a typo. A car older than three years showing 0 miles has a placeholder odometer. Each rule is one line in `src/data.py` with a reason.
#
# ## 2. Round numbers and heaping in the price
# **Why:** real asking prices are rounded by people. Seeing which endings pile up tells me how fine the price is, and so how much error is unavoidable (nobody will ever predict $4,995 against $5,000).

# %%
rp = raw[raw.p_reason == "ok"].price
end = (rp % 1000).astype(int).value_counts(normalize=True).head(10) * 100
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar([f"..{i:03d}" for i in end.index], end.values, color="#4c78a8"); ax[0].set_ylabel("% of real-looking prices"); ax[0].set_xlabel("last three digits of the price"); ax[0].set_title("Ten most common price endings")
bands = pd.cut(rp, [500, 2000, 5000, 10000, 20000, 40000, 150000], include_lowest=True)
rnd = (rp % 500 == 0).groupby(bands, observed=True).mean() * 100
ax[1].bar([str(i) for i in rnd.index], rnd.values, color="#f58518"); ax[1].set_ylabel("% priced at an exact multiple of $500"); plt.setp(ax[1].get_xticklabels(), rotation=30, ha="right"); ax[1].set_xlabel("price band")
rep.fig(fig, "price_heaping", f"{end.iloc[0]:.0f}% of real-looking prices end in '{end.index[0]:03d}'. The share priced at an exact multiple of $500 is {rnd.iloc[0]:.0f}% in the cheapest band and {rnd.iloc[-1]:.0f}% in the dearest band. " + ("Sellers round, so a typical miss of a few hundred dollars is part of the data." if rnd.max() > 10 else "Rounding is mild in these prices."), "1. The junk hunt: counting the impossible")

# %% [markdown]
# ## 3. Guesses about who posts junk (written before the tests)
# **Why guess first:** if I only look at charts, I will find a story for whatever shows up. Writing the guess first means a wrong guess is visible as wrong.
#
# * **G1.** Junk prices are more common on listings with no VIN (the 17-character car ID).
# * **G2.** Junk-price listings have shorter descriptions (the real price is probably in the text of other listings, but a junk-price post is quick to type).
# * **G3.** Junk prices are most common on the newest cars (dealers who say "call for price" on late-model cars).
# * **G4.** Odometers ending in 000 are far more common than the 0.1% that chance would give.
# * **G5.** Listings with a junk odometer also have a junk price more often than other listings.
# * **G6.** Cheap cars are reposted more often than dear cars (cheap cars sell slowly and sellers repost).

# %%
r1 = raw.groupby(raw.VIN.notna()).junk_price.mean() * 100
verdict("Junk prices are more common on listings with no VIN.", r1[False] > r1[True],
        f"Junk-price rate is {r1[False]:.1f}% with no VIN against {r1[True]:.1f}% with a VIN (ratio {r1[False]/max(r1[True],1e-9):.2f}).")
dj = raw.groupby("junk_price").desc_len.median()
verdict("Junk-price listings have shorter descriptions.", dj[True] < dj[False],
        f"Median description is {dj[True]:,.0f} characters for junk-price listings and {dj[False]:,.0f} for the rest.")
ab = pd.cut(raw.age, [-1, 1, 3, 6, 10, 15, 30], labels=["0-1", "2-3", "4-6", "7-10", "11-15", "16-30"])
r3 = raw.groupby(ab, observed=True).junk_price.mean() * 100
verdict("Junk prices are most common on the newest cars.", r3.idxmax() in ("0-1", "2-3"),
        f"The highest junk rate is in the age band '{r3.idxmax()}' years ({r3.max():.1f}%); the lowest is '{r3.idxmin()}' ({r3.min():.1f}%).")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].bar(["no VIN", "has VIN"], [r1[False], r1[True]], color=["#c0504d", "#4c78a8"]); ax[0].set_ylabel("% listings with a junk price")
ax[1].bar(r3.index.astype(str), r3.values, color="#4c78a8"); ax[1].set_xlabel("car age in years"); ax[1].set_ylabel("% listings with a junk price")
ax[2].boxplot([np.log10(raw[raw.junk_price].desc_len + 1), np.log10(raw[~raw.junk_price].desc_len + 1)], tick_labels=["junk price", "other"]); ax[2].set_ylabel("log10(description length + 1)")
rep.fig(fig, "who_posts_junk_prices", f"Junk price rate: {r1[False]:.1f}% without a VIN against {r1[True]:.1f}% with one. By car age it peaks at '{r3.idxmax()}' years ({r3.max():.1f}%). Median description length is {dj[True]:,.0f} (junk) against {dj[False]:,.0f} characters (other).", "2. Guesses about who posts junk")

# %%
ev = raw.odometer.dropna().astype(int)
ev = ev[ev.between(1, ODO := 500000)]
share000 = (ev % 1000 == 0).mean() * 100; share500 = (ev % 500 == 0).mean() * 100
verdict("Odometers ending in 000 are far more common than chance (0.1%).", share000 > 1,
        f"{share000:.1f}% of odometers end in 000 ({share000/0.1:.0f} times chance) and {share500:.1f}% are multiples of 500. Sellers round their mileage.")
ending = (ev % 10).value_counts(normalize=True).sort_index() * 100
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(ending.index.astype(str), ending.values, color="#4c78a8"); ax[0].axhline(10, ls="--", c="k", lw=1, label="10% if digits were random"); ax[0].set_xlabel("last digit of the odometer"); ax[0].set_ylabel("% of listings"); ax[0].legend(frameon=False)
last3 = (ev % 1000).value_counts(normalize=True).head(8) * 100
ax[1].bar([f"..{i:03d}" for i in last3.index], last3.values, color="#f58518"); ax[1].set_ylabel("% of listings"); ax[1].set_xlabel("most common last three digits")
rep.fig(fig, "odometer_heaping", f"The last digit '0' appears in {ending.get(0, 0):.0f}% of odometers where random digits would give 10%. The most common ending is '..{last3.index[0]:03d}' with {last3.iloc[0]:.1f}%. " + ("Mileage is rounded by sellers, so it is a rough number." if ending.get(0, 0) > 15 else "Mileage endings look close to random."), "2. Guesses about who posts junk")

# %%
c = raw.groupby("junk_odo").junk_price.mean() * 100
verdict("Listings with a junk odometer also have a junk price more often.", c[True] > c[False],
        f"Junk-price rate is {c[True]:.1f}% on junk-odometer listings against {c[False]:.1f}% on the others. {'The two kinds of junk go together, so one careless post often has both.' if c[True] > c[False] else 'They do not go together.'}")
cheap = pd.cut(raw.price.where(raw.p_reason == "ok"), [500, 2000, 5000, 10000, 20000, 40000, 150000], include_lowest=True)
rp_ = raw.assign(dup=raw.duplicated(["price", "year", "manufacturer", "model", "odometer", "state", "paint_color", "transmission", "fuel"], keep=False)).groupby(cheap, observed=True).dup.mean() * 100
verdict("Cheap cars are reposted more often than dear cars.", rp_.iloc[0] > rp_.iloc[-1],
        f"{rp_.iloc[0]:.1f}% of listings in the cheapest band have a twin, against {rp_.iloc[-1]:.1f}% in the dearest band.")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(["other", "junk odometer"], [c[False], c[True]], color=["#4c78a8", "#c0504d"]); ax[0].set_ylabel("% with a junk price")
ax[1].bar([str(i) for i in rp_.index], rp_.values, color="#f58518"); ax[1].set_ylabel("% of listings that have a twin"); plt.setp(ax[1].get_xticklabels(), rotation=30, ha="right"); ax[1].set_xlabel("price band")
rep.fig(fig, "junk_pairs_and_reposts", f"A junk odometer goes with a junk price {c[True]:.1f}% of the time against {c[False]:.1f}% otherwise. The repost share is {rp_.iloc[0]:.1f}% for the cheapest band and {rp_.iloc[-1]:.1f}% for the dearest.", "2. Guesses about who posts junk")

# %% [markdown]
# **Note 1.2.** Verdicts above are computed, so wrong guesses stay in the notebook. The practical result is the same either way: junk is a property of how a post was typed, and it touches price, odometer and year together, so rules are applied to all three.
#
# ## 4. Where the junk is on the map
# **Why:** if junk concentrates in a few states, I need to know before comparing states later. Otherwise a state that looks cheap might only have more fake prices.

# %%
st = raw.groupby("state").agg(n=("price", "size"), junk=("junk_price", "mean")); st = st[st.n >= max(30, n // 2000)].sort_values("junk")
fig, ax = plt.subplots(figsize=(12, 3.8)); ax.bar(st.index.astype(str), st.junk * 100, color="#4c78a8"); ax.axhline(raw.junk_price.mean() * 100, ls="--", c="k", lw=1); ax.set_ylabel("% listings with a junk price"); plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
rep.fig(fig, "junk_by_state", f"Junk-price share runs from {100*st.junk.min():.1f}% in '{st.index[0]}' to {100*st.junk.max():.1f}% in '{st.index[-1]}' (dashed line: overall {100*raw.junk_price.mean():.1f}%). States with a high share need the junk removed before any price comparison.", "2. Guesses about who posts junk")

# %% [markdown]
# ## 5. Cleaning with a logged rule per step
# **Why a log:** each removal is a decision. The count per rule shows what each decision cost, so a reader can disagree with one rule without throwing out the rest.

# %%
df, log = clean(raw.drop(columns=["age", "p_reason", "o_reason", "junk_price", "junk_odo"]))
lg = pd.DataFrame(log, columns=["rule", "rows"])
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.barh(lg.rule, lg.rows, color="#c0504d"); ax.invert_yaxis(); ax.set_xlabel("rows removed (or fixed) by this rule, in the order applied")
rep.fig(fig, "cleaning_log", f"Cleaning keeps {len(df):,} of {n:,} listings ({100*len(df)/n:.1f}%). The biggest cut is '{lg.rule[lg.rows.idxmax()][:45]}...' with {lg.rows.max():,} rows.", "3. Cleaning and the locked exam")
lg

# %% [markdown]
# ## 6. How much did the junk matter? Plain average against middle value
# **Why:** this is the cheapest proof that cleaning is worth it. I compute the average and the median price with and without the junk.

# %%
stats = pd.DataFrame({"raw": [raw.price.mean(), raw.price.median()], "clean": [df.price.mean(), df.price.median()]}, index=["mean", "median"])
fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(2); ax.bar(x - .2, stats.raw, .4, label="raw file"); ax.bar(x + .2, stats.clean, .4, label="after cleaning"); ax.set_xticks(x); ax.set_xticklabels(stats.index); ax.set_yscale("log"); ax.set_ylabel("price ($, log scale)"); ax.legend(frameon=False)
rep.fig(fig, "junk_effect_on_average", f"The raw mean price is {usd(stats.raw['mean'])} against {usd(stats.clean['mean'])} after cleaning, a swing of about {stats.raw['mean']/stats.clean['mean']:.2g} times. The median moves only from {usd(stats.raw['median'])} to {usd(stats.clean['median'])}.", "3. Cleaning and the locked exam")

# %%
dev, exam, cut = split_exam(df)
print(f"dev {len(dev):,} older listings | exam {len(exam):,} newest listings (posted {cut.date()} or later) | {len(df)-len(dev)-len(exam):,} older listings dropped because the same car is in the exam")
df.to_parquet(CLEAN); rep.result("listings after cleaning", len(df)); rep.result("dev listings", len(dev)); rep.result("exam listings (not looked at)", len(exam)); rep.result("exam starts", str(cut))
rep.result("junk price share of raw (%)", round(100 * raw.junk_price.mean(), 2)); rep.result("junk odometer share of raw (%)", round(100 * raw.junk_odo.mean(), 2))
rep.result("raw mean price", round(float(stats.raw["mean"]), 0)); rep.result("clean median price", round(float(stats.clean["median"]), 0))
vocab = fit_vocab(dev)

# %% [markdown]
# **Note 1.3.** From here on only `dev` is used. The exam listings are the newest in time, and any car that also appears in the exam (same VIN, or same make, model, year and mileage group) is taken out of `dev`, so the exam cars are cars the model has never seen in another post.
#
# ## 7. The clean price and the clean mileage

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(dev.price, bins=100, color="#4c78a8"); ax[0].set_xlabel("asking price ($), clean listings"); ax[0].set_ylabel("listings"); ax[0].xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
ax[1].hist(dev.y, bins=100, color="#f58518"); ax[1].set_xlabel("log of asking price"); ax[1].set_title("Same prices on a log scale")
from scipy.stats import skew
rep.fig(fig, "clean_price_hist", f"On a dollar scale the clean price leans right (skew {skew(dev.price):.2f}), with a long tail past {usd(dev.price.quantile(.95))}. On a log scale the skew is {skew(dev.y):.2f}, " + ("so a model that predicts log price weighs misses in proportion to the price." if abs(skew(dev.y)) < abs(skew(dev.price)) else "so the log scale does not even out the shape here."), "4. What the clean listings look like")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
r0 = raw.dropna(subset=["odometer", "year"]); r0 = r0.sample(min(30000, len(r0)), random_state=0)
ax[0].scatter(r0.year.clip(1900), np.log10(r0.odometer + 1), s=2, alpha=.2, color="#c0504d"); ax[0].set_title("Raw file"); ax[0].set_xlabel("model year (clipped at 1900)"); ax[0].set_ylabel("log10(odometer + 1)")
d0 = dev.dropna(subset=["odometer"]); d0 = d0.sample(min(30000, len(d0)), random_state=0)
ax[1].scatter(d0.year, np.log10(d0.odometer + 1), s=2, alpha=.2, color="#4c78a8"); ax[1].set_title("After cleaning"); ax[1].set_xlabel("model year")
rep.fig(fig, "odometer_before_after", f"After cleaning, the median odometer is {dev[dev.year >= 2018].odometer.median():,.0f} miles for 2018 and newer cars and {dev[dev.year <= 2005].odometer.median():,.0f} miles for 2005 and older.", "4. What the clean listings look like")

# %%
num = add_features(dev, vocab)[["age", "odometer", "cylinders_n", "cond_rank", "desc_len", "n_missing", "miles_per_year"]].assign(price=dev.price)
cm = num.corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.5, 6)); sns.heatmap(cm, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "rank correlation"})
pc_ = cm.price.drop("price").sort_values()
rep.fig(fig, "rank_correlations", f"Price is most linked to '{pc_.abs().idxmax()}' (rank correlation {pc_[pc_.abs().idxmax()]:+.2f}). Age and odometer overlap ({cm.loc['age','odometer']:+.2f}), so each tells the model part of the same story.", "4. What the clean listings look like")

# %%
from sklearn.feature_selection import mutual_info_regression
Xs = add_features(dev, vocab).sample(min(8000, len(dev)), random_state=1); ys = dev.y.loc[Xs.index]
enc = Xs.copy()
for cc in CATS: enc[cc] = enc[cc].astype("category").cat.codes
mi = pd.Series(mutual_info_regression(enc.fillna(-1), ys, discrete_features=[c in CATS for c in enc.columns], random_state=0), index=enc.columns).sort_values()
fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(mi.index, mi.values, color="#4c78a8"); ax.set_xlabel("mutual information with log price (0 = nothing shared)")
rep.fig(fig, "mutual_information", f"The strongest single signals are '{mi.index[-1]}' ({mi.iloc[-1]:.2f}) and '{mi.index[-2]}' ({mi.iloc[-2]:.2f}); the weakest is '{mi.index[0]}' ({mi.iloc[0]:.3f}). Mutual information catches curved links that rank correlation misses.", "4. What the clean listings look like")

# %%
opt = ["condition", "cylinders", "drive", "size", "type", "paint_color", "fuel", "transmission", "title_status"]
ratio = pd.Series({c: dev.loc[dev[c].isna(), "price"].median() / dev.loc[dev[c].notna(), "price"].median() for c in opt if dev[c].isna().sum() > 20 and dev[c].notna().sum() > 20}).dropna().sort_values()
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(ratio.index, (ratio.values - 1) * 100, color=["#c0504d" if v < 1 else "#4c78a8" for v in ratio.values]); ax.axvline(0, c="k", lw=1); ax.set_xlabel("median price when the field is blank, % above (+) or below (-) listings that filled it in")
rep.fig(fig, "blank_means_price", f"Leaving '{ratio.index[0]}' blank goes with a median price {100*(1-ratio.iloc[0]):.0f}% lower than filling it in; leaving '{ratio.index[-1]}' blank goes with {100*(ratio.iloc[-1]-1):+.0f}%. " + ("Blanks carry price information, so the model sees a missing-field count and native empty values." if max(abs(ratio - 1)) > .05 else "Blanks move price little, but the model still sees them.") + "", "4. What the clean listings look like")

# %% [markdown]
# ## What I take into notebook 02
# 1. The cleaned table (saved to `data/`) and a locked exam that starts at the cut date printed above.
# 2. Junk is a typing habit that touches price, mileage and year together. Notebook 02 also tests what happens if the junk stays in the training data.
# 3. Blanks, description length and repost groups are kept as information, and the same car never sits on both sides of a split.

# %%
print("figures so far:", rep.count())
