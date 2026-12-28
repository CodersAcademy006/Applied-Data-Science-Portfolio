# %% [markdown]
# # Diamonds, part 1: check the data, then explore it
#
# In part 0 I read the old project and looked at raw rows, and wrote down things that seemed off. Now I check each of those properly and then look for what drives the price.
#
# **The question.** What makes one diamond cost more than another, and how well can the details a buyer sees (weight, cut, colour, clarity, measurements) predict the price?
#
# **Who cares.** Anyone buying or reselling a diamond who wants to know if a price is fair and which details are actually worth paying for.
#
# **The data.** 53,940 round-cut diamonds with prices in US dollars. It's the classic `diamonds` table that ships with R's ggplot2. Real market data.
#
# **How this notebook works.** First check what's wrong with the table. Then say what I *expect* to find (my hypotheses) before looking, so I can't fool myself afterwards. Then test each one. Under every chart is a one-sentence takeaway that is calculated from the data, so the words can't drift away from the picture. When my first guess was wrong, I say so.
#
# **Words used here:** *correlation* is a number from -1 to 1 for how closely two columns move together (0 = unrelated, 1 = move in lockstep). A *p-value* comes from a statistical test; a tiny one (like 0.0001) means "this difference is very unlikely to be luck". *Log price* means I look at price in percent steps instead of dollar steps (explained where I use it).

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from reportkit import Report, stage
from data import load_raw, audit, clean, CUT, COLOR, CLARITY
from features import add_features

rep = Report(PROJ); SEED = 42
sns.set_palette("deep")
raw = load_raw()
print(raw.shape)
raw.head()

# %% [markdown]
# ## 1. Check what's wrong with the table
# **Why first:** if the data has problems, every chart and model after this inherits them. So I list the problems, count them, and decide what to do about each.

# %%
a = audit(raw)
pd.Series(a, name="count").to_frame()

# %%
issues = {k: v for k, v in a.items() if k not in ("rows", "missing cells")}
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(list(issues)[::-1], list(issues.values())[::-1], color="#c0504d")
for i, v in enumerate(list(issues.values())[::-1]): ax.text(v, i, f" {v}", va="center")
ax.set_xlabel("number of rows affected"); ax.set_title("Problems found in the raw table")
rep.fig(fig, "audit_scoreboard", f"Nothing is empty, but {a['exact duplicate rows']} rows are exact copies, {a['zero x/y/z']} rows have a size of zero and {a['y or z > 20 mm']} have an impossible size. Each needs a decision.", "1. Checking the data")

# %% [markdown]
# **What this tells me**
# * No empty cells. But in part 0 I saw zeros where a size should be, so some missing data is hiding as zeros and a simple empty-cell count can't see it.
# * A diamond can't be zero millimetres tall. Their carat and price look normal, so only the sizes are bad.
# * A stone 58.9 mm wide is not a 2 carat diamond. That looks like a decimal point in the wrong place.
# * Exact copies might be genuinely identical stones, or the same listing collected twice. If a copy lands in both the practice set and the quiz set, the model gets quizzed on something it already saw and the score looks better than it deserves. I can't prove they're mistakes, but removing 0.3% of rows costs almost nothing while keeping them could mislead. So I remove them.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a_, c in zip(ax, ["x", "y", "z"]):
    a_.scatter(raw.carat, raw[c], s=4, alpha=.25); a_.set_xlabel("weight (carat)"); a_.set_ylabel(f"{c} (mm)"); a_.set_title(f"{c} against weight")
    bad = raw[(raw[c] == 0) | (raw[c] > 20)]; a_.scatter(bad.carat, bad[c], s=40, facecolors="none", edgecolors="red")
n_bad = int(((raw[['x','y','z']]==0).any(axis=1) | (raw.y>20) | (raw.z>20)).sum())
rep.fig(fig, "dimension_outliers", f"Heavier stones are bigger, as expected, except for {n_bad} circled rows (zeros, plus y = {raw.y.max():.1f} mm and z = {raw.z.max():.1f} mm) that don't fit at all.", "1. Checking the data")

# %% [markdown]
# **Why this chart:** weight and size should rise together (a heavier stone is physically bigger). Plotting them is a quick way to catch rows that break the rule.
# And a second check. `depth` is supposed to equal 2 x height / (length + width). The file has a `depth` column and also x, y, z, so I can see if they agree.

# %%
calc = 100 * 2 * raw.z / (raw.x + raw.y)
ok = (raw.x > 0) & (raw.y > 0) & (raw.z > 0) & (raw.y < 20) & (raw.z < 20)
gap = (raw.depth - calc)[ok]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].scatter(calc[ok], raw.depth[ok], s=3, alpha=.2); ax[0].plot([45, 80], [45, 80], "r--", lw=1)
ax[0].set_xlabel("depth % worked out from x, y, z"); ax[0].set_ylabel("depth % written in the file")
ax[1].hist(gap.clip(-5, 5), bins=100); ax[1].set_xlabel("file value minus worked-out value (cut off at +/-5)")
rep.fig(fig, "depth_consistency", f"The depth in the file matches what x, y and z give for {100*(gap.abs()<=1).mean():.1f}% of the stones, so those columns agree with each other. {int((gap.abs()>1).sum())} stones disagree by more than a point, too few to matter.", "1. Checking the data")

# %% [markdown]
# **Why I care:** when a table agrees with itself like this, I can trust the measurements more. It's a free sanity check.
# One more: the top of the price range.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
sns.histplot(raw.price, bins=100, ax=ax[0]); ax[0].set_title("how many stones at each price")
vals, cnts = np.unique(raw.price, return_counts=True)
ax[1].plot(vals, cnts, lw=.6); ax[1].set_title("stones per exact price"); ax[1].set_xlabel("price"); ax[1].set_ylabel("rows")
top = raw.price.max(); ax[0].axvline(top, color="r", ls="--")
rep.fig(fig, "price_ceiling", f"Prices stop dead at ${top:,}, with {int((raw.price>18000).sum())} stones above $18,000. This is a slice of the market that ends at a price limit, so anything a model says above about $19k is a guess outside what the data shows.", "1. Checking the data")

# %% [markdown]
# ## 2. Cleaning, and why each rule
# I keep a log: each rule, the reason, and the number of rows it removed.
# * **Zero sizes**: removed, because a zero is not a real measurement.
# * **Sizes above 20 mm**: removed, because they're typos (a 2 carat stone is about 8 mm).
# * **Exact duplicates**: removed (keeping the first copy), to avoid the quiz-on-something-already-seen problem.

# %%
df, log = clean(raw)
pd.DataFrame(log, columns=["rule", "rows removed"]).assign(rows_left=lambda t: len(raw) - t["rows removed"].cumsum())

# %% [markdown]
# That removes 20 + 3 + 145 = 168 rows (0.3%). The duplicate count is 145 here (146 in the raw table) because one duplicate was already gone with the bad-size rows.
#
# **What I deliberately did NOT remove:** very expensive or very heavy stones. They're rare, but they're real, and they're exactly the ones a buyer worries about. Throwing them out would make my scores look nicer and my model less useful.

# %% [markdown]
# ## 3. One column at a time
# **Why:** before asking how columns relate, I need to know what each one looks like alone: its typical value, its spread, and anything odd.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a_, (c, col) in zip(ax, [("carat", "#4c72b0"), ("depth", "#55a868"), ("table", "#c44e52")]):
    sns.histplot(df[c], bins=80, ax=a_, color=col); a_.set_title(c)
rep.fig(fig, "numeric_distributions", f"Most stones are small and a few are huge (carat has a long tail to the right, median {df.carat.median():.2f}, max {df.carat.max():.2f}). Depth and table sit tightly around {df.depth.median():.1f} and {df.table.median():.0f}, so they hardly vary between stones.", "2. One column at a time")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
sns.histplot(df.price, bins=80, ax=ax[0]); ax[0].set_title("price in dollars")
sns.histplot(np.log(df.price), bins=80, ax=ax[1], color="C1"); ax[1].set_title("log of price (percent steps)")
rep.fig(fig, "price_log", f"Price in dollars is bunched at the cheap end with a long tail of expensive stones. On the log scale (where each step is a percent change) the shape is much more even, though it still has a few bumps that hint at different kinds of stone.", "2. One column at a time")

# %% [markdown]
# **Why I looked at log price:** diamonds cost $300 to $18,000. A $500 miss is a disaster on a $600 stone and nothing on a $15,000 one. Working in percent steps treats both fairly. I'll check below whether the data really behaves that way (hypothesis H5) before relying on it.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a_, (c, order) in zip(ax, [("cut", CUT), ("color", COLOR), ("clarity", CLARITY)]):
    vc = df[c].value_counts().reindex(order); a_.bar(order, vc.values, color=sns.color_palette("viridis", len(order))); a_.set_title(f"{c} (worst on the left, best on the right)")
    a_.tick_params(axis="x", rotation=45)
rep.fig(fig, "categorical_counts", f"Ideal is the most common cut ({100*(df.cut=='Ideal').mean():.0f}% of stones) and Fair plus Good together are only {100*df.cut.isin(['Fair','Good']).mean():.0f}%. The stock leans heavily towards good cuts, so the worst grades have fewer examples to learn from.", "2. One column at a time")

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
c = df.carat.round(2).value_counts().sort_index()
c = c[(c.index >= .2) & (c.index <= 2.1)]
ax.bar(c.index, c.values, width=.008, color=["#c0504d" if round(i * 100) % 10 == 0 or i == 1.01 else "#4c72b0" for i in c.index])
ax.set_xlabel("weight in carat (rounded to 0.01)"); ax.set_ylabel("number of stones"); ax.set_title("Weights pile up on round numbers")
rep.fig(fig, "carat_heaping", f"Weights are not smooth: {int(df.carat.round(2).eq(1.0).sum()):,} stones weigh exactly 1.00 ct but only {int(df.carat.round(2).eq(0.99).sum())} weigh 0.99. Cutters clearly aim for round weights.", "2. One column at a time")

# %% [markdown]
# **What I make of it.** In nature, rough stones don't come out at exactly 1.00 carat thousands of times. This is a human decision, and my guess is it follows how the market prices. I test that as H2 below.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(df.table.clip(50, 70), bins=60); ax[0].set_title("table % (cut off at 50 and 70)")
ax[1].hist(df.depth.clip(55, 70), bins=60, color="C2"); ax[1].set_title("depth % (cut off at 55 and 70)")
rep.fig(fig, "table_depth_spikes", f"{100*(df.table%1==0).mean():.0f}% of table values are whole numbers (most common: {df.table.mode()[0]:.0f}), so table was measured coarsely and can't carry fine detail.", "2. One column at a time")

# %% [markdown]
# ## 4. What I expect to find (written down BEFORE testing)
# **Why write this first:** if I explore until something looks interesting and only then explain it, I can convince myself of anything. Writing the guesses first makes the test honest. Each one gets a verdict afterwards, and some guesses may turn out wrong.
#
# * **H1.** A better cut costs more. (Every buying guide says so.)
# * **H2.** Round weights (0.5, 0.7, 0.9, 1.0, 1.5, 2.0 carat) carry a price premium on top of what the extra weight explains. My very first guess was a clean jump exactly between 0.99 and 1.00.
# * **H3.** Price grows in a regular multiplying way with weight (double the weight, price goes up by a fixed multiple), so a straight line fits on log scales.
# * **H4.** Once size is accounted for, better colour and clarity cost more.
# * **H5.** The spread of prices widens as prices get higher, so a model should work in percent steps (log price).

# %% [markdown]
# ## 5. Testing the expectations
# ### H1: does a better cut cost more? First, the simple look.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.boxplot(data=df, x="cut", y="price", order=CUT, ax=ax[0], showfliers=False)
means = df.groupby("cut", observed=True).price.mean().reindex(CUT)
ax[0].set_title("price by cut (worst to best)")
sns.barplot(x=CUT, y=df.groupby("cut", observed=True).carat.mean().reindex(CUT).values, ax=ax[1]); ax[1].set_title("average weight by cut")
rep.fig(fig, "cut_vs_price_naive", f"This looks backwards: the best cut (Ideal) is the cheapest on average at ${means['Ideal']:,.0f} and Fair costs ${means['Fair']:,.0f}. The right chart hints at why: Fair stones average {df[df.cut=='Fair'].carat.mean():.2f} carat versus {df[df.cut=='Ideal'].carat.mean():.2f} for Ideal.", "3. Testing the expectations")

# %% [markdown]
# **A hidden third factor.** Weight is quietly mixing things up. Big stones tend to be cut less carefully (a likely reason: the cutter would rather keep weight than shave it off for a better shape), so they land in the lower cut grades. Their price comes from their size, so cut and price look unrelated until weight is held fixed. To compare cut fairly, I have to compare stones of about the same weight.

# %%
band = df[(df.carat >= .9) & (df.carat <= 1.1)]
groups = pd.cut(df.carat, [0, .5, 1, 1.5, 3, 6]); gl = [str(x) for x in groups.cat.categories]
gm = df.groupby([groups, "cut"], observed=True).price.median().unstack().reindex(columns=CUT)
gpct = 100 * (gm["Ideal"] / gm["Fair"] - 1); gn = df.groupby(groups, observed=True).size()
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.boxplot(data=band, x="cut", y="price", order=CUT, ax=ax[0], showfliers=False); ax[0].set_title("price by cut, only 0.9 to 1.1 carat")
for q, row in gm.iterrows(): ax[1].plot(CUT, row.values, marker="o", label=str(q))
ax[1].set_title("typical price by cut, per weight group"); ax[1].legend(title="carat", fontsize=7); ax[1].set_yscale("log")
ax[2].bar(gl, gpct.values, color=["C2" if v > 0 else "C3" for v in gpct.values]); ax[2].axhline(0, color="k", lw=.7)
for i_, (v, n_) in enumerate(zip(gpct.values, gn.values)): ax[2].text(i_, v, f"{v:.0f}%\nn={n_:,}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
ax[2].set_title("Ideal vs Fair typical price, per weight group"); ax[2].set_xlabel("weight group (carat)")
bm = band.groupby("cut", observed=True).price.median().reindex(CUT)
h, p = stats.kruskal(*[g.price.values for _, g in band.groupby("cut", observed=True)])
m1 = smf.ols("np.log(price) ~ np.log(carat) + C(color) + C(clarity) + C(cut, Treatment('Fair'))", df).fit()
ideal_adj = 100 * (np.exp(m1.params["C(cut, Treatment('Fair'))[T.Ideal]"]) - 1)
pos = [g for g, v in zip(gl, gpct.values) if v > 0]
rep.fig(fig, "cut_vs_price_controlled", f"Compare stones of similar weight and the cut premium appears and it depends on size: Ideal beats Fair in the {', '.join(pos)} carat groups and loses in the other groups. In the 0.9-1.1 group typical price goes from ${bm['Fair']:,.0f} (Fair) to ${bm['Ideal']:,.0f} (Ideal), p-value {p:.0e}. Across all stones with weight, colour and clarity held fixed, Ideal costs about {ideal_adj:.0f}% more than Fair.", "3. Testing the expectations")
rep.result("H1: Ideal vs Fair price gap with weight, colour, clarity held fixed (%)", float(ideal_adj))

# %% [markdown]
# **H1 verdict: partly true, and the plain average gives the wrong answer.** Looking at raw averages says Ideal is the cheapest cut. A model that never saw weight would learn "Ideal means cheap", which is wrong. When I hold weight, colour and clarity fixed in one combined fit, Ideal does cost more than Fair (see the number above). The right-hand chart shows it varies with size: the cut premium is clear for mid-size stones (around 1 to 3 carat), flat for small stones (under 1 carat) and even reversed for the biggest (over 3 carat, where there are few stones, so I wouldn't read much into that). The accurate statement is "the cut premium depends on size", which also tells me cut will interact with size, so tree models should do better than a plain line here.
#
# ### H2: do round weights cost extra?
# **How I test it.** For each round weight I take stones within 0.12 carat either side. I compare stones just at or above the round weight with stones just below, while letting the model account for size, cut, colour and clarity. The result is "how many percent more does a stone cost once it reaches the round weight".

# %%
f = add_features(df); f["lp"] = np.log(f.price); f["lc"] = np.log(f.carat)
res = []
for thr in (0.5, 0.7, 0.9, 1.0, 1.5, 2.0):
    w = f[(f.carat >= thr - .12) & (f.carat <= thr + .12)].copy(); w["at_or_above"] = (w.carat >= thr - 1e-9).astype(int)
    m = smf.ols("lp ~ lc + C(cut)+C(color)+C(clarity)+at_or_above", w).fit(cov_type="HC1")
    b, se = m.params["at_or_above"], m.bse["at_or_above"]
    res.append((thr, 100 * (np.exp(b) - 1), 100 * (np.exp(b - 1.96 * se) - 1), 100 * (np.exp(b + 1.96 * se) - 1), len(w)))
r = pd.DataFrame(res, columns=["weight", "premium_pct", "lo", "hi", "n"])
g = df.assign(ppc=df.price / df.carat).groupby(df.carat.round(2)).ppc.median(); g = g[(g.index >= .6) & (g.index <= 1.6)]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].plot(g.index, g.values, marker=".", lw=.8); [ax[0].axvline(v, color="r", ls=":", alpha=.6) for v in (0.7, 0.9, 1.0, 1.5)]
ax[0].set_xlabel("carat"); ax[0].set_ylabel("typical price per carat ($)"); ax[0].set_title("price per carat goes up in steps")
ax[1].bar(r.weight.astype(str), r.premium_pct, yerr=[r.premium_pct - r.lo, r.hi - r.premium_pct], capsize=4, color="C1")
ax[1].set_xlabel("round weight (carat)"); ax[1].set_ylabel("extra price at or above it (%)"); ax[1].set_title("premium for reaching a round weight")
a98, a99, a100 = [df[df.carat.round(2) == v] for v in (.98, .99, 1.0)]
pp = lambda t: (t.price / t.carat).median()
rep.fig(fig, "round_weight_premium", f"Every round weight tested carries a premium after accounting for size and quality: about {r.premium_pct.iloc[0]:.0f}% at 0.5 ct, {r.premium_pct.iloc[3]:.0f}% at 1.0 ct and {r.premium_pct.iloc[5]:.0f}% at 2.0 ct. In the left chart the big jump near 1 carat happens between 0.98 and 0.99 (${pp(a98):,.0f} to ${pp(a99):,.0f} per carat) and the price at 1.00 is ${pp(a100):,.0f}. Only {len(a98)} and {len(a99)} stones sit at those two weights, so the exact spot is shaky.", "3. Testing the expectations")
rep.result("H2: premium at 1.0 ct (%)", float(r.premium_pct.iloc[3]))

# %% [markdown]
# **H2 verdict: mostly true, and my first guess was off.** The premium is real at every round weight I tested, and the error bars stay above zero. It is biggest at the smallest weight (0.5 ct) and gets smaller for heavier stones. My first idea was a clean jump from 0.99 to 1.00, and the chart disagrees. Looking at the left chart, the price per carat jumps a little *before* 1.00, between 0.98 and 0.99 (stones listed at 0.99 probably get sold as "about a carat"), and there is a second step around 0.9. With only a few dozen stones at 0.98 and 0.99 I can't pin the exact spot, so the safe statement is "round-ish weights cost more". Also note these thresholds sit close together (0.9 and 1.0), so the premiums overlap a bit and shouldn't be added up.
#
# **Why it matters for modelling:** a smooth model won't see these jumps by itself, so I'll give the model a flag for "at or just below a round weight". Then I can check in part 2 if the flag actually helps.
#
# ### H3: does price grow in a regular multiplying way with weight?

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hexbin(df.carat, df.price, gridsize=60, bins="log", cmap="viridis"); ax[0].set_title("price against weight"); ax[0].set_xlabel("carat")
ax[1].hexbin(np.log(df.carat), np.log(df.price), gridsize=60, bins="log", cmap="viridis"); ax[1].set_title("same, on log scales")
sl = stats.linregress(np.log(df.carat), np.log(df.price)); lc = np.linspace(np.log(df.carat.min()), np.log(df.carat.max()), 50)
ax[1].plot(lc, sl.intercept + sl.slope * lc, "r"); ax[1].set_xlabel("log of carat")
lin = stats.linregress(df.carat, df.price)
ax[2].bar(["plain scale", "log scales"], [100 * lin.rvalue**2, 100 * sl.rvalue**2], color=["C0", "C1"]); ax[2].set_ylim(0, 100); ax[2].set_title("% of price differences a straight line explains")
rep.fig(fig, "log_log_form", f"On plain scales the points fan out and curve. On log scales they hug a straight line, which alone explains {100*sl.rvalue**2:.0f}% of the price differences (versus {100*lin.rvalue**2:.0f}% on plain scales). The slope is {sl.slope:.2f}, so doubling the weight multiplies price by about {2**sl.slope:.1f}.", "3. Testing the expectations")
rep.result("H3: price multiplier when weight doubles", float(2**sl.slope)); rep.result("H3: share explained by weight alone on log scale (%)", float(100*sl.rvalue**2))

# %% [markdown]
# **H3 verdict: true.** One column (weight) already explains about 93% of the differences in log price. A slope above 1 is the economics: big stones are rarer, so the market charges more than proportionally for them. **Decision: the model will predict log price.** The reason is simple: the relationship is a straight line there, and percent errors are what matter for a buyer.
#
# ### H4: do colour and clarity matter once size is accounted for?
# **How I test it.** I fit the straight line from H3, then look at what's *left over* for each stone: is it cheaper or dearer than its weight alone predicts? If colour and clarity matter, the leftover should rise with grade.

# %%
d = df.assign(res=np.log(df.price) - (sl.intercept + sl.slope * np.log(df.carat)))
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for j, (c, order) in enumerate([("cut", CUT), ("color", COLOR), ("clarity", CLARITY)]):
    ax[0, j].bar(order, df.groupby(c, observed=True).price.mean().reindex(order).values, color="C0"); ax[0, j].set_title(f"average price by {c} (plain look)")
    sns.boxplot(data=d, x=c, y="res", order=order, ax=ax[1, j], showfliers=False, color="C1"); ax[1, j].axhline(0, color="k", lw=.7); ax[1, j].set_title(f"{c}: leftover once weight is accounted for")
    ax[0, j].tick_params(axis="x", rotation=45); ax[1, j].tick_params(axis="x", rotation=45)
cl = d.groupby("clarity", observed=True).res.median().reindex(CLARITY); co = d.groupby("color", observed=True).res.median().reindex(COLOR)
rep.fig(fig, "quality_premiums_adjusted", f"The plain averages mislead (the best colour, D, averages cheaper than the worst, J). Once weight is accounted for, the best clarity (IF) costs about {100*(np.exp(cl['IF']-cl['I1'])-1):.0f}% more than the worst (I1) and the best colour (D) about {100*(np.exp(co['D']-co['J'])-1):.0f}% more than the worst (J).", "3. Testing the expectations")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
p1 = df.assign(ppc=df.price / df.carat).pivot_table(index="clarity", columns="color", values="ppc", aggfunc="median", observed=True).reindex(index=CLARITY, columns=COLOR)
sns.heatmap(p1, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax[0], cbar=False); ax[0].set_title("typical price per carat: clarity by colour")
p2 = df.pivot_table(index="clarity", columns="color", values="price", aggfunc="size", observed=True).reindex(index=CLARITY, columns=COLOR)
sns.heatmap(p2, annot=True, fmt="d", cmap="Blues", ax=ax[1], cbar=False); ax[1].set_title("how many stones in each box")
rep.fig(fig, "clarity_color_heatmap", f"Price per carat climbs towards the best-grade corner (IF clarity and D colour: ${p1.loc['IF','D']:,.0f}) and drops to ${p1.loc['I1','J']:,.0f} for the worst corner (I1 and J). Some boxes have as few as {int(p2.min().min())} stones, so any model will be shakier there.", "3. Testing the expectations")

# %% [markdown]
# **H4 verdict: true.** Colour and clarity both carry a clear premium once size is accounted for, and they're hidden if you only look at plain averages (same trap as cut). Takeaway for modelling: weight comes first, quality grades add on top.
#
# ### H5: does the spread of prices grow with price?

# %%
q = pd.qcut(df.carat, 6, duplicates="drop")
gg = df.groupby(q, observed=True).price.agg(["mean", "std"]); gl = np.log(df.price).groupby(q, observed=True).std()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(range(len(gg)), gg["std"], marker="o"); ax[0].set_title("spread of price ($) in each weight group"); ax[0].set_xticks(range(len(gg))); ax[0].set_xlabel("weight group (light to heavy)")
ax[1].plot(range(len(gl)), gl.values, marker="o", color="C1"); ax[1].set_title("spread of log price in each weight group"); ax[1].set_xticks(range(len(gl))); ax[1].set_xlabel("weight group (light to heavy)")
rep.fig(fig, "spread_grows", f"Price spread in dollars grows {gg['std'].iloc[-1]/gg['std'].iloc[0]:.0f}x from the lightest to the heaviest group, while the spread in percent terms stays between {gl.min():.2f} and {gl.max():.2f}. So the data really does work in percent steps.", "3. Testing the expectations")

# %% [markdown]
# **H5 verdict: true.** A model trained on plain dollars would be dominated by expensive stones and would nearly ignore cheap ones. Working in log price gives every stone a fair say. That confirms the decision made in H3.

# %% [markdown]
# ## 6. How the columns relate to each other
# **Why:** models struggle when two inputs say the same thing. I want to know which columns are copies of each other, and which are nearly useless.

# %%
num = ["carat", "depth", "table", "x", "y", "z", "price"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
sns.heatmap(df[num].corr(method="pearson"), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[0], cbar=False); ax[0].set_title("correlation (straight-line)")
sns.heatmap(df[num].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[1], cbar=False); ax[1].set_title("correlation (rank-based, ignores curves)")
rep.fig(fig, "correlation_heatmaps", f"Weight, x, y and z are practically one signal (weight and x have correlation {df.carat.corr(df.x):.2f}). Depth and table have almost no straight-line link with price ({df.depth.corr(df.price):.2f} and {df.table.corr(df.price):.2f}).", "4. How columns relate")

# %%
f = add_features(df)
vol_corr = f[["carat", "volume"]].corr().iloc[0, 1]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.hexbin(f.volume, f.carat, gridsize=60, bins="log", cmap="viridis"); ax.set_xlabel("length x width x height (mm cubed)"); ax.set_ylabel("weight (carat)"); ax.set_title("weight is basically volume")
rep.fig(fig, "weight_is_volume", f"Weight and volume (length x width x height) have correlation {vol_corr:.3f}: nearly the same number. That makes sense physically (weight = volume x density) and means x, y, z add almost nothing once weight is in.", "4. How columns relate")

# %% [markdown]
# **Why it matters:** simple models like linear regression get confused when two inputs are near-copies (the coefficients become unstable). Tree models cope better. So for the linear baseline I'll use weight and not all of x, y, z at once.

# %%
fe = f[["carat", "depth", "table", "x", "y", "z", "cut_n", "color_n", "clarity_n"]]
mi = pd.Series(mutual_info_regression(fe.sample(15000, random_state=SEED), np.log(df.price.sample(15000, random_state=SEED)), random_state=SEED), index=fe.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(mi.index, mi.values, color="C2"); ax.set_title("how much each column narrows down the price")
rep.fig(fig, "mutual_information", f"Weight dominates (score {mi.max():.2f}); clarity ({mi['clarity_n']:.2f}) and colour ({mi['color_n']:.2f}) come next. Cut scores {mi['cut_n']:.3f}, among the lowest, which fits the hidden-third-factor story (cut looks unimportant until you account for weight).", "4. How columns relate")

# %% [markdown]
# **Why this chart:** correlation only sees straight-line links. This score ("mutual information") also catches curved links, so it's a second opinion on which columns carry information about price.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
pv = df.pivot_table(index="cut", columns="color", values="price", aggfunc="size", observed=True).reindex(index=CUT, columns=COLOR)
sns.heatmap(pv, annot=True, fmt="d", cmap="Blues", ax=ax[0], cbar=False); ax[0].set_title("number of stones: cut by colour")
pv2 = band.assign(ppc=band.price / band.carat).pivot_table(index="cut", columns="color", values="ppc", aggfunc="median", observed=True).reindex(index=CUT, columns=COLOR)
sns.heatmap(pv2, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax[1], cbar=False); ax[1].set_title("typical price per carat, 0.9 to 1.1 ct only")
cut_eff = 100 * (pv2.loc["Ideal", "G"] / pv2.loc["Fair", "G"] - 1); col_eff = 100 * (pv2.loc["Ideal", "D"] / pv2.loc["Ideal", "J"] - 1)
rep.fig(fig, "cut_color_interaction", f"For similar-weight stones, going from Fair to Ideal cut (colour G) changes price per carat by about {cut_eff:.0f}%, and going from colour J to D (Ideal cut) by about {col_eff:.0f}%. Both matter by similar amounts.", "4. How columns relate")

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a_, (c, order) in zip(ax, [("cut", CUT), ("color", COLOR), ("clarity", CLARITY)]):
    for lvl in order: sns.kdeplot(np.log(df[df[c] == lvl].carat), ax=a_, label=lvl, bw_adjust=1.2)
    a_.set_title(f"weight (log) by {c}"); a_.legend(fontsize=7)
rep.fig(fig, "carat_by_quality", f"Weight differs by grade for all three quality columns (average carat by colour: D {df[df.color=='D'].carat.mean():.2f} against J {df[df.color=='J'].carat.mean():.2f}). The hidden-third-factor problem applies to colour and clarity as well as cut.", "4. How columns relate")

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a_, v in zip(ax, ["table", "depth", "xy"]):
    if v == "xy": a_.scatter(df.x / df.y, np.log(df.price), s=2, alpha=.1); a_.set_xlim(.95, 1.05); a_.set_xlabel("x divided by y"); a_.set_ylabel("log price")
    else: a_.scatter(df[v], np.log(df.price), s=2, alpha=.1); a_.set_xlabel(v); a_.set_ylabel("log price")
rep.fig(fig, "minor_features_vs_price", f"Depth, table and the x/y ratio show only a faint link to price (rank correlation: depth {stats.spearmanr(df.depth, df.price)[0]:.2f}, table {stats.spearmanr(df.table, df.price)[0]:.2f}). They're not worthless, but weight, colour and clarity do the heavy lifting.", "4. How columns relate")

# %% [markdown]
# ## 7. What I carry into modelling, and why
# 1. **Clean as logged above** (168 rows). *Why: bad sizes and copies would teach the model wrong things or inflate its score.*
# 2. **Predict log price**, and report mistakes in dollars *and* in percent. *Why: H3 and H5 show the data works in percent steps, and a $500 miss means very different things on a $600 stone and a $15,000 stone.*
# 3. **Number the grades in their true order** (Fair to Ideal, J to D, I1 to IF). *Why: the grades have a real order, and the old alphabetical numbering scrambled it.*
# 4. **Keep weight as the anchor.** Give the model log weight plus a flag for round weights. *Why: H2 and H3.*
# 5. **Check cut separately before calling it unimportant.** *Why: H1 shows cut's effect is hidden by size, so a naive importance chart can be misleading.*
# 6. **Don't trust predictions above about $19,000.** *Why: the data stops there.*
#
# Next: `02_features_and_models.ipynb`.

# %%
rep.result("rows raw", len(raw)); rep.result("rows after cleaning", len(df))
print("figures so far:", rep.count())
