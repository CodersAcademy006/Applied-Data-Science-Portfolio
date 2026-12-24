# %% [markdown]
# # Online Retail II, part 1: clean the data, explore it, group the customers
#
# In part 0 I read raw rows and wrote down what looked odd. Now I turn each oddity into a counted rule, then look for patterns.
#
# **The question.** Which customers will buy again within 90 days? (Part 2 builds that model.) This notebook gets the data ready and answers the "what are these customers like?" questions first, because a model built on a table I do not understand is a guess.
#
# **How this notebook works**
# 1. **Audit and clean.** Every cleaning rule logs how many rows and how many pounds it removes. Nothing disappears silently.
# 2. **Hypotheses first.** I write my guesses with numbers *before* I chart anything, then test each one and say if I was right.
# 3. **Customer groups (RFM + clustering).** Split customers into a few named groups, each with a plain description and a suggested action.
# 4. **Cohorts.** Do customers who joined in the same month keep coming back?
# 5. **Customer lifetime value (CLV).** A simple estimate of how much a customer is worth over the next year, checked against what really happened.
#
# **Words I use**
# * **RFM**: three numbers per customer. **R**ecency = days since the last order. **F**requency = number of orders. **M**onetary = total money spent. Most shops can compute them from an order list.
# * **Clustering (KMeans)**: a method that puts similar customers into a chosen number of groups without being told what the groups are.
# * **Silhouette score**: a number from -1 to 1 for how cleanly the groups separate. Close to 1 means tight groups far from each other, around 0 means they blur into one another.
# * **Cohort**: all customers whose first order was in the same month.
# * **CLV (customer lifetime value)**: how much money a customer is expected to bring in over some period.
# * **Log scale**: each step on the axis multiplies the value (for example by 10). I use it when a few giant values would squash everything else.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from IPython.display import display, Markdown
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from reportkit import Report, stage
from data import load_raw, audit, clean, SMOKE, CLEAN, RETURNS, ANON, DATA_END
from features import invoices, rfm, build, cohorts, DEV_CUTOFFS
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report("/tmp/retail_smoke" if SMOKE else PROJ); SEED = 42
def verdict(tag, ok, text):
    display(Markdown(f"**{tag}: {'confirmed' if ok else 'not confirmed'}.** {text}"))
with stage("load", 600): raw = load_raw()
print(raw.shape)

# %% [markdown]
# ## 1. Audit: what is wrong with the table?
# **Why first:** every chart and model afterwards inherits the problems. So I count them all in one place.

# %%
a = audit(raw)
pd.Series(a, name="rows").to_frame()

# %%
issues = {k: v for k, v in a.items() if k != "rows"}
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.barh(list(issues)[::-1], list(issues.values())[::-1], color="#c0504d")
for i, v in enumerate(list(issues.values())[::-1]): ax.text(v, i, f" {v:,}", va="center")
ax.set_xlabel("rows affected (a row can have several problems)"); ax.set_title("Problems found in the raw table")
worst = max(issues, key=issues.get)
rep.fig(fig, "audit_scoreboard", f"Out of {a['rows']:,} rows the biggest issue is '{worst}' with {issues[worst]:,} rows ({100*issues[worst]/a['rows']:.1f}%). Cancellation lines number {a['cancellation lines (invoice starts with C)']:,} and exact duplicates {a['exact duplicate lines']:,}. Every one of these needs a decision.", "1. Auditing and cleaning")

# %% [markdown]
# ## 2. Clean it, one logged rule at a time
# **Why this design:** each rule says what it removes and how many pounds go with it, so a reader can disagree with a single rule without redoing the whole job. The three outputs are:
# * `sales`: real product purchases by known customers. This is what the model studies.
# * `returns`: cancellation lines of known customers. I keep them to count returns per customer.
# * `anon`: purchases with no Customer ID. I keep them only to say how much money they carry.

# %%
with stage("clean", 900): sales, ret, anon, log = clean(raw)
sales.to_parquet(CLEAN); ret.to_parquet(RETURNS); anon.to_parquet(ANON)
lg = pd.DataFrame(log, columns=["rule", "rows removed", "pounds removed"])
lg["% of raw rows"] = 100 * lg["rows removed"] / len(raw)
print(f"raw {len(raw):,} rows -> sales {len(sales):,} rows, {sales.cust.nunique():,} customers, {sales.invoice.nunique():,} invoices")
lg.round(2)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
names = [r.replace(" (", "\n(") for r in lg.rule]
ax[0].barh(names[::-1], lg["rows removed"][::-1], color="#c0504d"); ax[0].set_xlabel("rows removed")
ax[1].barh(names[::-1], lg["pounds removed"][::-1], color="#4c78a8"); ax[1].set_xlabel("pounds removed (negative = refunds)")
for i, v in enumerate(lg["rows removed"][::-1]): ax[0].text(v, i, f" {v:,}", va="center", fontsize=8)
big = lg.loc[lg["rows removed"].idxmax()]
guest_share = 100 * anon.revenue.sum() / (sales.revenue.sum() + anon.revenue.sum())
guest_rows = 100 * a["no Customer ID"] / a["rows"]
rep.fig(fig, "cleaning_log", f"The rule that removes most rows is '{big.rule}' ({int(big['rows removed']):,} rows). Rows without a Customer ID are {guest_rows:.1f}% of the file and carry {guest_share:.1f}% of positive sales money, so the study covers registered customers only.", "1. Auditing and cleaning")
rep.result("raw rows", len(raw)); rep.result("sales rows after cleaning", len(sales)); rep.result("customers with sales", int(sales.cust.nunique()))
rep.result("guest rows (no Customer ID) % of raw rows", round(guest_rows, 2)); rep.result("guest revenue % of positive sales money", round(guest_share, 2))

# %% [markdown]
# **Note 1.1.** Two rules are judgement calls. (a) Dropping the second copy of any invoice found in both sheets: I trust the earlier sheet because it was exported first. (b) Dropping cancellations from `sales`: they carry negative money and no link to the original order, so subtracting them from the right customer and month is not possible. I count them per customer instead (feature `return_lines` in part 2).
#
# **Note 1.2.** Rows with no Customer ID are the biggest group removed. I do not guess an identity for them. The share is stored in `results.json` and shown on the final report.

# %% [markdown]
# ## 3. Hypotheses, written before the charts
# **Why write them down:** if I look at a chart first, I will convince myself I always expected what I saw. Writing a number first means the data can prove me wrong. Each one gets a verdict below.
#
# * **H1 Seasonality.** The busiest full month by revenue is November in both years.
# * **H2 A few customers carry the shop.** The top 20% of customers by spend bring at least 70% of revenue.
# * **H3 Many buy once.** Between 20% and 40% of customers placed exactly one order.
# * **H4 Overseas orders are bigger.** The typical invoice from non-UK customers is worth more than a UK one.
# * **H5 Working hours.** Orders come on weekdays around midday, and there are no orders on Saturday.
# * **H6 A long tail in order value.** The average invoice is at least 1.5 times the median invoice.
# * **H7 Bigger baskets, bigger bills.** Items per invoice and invoice value move together (rank correlation above 0.6).
# * **H8 Returns grow with spend, the return rate does not.** Big spenders have more return lines, yet the share of lines returned stays within a few points across spend groups.
# * **H9 Recent buyers come back.** A customer who ordered in the last 30 days is at least 3 times as likely to order in the next 90 days as one who has been quiet for 180 days or more.
# * **H10 A few products carry sales.** The top 10% of products give at least 50% of revenue.
# * **H11 Most active customers in a month are returning ones.** Above 60% of customers active in a typical month are not new.

# %% [markdown]
# ### H1: seasonality

# %%
inv = invoices(sales)
inv["month"] = inv.date.dt.to_period("M")
m = inv.groupby("month").agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"), customers=("cust", "nunique"))
full = m.index[m.index < pd.Period("2011-12")]          # December 2011 stops on the 9th
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a_, c, t in zip(ax, ["revenue", "orders", "customers"], ["revenue (pounds)", "orders", "active customers"]):
    a_.plot(m.index.astype(str), m[c], marker="o"); a_.set_title(t); plt.setp(a_.get_xticklabels(), rotation=70, ha="right", fontsize=7)
    a_.axvspan(len(m) - 1.5, len(m) - .5, color="grey", alpha=.2)
tops = {y: m.loc[full][m.loc[full].index.year == y].revenue.idxmax() for y in (2010, 2011)}
rep.fig(fig, "monthly_trend", f"Revenue is highest in {tops[2010]} (2010) and {tops[2011]} (2011), and lowest in {m.loc[full].revenue.idxmin()}. The best full month brings {m.loc[full].revenue.max()/m.loc[full].revenue.median():.1f} times the median month. Grey marks December 2011, which stops on the 9th and is incomplete.", "2. Exploring (hypotheses first)")
verdict("H1", all(p.month == 11 for p in tops.values()), f"Top months were {tops[2010]} and {tops[2011]}. Part 2 therefore scores every model at each of 16 monthly cutoffs and never trusts a single season.")

# %% [markdown]
# ### H2: how concentrated is the money?

# %%
cust_rev = sales.groupby("cust").revenue.sum().sort_values(ascending=False)
cum = cust_rev.cumsum() / cust_rev.sum()
share20 = float(cum.iloc[int(0.2 * len(cum)) - 1])
share1 = float(cum.iloc[max(int(0.01 * len(cum)), 1) - 1])
x = np.arange(1, len(cum) + 1) / len(cum)
fig, ax = plt.subplots(figsize=(6, 4.4))
ax.plot(x * 100, cum * 100); ax.plot([0, 100], [0, 100], "--", color="grey", lw=1)
ax.axvline(20, color="C3", lw=1); ax.axhline(share20 * 100, color="C3", lw=1)
ax.set_xlabel("% of customers, biggest spender first"); ax.set_ylabel("% of all revenue"); ax.set_title("How concentrated is the money?")
rep.fig(fig, "revenue_concentration", f"The top 20% of customers bring {100*share20:.0f}% of revenue and the top 1% alone bring {100*share1:.0f}%. The dashed line is what it would look like if everyone spent the same.", "2. Exploring (hypotheses first)")
verdict("H2", share20 >= .7, f"Top 20% share is {100*share20:.1f}% against my guess of at least 70%. Practical meaning: losing a few top customers hurts far more than losing many small ones, so the segment plan below treats them separately.")

# %% [markdown]
# ### H3: how many buy once?

# %%
n_ord = inv.groupby("cust").invoice.nunique()
once = float((n_ord == 1).mean())
fig, ax = plt.subplots(figsize=(8, 3.8))
vc = n_ord.clip(upper=15).value_counts().sort_index()
ax.bar(vc.index, vc.values, color="#4c78a8"); ax.set_xlabel("orders placed (15 means 15 or more)"); ax.set_ylabel("customers"); ax.set_title("Orders per customer over the whole file")
rep.fig(fig, "orders_per_customer", f"{100*once:.1f}% of customers placed exactly one order. The typical customer placed {n_ord.median():.0f} orders; the most active placed {int(n_ord.max())}.", "2. Exploring (hypotheses first)")
verdict("H3", .2 <= once <= .4, f"{100*once:.1f}% bought once against my guess of 20 to 40%. Note that customers who joined near the end have had little time to come back, so this figure overstates the true one-time share.")

# %% [markdown]
# ### H4: UK against overseas

# %%
inv["uk"] = inv.country == "United Kingdom"
c_rev = sales.groupby("country").revenue.sum().sort_values(ascending=False)
uk_share = float(c_rev.get("United Kingdom", 0) / c_rev.sum())
med_uk, med_ov = inv[inv.uk].revenue.median(), inv[~inv.uk].revenue.median()
u = stats.mannwhitneyu(inv[~inv.uk].revenue, inv[inv.uk].revenue, alternative="greater") if (~inv.uk).any() else None
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
c_rev.head(10)[::-1].plot.barh(ax=ax[0], color="#4c78a8"); ax[0].set_xscale("log"); ax[0].set_xlabel("revenue in pounds (log scale)"); ax[0].set_title("Top 10 countries")
sns.boxplot(data=inv.assign(who=np.where(inv.uk, "UK", "Overseas")), x="who", y="revenue", ax=ax[1], showfliers=False); ax[1].set_ylabel("invoice value (pounds)"); ax[1].set_xlabel(""); ax[1].set_title("Invoice value (outliers hidden)")
rep.fig(fig, "country_split", f"The UK is {100*uk_share:.0f}% of revenue. The middle invoice is {med_uk:,.0f} pounds for UK customers and {med_ov:,.0f} pounds for overseas customers.", "2. Exploring (hypotheses first)")
verdict("H4", med_ov > med_uk, f"Overseas median invoice {med_ov:,.0f} vs UK {med_uk:,.0f}" + (f" (Mann-Whitney p = {u.pvalue:.2g}; a small p means a gap this large is unlikely to be luck)." if u else "."))

# %% [markdown]
# ### H5: when do orders arrive?

# %%
inv["dow"], inv["hour"] = inv.date.dt.dayofweek, inv.date.dt.hour
hm = inv.groupby(["dow", "hour"]).invoice.nunique().unstack(fill_value=0).reindex(range(7), fill_value=0)
hm.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plt.subplots(figsize=(10, 3.6)); sns.heatmap(hm, cmap="Blues", ax=ax, cbar_kws={"label": "orders"}); ax.set_xlabel("hour of day"); ax.set_ylabel("")
peak_h = int(hm.sum().idxmax()); sat = int(hm.loc["Sat"].sum()); sun = int(hm.loc["Sun"].sum())
rep.fig(fig, "weekday_hour", f"Orders peak around {peak_h}:00. Saturday has {sat} orders and Sunday {sun}, against {int(hm.loc['Thu'].sum()):,} on Thursday.", "2. Exploring (hypotheses first)")
verdict("H5", sat == 0 and 10 <= peak_h <= 14, f"Peak hour {peak_h}:00, Saturday orders = {sat}. Part 2 therefore measures time in calendar days and needs no weekday feature.")

# %% [markdown]
# ### H6 and H7: order value and basket size

# %%
inv["n_items"] = inv.qty
mean_v, med_v = inv.revenue.mean(), inv.revenue.median()
rho = stats.spearmanr(inv.n_items, inv.revenue)[0]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].hist(np.log10(inv.revenue), bins=60); ax[0].axvline(np.log10(med_v), color="C3", label=f"median {med_v:,.0f}"); ax[0].axvline(np.log10(mean_v), color="C2", label=f"mean {mean_v:,.0f}")
ax[0].set_xlabel("invoice value, log10 pounds (2 = 100, 3 = 1,000)"); ax[0].legend(); ax[0].set_title("Invoice value")
ax[1].hexbin(np.log10(inv.n_items), np.log10(inv.revenue), gridsize=40, bins="log", cmap="viridis"); ax[1].set_xlabel("items per invoice, log10"); ax[1].set_ylabel("invoice value, log10 pounds"); ax[1].set_title("Basket size and bill")
rep.fig(fig, "invoice_value_and_basket", f"The average invoice is {mean_v:,.0f} pounds and the middle one is {med_v:,.0f}, a ratio of {mean_v/med_v:.2f}. Items per invoice and value have a rank correlation of {rho:.2f}.", "2. Exploring (hypotheses first)")
verdict("H6", mean_v / med_v >= 1.5, f"Mean/median = {mean_v/med_v:.2f}. " + ("A few huge orders pull the mean up, so I report medians when describing a typical order." if mean_v > med_v else ""))
verdict("H7", rho > .6, f"Rank correlation {rho:.2f}. (Rank correlation asks only whether bigger baskets tend to come with bigger bills, whatever the shape of the link.)")

# %% [markdown]
# ### H8: returns

# %%
bought = sales.groupby("cust").size(); returned = ret.groupby("cust").size().reindex(bought.index).fillna(0)
spend = sales.groupby("cust").revenue.sum()
rt = pd.DataFrame({"spend": spend, "bought": bought, "returned": returned})
rt["grp"] = pd.qcut(rt.spend.rank(method="first"), 5, labels=["lowest 20%", "2nd", "3rd", "4th", "top 20%"])
g = rt.groupby("grp").agg(ret_lines=("returned", "mean"), rate=("returned", "sum"), bought=("bought", "sum"))
g["rate"] = 100 * g.rate / g.bought
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
g.ret_lines.plot.bar(ax=ax[0], color="#c0504d", rot=0); ax[0].set_ylabel("return lines per customer"); ax[0].set_xlabel("spend group")
g.rate.plot.bar(ax=ax[1], color="#4c78a8", rot=0); ax[1].set_ylabel("% of bought lines that came back"); ax[1].set_xlabel("spend group")
rep.fig(fig, "returns_by_spend", f"Return lines per customer rise from {g.ret_lines.iloc[0]:.2f} in the lowest spend group to {g.ret_lines.iloc[-1]:.2f} in the top group, while the share of lines returned runs from {g.rate.min():.1f}% to {g.rate.max():.1f}%.", "2. Exploring (hypotheses first)")
verdict("H8", g.ret_lines.iloc[-1] > g.ret_lines.iloc[0] and (g.rate.max() - g.rate.min()) < 5, f"Return rate spread is {g.rate.max()-g.rate.min():.1f} points. Count of returns is a feature in part 2, with that spend link in mind.")

# %% [markdown]
# ### H9: do recent buyers come back? (a first look at the model's target)
# **Why this matters:** this is exactly the thing the model will predict. Here I check it with plain bins. I use an early cutoff (9 Jan 2011), well before the 2011-09-09 final exam date, so nothing here touches the exam.

# %%
cut_eda = DEV_CUTOFFS[10]
d = build(sales, ret, cut_eda)
d["rb"] = pd.cut(d.recency, [-1, 30, 60, 90, 180, 10_000], labels=["0-30", "31-60", "61-90", "91-180", "180+"])
d["fb"] = pd.cut(d.frequency, [0, 1, 2, 4, 8, 10_000], labels=["1", "2", "3-4", "5-8", "9+"])
sr = d.groupby("rb").y.agg(["mean", "size"]).dropna()
fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(sr.index.astype(str), sr["mean"] * 100, color="#4c78a8")
for i, (mm, nn) in enumerate(zip(sr["mean"], sr["size"])): ax.text(i, mm * 100, f"{mm*100:.0f}%\nn={nn}", ha="center", va="bottom", fontsize=8)
ax.set_xlabel(f"days since last order, as of {cut_eda.date()}"); ax.set_ylabel("% who ordered in the next 90 days"); ax.set_ylim(0, max(sr['mean'] * 100) * 1.25)
r_hi = float(sr["mean"].iloc[0]); r_lo = float(sr["mean"].iloc[-1])
ratio = r_hi / max(r_lo, .01)
rep.fig(fig, "reorder_by_recency", f"Of customers last seen {sr.index[0]} days ago, {100*r_hi:.0f}% ordered again within 90 days, against {100*r_lo:.0f}% of those last seen {sr.index[-1]} days ago. That is a {ratio:.1f} times gap.", "2. Exploring (hypotheses first)")
verdict("H9", ratio >= 3, f"The gap is {ratio:.1f} times against my guess of at least 3. Recency is the strongest simple signal, which is why part 2 uses 'bought recently' as the baseline a model must beat.")

# %%
sf = d.groupby("fb").y.agg(["mean", "size"]).dropna()
fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(sf.index.astype(str), sf["mean"] * 100, color="#59a14f")
for i, (mm, nn) in enumerate(zip(sf["mean"], sf["size"])): ax.text(i, mm * 100, f"{mm*100:.0f}%\nn={nn}", ha="center", va="bottom", fontsize=8)
ax.set_xlabel("orders placed so far"); ax.set_ylabel("% who ordered in the next 90 days"); ax.set_ylim(0, max(sf['mean'] * 100) * 1.25)
rep.fig(fig, "reorder_by_frequency", f"Customers with {sf.index[-1]} past orders reorder {100*sf['mean'].iloc[-1]:.0f}% of the time, one-order customers {100*sf['mean'].iloc[0]:.0f}%. More history means more likely to return.", "2. Exploring (hypotheses first)")

# %% [markdown]
# ### H10: products

# %%
prod = sales.groupby("stock").agg(revenue=("revenue", "sum"), desc=("desc", lambda s: s.mode().iat[0] if len(s.mode()) else ""))
prod = prod.sort_values("revenue", ascending=False)
pc = prod.revenue.cumsum() / prod.revenue.sum(); top10 = float(pc.iloc[max(int(.1 * len(pc)), 1) - 1])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
prod.head(12)[::-1].set_index("desc").revenue.plot.barh(ax=ax[0], color="#4c78a8"); ax[0].set_xlabel("revenue in pounds"); ax[0].set_ylabel(""); ax[0].tick_params(axis="y", labelsize=7); ax[0].set_title("Top 12 products")
ax[1].plot(np.arange(1, len(pc) + 1) / len(pc) * 100, pc * 100); ax[1].set_xlabel("% of products, best seller first"); ax[1].set_ylabel("% of revenue"); ax[1].set_title("Product concentration")
rep.fig(fig, "product_concentration", f"The top 10% of {len(prod):,} products give {100*top10:.0f}% of revenue. The best seller is '{prod.desc.iloc[0]}'.", "2. Exploring (hypotheses first)")
verdict("H10", top10 >= .5, f"Top 10% share {100*top10:.1f}%. The catalogue is a long tail, so I do not use individual products as model features (too sparse); I use counts such as number of distinct products instead.")

# %% [markdown]
# ### H11: new against returning customers

# %%
inv["first_month"] = inv.groupby("cust").month.transform("min")
nr = inv.assign(new=inv.month == inv.first_month).groupby(["month", "cust"]).new.max().reset_index().groupby("month").new.agg(["sum", "size"])
nr["returning"] = nr["size"] - nr["sum"]; nr = nr.rename(columns={"sum": "new"})
share_ret = (nr.returning / nr["size"]).iloc[1:]       # the first month has no past
fig, ax = plt.subplots(figsize=(11, 3.8)); nr[["returning", "new"]].plot.bar(stacked=True, ax=ax, color=["#4c78a8", "#f58518"], width=.85)
ax.set_ylabel("active customers"); ax.set_xlabel("month"); ax.set_title("Active customers: returning against new")
rep.fig(fig, "new_vs_returning", f"In a typical month {100*share_ret.median():.0f}% of active customers have ordered before (range {100*share_ret.min():.0f}% to {100*share_ret.max():.0f}%). The first bar is all new because the file starts there, so it is not a real value.", "2. Exploring (hypotheses first)")
verdict("H11", share_ret.median() > .6, f"Median returning share {100*share_ret.median():.0f}%. The first month's customers include people who shopped here long before the file began, so early months overstate how many are 'new'.")

# %% [markdown]
# ## 4. Group the customers: RFM and clustering
# **The idea in one sentence:** describe each customer with three numbers (how recently, how often, how much) and let a clustering method group similar customers, then read the groups and name them.
#
# **Why RFM and not every column:** these three numbers can be computed by any shop from an order list, they separate "active big spender" from "gone small spender" well, and the result is easy to explain to someone who runs the business.
#
# I describe customers as of 10 Dec 2011 (the day after the file ends). This describes the past and predicts nothing, so using all the data here is fine.

# %%
snap = pd.Timestamp("2011-12-10")
R = rfm(sales, snap)
cols = ["recency", "frequency", "monetary"]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a_, c, lab in zip(ax, cols, ["days since last order", "number of orders", "total spend (pounds)"]):
    a_.hist(R[c], bins=60); a_.set_xlabel(lab); a_.set_ylabel("customers"); a_.ticklabel_format(axis="x", style="plain"); plt.setp(a_.get_xticklabels(), rotation=30, ha="right")
rep.fig(fig, "rfm_raw_distributions", f"The raw RFM numbers are lopsided: {100*(R.frequency<=3).mean():.0f}% of customers have 3 orders or fewer while the busiest has {int(R.frequency.max())}, and total spend runs up to {R.monetary.max():,.0f} pounds with a median of {R.monetary.median():,.0f}.", "3. Customer groups (RFM + clustering)")

# %% [markdown]
# **Why the log step.** Clustering works on distances. With raw numbers, a customer who spent 100,000 pounds would sit so far away that the method wastes a group on that single customer. I take log(1 + value) so that the gap between 10 and 100 pounds counts the same as the gap between 1,000 and 10,000, then put the three columns on the same scale (subtract the mean, divide by the spread).

# %%
def zscore(r):
    return StandardScaler().fit_transform(np.log1p(r[cols].clip(lower=0)))
Z = zscore(R)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a_, i, lab in zip(ax, range(3), cols):
    a_.hist(Z[:, i], bins=50, color="C2"); a_.set_xlabel(f"{lab}, after log and rescale")
rep.fig(fig, "rfm_log_distributions", f"After the log step the three columns are far more even: skew drops from {R.monetary.skew():.1f} to {pd.Series(Z[:,2]).skew():.1f} for spend, so no single customer can dominate the grouping.", "3. Customer groups (RFM + clustering)")

# %% [markdown]
# ### How many groups?
# I need a number of groups `k` before KMeans can run. Two checks:
# 1. **Silhouette score** (defined above) for k = 2 to 8: higher means cleaner groups.
# 2. **Business sense.** A marketing team can run about 4 to 6 different plays. Two groups ("active" against "gone") are too coarse to act on, and ten groups cannot each get their own message.
#
# So I choose the best silhouette **among 4 to 6 groups**, and report what k = 2 would have given so the choice is visible.

# %%
ks = list(range(2, 9)); sil, inertia = {}, {}
with stage("kmeans scan", 600):
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
        inertia[k] = km.inertia_
        sil[k] = silhouette_score(Z, km.labels_, sample_size=min(6000, len(Z)), random_state=SEED)
cand = {k: v for k, v in sil.items() if 4 <= k <= 6}
K = max(cand, key=cand.get); k_math = max(sil, key=sil.get)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(ks, [sil[k] for k in ks], marker="o"); ax[0].axvspan(3.5, 6.5, color="green", alpha=.1); ax[0].scatter([K], [sil[K]], s=120, color="C3", zorder=3)
ax[0].set_xlabel("number of groups k"); ax[0].set_ylabel("silhouette score"); ax[0].set_title("Cleanliness of groups (green = usable range)")
ax[1].plot(ks, [inertia[k] for k in ks], marker="o", color="C1"); ax[1].set_xlabel("number of groups k"); ax[1].set_ylabel("within-group spread (inertia)"); ax[1].set_title("Spread inside groups, lower is tighter")
rep.fig(fig, "choose_k", (f"The silhouette is highest at k = {k_math} ({sil[k_math]:.2f}) but that is too coarse to act on. Within 4 to 6 groups, k = {K} scores best ({sil[K]:.2f}). " if k_math != K else f"The silhouette is highest at k = {K} ({sil[K]:.2f}), which is also inside the 4 to 6 range I can act on. ") + "The spread inside groups always falls as k grows, so it cannot choose k alone.", "3. Customer groups (RFM + clustering)")
rep.result("clusters chosen (k)", K); rep.result("silhouette at chosen k", round(float(sil[K]), 3))

# %%
km = KMeans(K, n_init=10, random_state=SEED).fit(Z); R["cluster"] = km.labels_
# are the groups stable? refit with other random starts and compare labelings (1 = identical grouping)
ari = [adjusted_rand_score(km.labels_, KMeans(K, n_init=1, random_state=s).fit(Z).labels_) for s in range(5)]
print(f"k = {K}; agreement with 5 other random starts (adjusted Rand index): mean {np.mean(ari):.2f}, worst {np.min(ari):.2f}")
rep.result("cluster stability (mean ARI over 5 restarts)", round(float(np.mean(ari)), 3))

# %% [markdown]
# **Reading the stability number.** The adjusted Rand index compares two groupings of the same customers: 1 means identical, 0 means no better than random. If a different random start gave very different groups, the groups would be an accident of the starting point. I report the mean and the worst of five restarts.
#
# ### Name the groups
# I name each group by comparing its median recency, frequency and spend with the overall medians, then write what it means and what the shop could do. The naming is a rule on the numbers, so it re-runs on any data, and I read the result for sense afterwards.

# %%
med = R[cols].median()
prof = R.groupby("cluster")[cols].median().join(R.groupby("cluster").size().rename("customers"))
tot_rev = R.monetary.sum()
prof["revenue_share"] = R.groupby("cluster").monetary.sum() / tot_rev
BASE = {"Champions": ("buy often, spend the most, bought recently", "Keep them close: early access to new lines, a named contact, never discount what they already pay full price for."),
        "Loyal regulars": ("buy often and recently but spend a moderate amount", "Grow the basket: bundle offers and volume-price tiers to move them toward the top group."),
        "Recent newcomers": ("ordered recently but only a few times so far", "Make the second order easy: a short welcome follow-up within weeks, because early repeat is the biggest predictor of staying."),
        "At risk": ("used to order often or spend a lot but have gone quiet", "Win them back before they are lost: personal note or a limited offer that references what they bought before."),
        "Lapsed or one-off": ("ordered rarely and not for a long time", "Low-cost only: one automated reactivation email, then leave them alone and do not spend sales time here.")}
def base_name(row):
    late, often, big = row.recency > med.recency, row.frequency > med.frequency, row.monetary > med.monetary
    if not late: return "Champions" if (often and big) else ("Loyal regulars" if often else "Recent newcomers")
    return "At risk" if (often or big) else "Lapsed or one-off"
prof["base"] = prof.apply(base_name, axis=1)
prof = prof.sort_values("monetary", ascending=False)
names = {}
for b, grp in prof.groupby("base"):
    for i, idx in enumerate(grp.index):
        names[idx] = b if len(grp) == 1 else f"{b} {'ABCDEF'[i]}"       # same plain name twice -> letter suffix, biggest spender first
prof["segment"] = prof.index.map(names)
R["segment"] = R.cluster.map(names)
prof["what they are"] = prof.base.map(lambda b: BASE[b][0]); prof["action"] = prof.base.map(lambda b: BASE[b][1])
print("overall medians: recency", med.recency, "days, orders", med.frequency, ", spend", round(med.monetary))
prof[["segment", "customers", "revenue_share", "recency", "frequency", "monetary", "what they are", "action"]].round(2).reset_index(drop=True)

# %%
order = list(prof.segment)
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(order)); w = .4
ax.bar(x - w/2, [100 * prof.set_index("segment").customers[s] / len(R) for s in order], w, label="share of customers")
ax.bar(x + w/2, [100 * prof.set_index("segment").revenue_share[s] for s in order], w, label="share of revenue", color="C3")
ax.set_xticks(x); ax.set_xticklabels(order, rotation=25, ha="right"); ax.set_ylabel("%"); ax.legend(); ax.set_title("Who the groups are, and what they bring")
t = prof.iloc[0]
rep.fig(fig, "segment_sizes_revenue", f"'{t.segment}' is {100*t.customers/len(R):.0f}% of customers and {100*t.revenue_share:.0f}% of revenue. The group with the most customers is '{prof.loc[prof.customers.idxmax(), 'segment']}' at {100*prof.customers.max()/len(R):.0f}%.", "3. Customer groups (RFM + clustering)")

# %%
pn = prof.set_index("segment")[cols].loc[order]
norm = (pn - pn.min()) / (pn.max() - pn.min() + 1e-9)
fig, ax = plt.subplots(figsize=(7, 3.8)); sns.heatmap(norm, annot=pn.round(0), fmt=".0f", cmap="Blues", cbar=False, ax=ax); ax.set_ylabel(""); ax.set_title("Median recency (days), orders, spend (pounds); shade = relative level")
rep.fig(fig, "segment_profile", f"Read across a row: '{order[0]}' has a median of {pn.loc[order[0],'frequency']:.0f} orders and {pn.loc[order[0],'monetary']:,.0f} pounds with the last one {pn.loc[order[0],'recency']:.0f} days ago; '{order[-1]}' has {pn.loc[order[-1],'frequency']:.0f} orders and {pn.loc[order[-1],'monetary']:,.0f} pounds, last seen {pn.loc[order[-1],'recency']:.0f} days ago.", "3. Customer groups (RFM + clustering)")

# %%
pca = PCA(2, random_state=SEED).fit(Z); P = pca.transform(Z)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for s in order: ax[0].scatter(P[R.segment == s, 0], P[R.segment == s, 1], s=5, alpha=.5, label=s)
ax[0].set_xlabel("combined axis 1"); ax[0].set_ylabel("combined axis 2"); ax[0].legend(markerscale=3, fontsize=7); ax[0].set_title("The three RFM numbers flattened to two axes")
for s in order: ax[1].scatter(R.loc[R.segment == s, "recency"] + 1, R.loc[R.segment == s, "monetary"], s=5, alpha=.5)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("days since last order (log)"); ax[1].set_ylabel("total spend, pounds (log)")
rep.fig(fig, "segment_map", f"Silhouette {sil[K]:.2f}; the two axes keep {100*pca.explained_variance_ratio_.sum():.0f}% of the information. " + ("A silhouette this low is normal for customer data: recency and frequency slide into each other, so the borders are a convenience for action." if sil[K] < .5 else "The groups are well separated."), "3. Customer groups (RFM + clustering)")

# %% [markdown]
# **Does it make sense?** Every group has a different plan attached (table above). A silhouette near the low side of the scale is honest for customer data, because spending behaviour is a continuum. The groups are useful when each one leads to a different action, and the table shows they do.
#
# ## 5. Cohorts: do customers who joined together keep coming back?
# A **cohort** is the set of customers whose first order was in one month. For each cohort I count how many are active in month 0 (the first month), month 1, month 2 and so on. **Why:** it shows whether the shop keeps customers, and whether newer cohorts keep better than older ones.
#
# **Hypotheses before looking**
# * **C1.** Month-1 retention (share of a cohort that orders again in the month after joining) is between 10% and 40%.
# * **C2.** The curve drops fast and then flattens: the drop from month 0 to month 1 is larger than the drop from month 6 to month 12.
# * **C3.** Newer cohorts do not keep better than older ones (month-1 retention shows no clear upward trend).
# * **Caveat I already know:** the December 2009 "cohort" contains everyone who ordered that month, including people who had been customers for years.

# %%
act, crev = cohorts(sales)
last_full = pd.Period("2011-11")
act = act.fillna(0); ret_pct = act.div(act[0], axis=0) * 100
for c in ret_pct.index:                                   # hide cells that fall in the unfinished month
    for ag in ret_pct.columns:
        if c + int(ag) > last_full: ret_pct.loc[c, ag] = np.nan
fig, ax = plt.subplots(figsize=(13, 6.5))
sns.heatmap(ret_pct.iloc[:, :24], cmap="YlGnBu", ax=ax, vmin=0, vmax=60, cbar_kws={"label": "% of cohort active"}, annot=len(ret_pct) < 14, fmt=".0f")
ax.set_xlabel("months since first order"); ax.set_ylabel("cohort (month of first order)"); ax.set_yticklabels([str(i) for i in ret_pct.index], fontsize=7)
m1 = ret_pct[1].dropna()
rep.fig(fig, "cohort_retention_heatmap", f"Each row is a cohort. After month 0, a typical cohort keeps {m1.median():.0f}% of customers in month 1 and {ret_pct[6].median():.0f}% in month 6.", "4. Cohorts")

# %%
avg = ret_pct.mean()
fig, ax = plt.subplots(figsize=(8.5, 4.2))
pick = [c for c in ret_pct.index if str(c) in ("2010-01", "2010-06", "2010-09", "2011-01", "2011-03")] or list(ret_pct.index[:3])
for c in pick: ax.plot(ret_pct.columns, ret_pct.loc[c], alpha=.6, label=str(c))
ax.plot(avg.index, avg.values, color="k", lw=2.5, label="average of all cohorts"); ax.set_xlabel("months since first order"); ax.set_ylabel("% of cohort active"); ax.legend(fontsize=8); ax.set_title("Retention curves")
drop01 = 100 - avg[1]; drop612 = avg[6] - avg[12] if 12 in avg.index and not np.isnan(avg.get(12, np.nan)) else np.nan
rep.fig(fig, "retention_curves", f"The average cohort loses {drop01:.0f} points in the first month (100% to {avg[1]:.0f}%) and then settles near {avg[6]:.0f}% at month 6" + (f" and {avg[12]:.0f}% at month 12." if not np.isnan(avg.get(12, np.nan)) else "."), "4. Cohorts")
verdict("C1", 10 <= avg[1] <= 40, f"Average month-1 retention is {avg[1]:.1f}%.")
verdict("C2", (not np.isnan(drop612)) and drop01 > drop612, f"Drop in month 1 is {drop01:.1f} points" + (f", drop between month 6 and 12 is {drop612:.1f} points." if not np.isnan(drop612) else "; month 12 is not observed in this run."))

# %%
size = act[0]
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
size.plot.bar(ax=ax[0], color="#4c78a8", width=.85); ax[0].set_ylabel("new customers"); ax[0].set_xlabel("cohort"); ax[0].set_title("Cohort size"); ax[0].tick_params(axis="x", labelsize=7)
ax[1].plot(m1.index.astype(str), m1.values, marker="o"); ax[1].set_ylabel("% active in month 1"); ax[1].set_title("Month-1 retention by cohort"); plt.setp(ax[1].get_xticklabels(), rotation=70, ha="right", fontsize=7)
slope = stats.linregress(np.arange(len(m1)), m1.values).slope if len(m1) > 2 else np.nan
rep.fig(fig, "cohort_size_and_m1", f"New-customer counts range from {size.min():.0f} to {size.max():.0f} per month, biggest in {size.idxmax()}. Month-1 retention swings from {m1.min():.0f}% to {m1.max():.0f}% between cohorts, with no clear drift (a straight-line trend of {slope:+.2f} points per cohort).", "4. Cohorts")
verdict("C3", abs(slope) < 0.5, f"Trend {slope:+.2f} points per cohort month, so there is {'no clear' if abs(slope) < .5 else 'a'} drift in how well newer cohorts keep their customers. The December 2009 cohort is inflated by long-standing customers.")

# %%
crev_cum = crev.fillna(0).cumsum(axis=1)
per_cust = crev_cum.div(act[0], axis=0)
for c in per_cust.index:
    for ag in per_cust.columns:
        if c + int(ag) > last_full: per_cust.loc[c, ag] = np.nan
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for c in pick: ax.plot(per_cust.columns, per_cust.loc[c], alpha=.7, label=str(c))
ax.plot(per_cust.mean().index, per_cust.mean().values, color="k", lw=2.5, label="average"); ax.set_xlabel("months since first order"); ax.set_ylabel("cumulative revenue per customer who joined (pounds)"); ax.legend(fontsize=8)
rep.fig(fig, "cohort_revenue_per_customer", f"A customer who joins brings {per_cust[0].mean():,.0f} pounds in their first month on average and {per_cust.mean().iloc[min(12, per_cust.shape[1]-1)]:,.0f} pounds cumulatively by month {min(12, per_cust.shape[1]-1)}. {100*per_cust[3].mean()/per_cust.mean().iloc[min(12, per_cust.shape[1]-1)]:.0f}% of that 12-month total has arrived by month 3.", "4. Cohorts")

# %% [markdown]
# ## 6. A simple customer lifetime value (CLV), checked on what really happened
# **The goal:** put a pound figure on each customer for the next 12 months so the shop knows who to look after.
#
# **The simplest honest method.** Expected value = (average order value) x (orders per year so far) x (chance they are still around). The "chance still around" is the share of earlier customers who ordered again after six months, measured only from data before the cutoff.
#
# **The check.** I compute it at **9 Dec 2010** using only rows before that date, then compare with what each customer actually spent in the next 365 days (to 9 Dec 2011). If the check fails, I say so.
#
# **Hypotheses.** (CL1) The formula ranks customers well: rank correlation with actual spend above 0.4. (CL2) The top 10% by predicted value capture at least 40% of next-year revenue. (CL3) The formula beats the naive rule "next year equals the last 12 months" at ranking.

# %%
C = pd.Timestamp("2010-12-09"); win = pd.Timedelta(days=365)
past = sales[sales.date < C]; fut = sales[(sales.date >= C) & (sales.date < C + win)]
Rc = rfm(past, C)
mid = pd.Timestamp("2010-06-09")
early = set(past[past.date < mid].cust); later = set(past[(past.date >= mid)].cust)
r_keep = len(early & later) / max(len(early), 1)
rate = Rc.frequency / Rc.tenure.clip(lower=90) * 365
Rc["pred"] = Rc.aov * rate * r_keep
Rc["actual"] = fut.groupby("cust").revenue.sum().reindex(Rc.index).fillna(0)
Rc["naive"] = past[past.date >= C - win].groupby("cust").revenue.sum().reindex(Rc.index).fillna(0)
print(f"retention used: {100*r_keep:.0f}% of customers who ordered before Jun 2010 also ordered between Jun and Dec 2010")
rho_p = stats.spearmanr(Rc.pred, Rc.actual)[0]; rho_n = stats.spearmanr(Rc.naive, Rc.actual)[0]
dec = pd.qcut(Rc.pred.rank(method="first"), 10, labels=False)
cap = Rc.groupby(dec).actual.sum() / Rc.actual.sum()
cap_naive = Rc.groupby(pd.qcut(Rc.naive.rank(method="first"), 10, labels=False)).actual.sum() / Rc.actual.sum()
top_cap, top_cap_n = float(cap.iloc[-1]), float(cap_naive.iloc[-1])
tot_pred, tot_act = Rc.pred.sum(), Rc.actual.sum()
rep.result("CLV rank correlation (formula)", round(float(rho_p), 3)); rep.result("CLV rank correlation (naive last 12 months)", round(float(rho_n), 3))
rep.result("CLV top-decile revenue capture", round(top_cap, 3)); rep.result("CLV total predicted / actual", round(float(tot_pred / tot_act), 3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].scatter(Rc.pred + 1, Rc.actual + 1, s=6, alpha=.3); ax[0].set_xscale("log"); ax[0].set_yscale("log")
lim = [1, max(Rc.pred.max(), Rc.actual.max()) * 1.2]; ax[0].plot(lim, lim, "r--", lw=1); ax[0].set_xlabel("predicted next-year spend (pounds, log)"); ax[0].set_ylabel("actual next-year spend (pounds, log)")
ax[0].set_title("Each dot is a customer")
ax[1].bar(range(1, 11), cap.values * 100, color="#4c78a8", label="formula"); ax[1].plot(range(1, 11), cap_naive.values * 100, "o-", color="C3", label="naive last-12-months"); ax[1].set_xlabel("decile of predicted value (10 = highest)"); ax[1].set_ylabel("% of actual next-year revenue"); ax[1].legend()
rep.fig(fig, "clv_check", f"Rank correlation with actual spend is {rho_p:.2f} for the formula and {rho_n:.2f} for the naive rule. The top 10% by formula captured {100*top_cap:.0f}% of the next year's revenue; the naive rule's top 10% captured {100*top_cap_n:.0f}%. The formula predicted {tot_pred:,.0f} pounds in total against {tot_act:,.0f} actual.", "5. Customer lifetime value")
verdict("CL1", rho_p > .4, f"Rank correlation {rho_p:.2f}.")
verdict("CL2", top_cap >= .4, f"Top-decile capture {100*top_cap:.0f}%.")
verdict("CL3", rho_p > rho_n, f"Formula {rho_p:.2f} against naive {rho_n:.2f}. " + ("The extra terms earn their place." if rho_p > rho_n else "The naive rule is as good or better, so I would use it and skip the retention term."))

# %%
Rc["seg"] = pd.Series(KMeans(K, n_init=10, random_state=SEED).fit_predict(zscore(Rc)), index=Rc.index)
sg = Rc.groupby("seg").agg(customers=("pred", "size"), predicted=("pred", "mean"), actual=("actual", "mean"), kept=("actual", lambda s: (s > 0).mean()))
sg = sg.sort_values("actual", ascending=False)
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(sg)); w = .4
ax.bar(x - w/2, sg.predicted, w, label="predicted"); ax.bar(x + w/2, sg.actual, w, label="actual", color="C3")
ax.set_xticks(x); ax.set_xticklabels([f"group {i+1}\n({int(n)} cust.)" for i, n in enumerate(sg.customers)]); ax.set_ylabel("average next-year spend per customer (pounds)"); ax.legend()
rep.fig(fig, "clv_by_segment", f"Groups are refit on the 2010-12-09 data and sorted by actual spend. The best group averaged {sg.actual.iloc[0]:,.0f} pounds (formula said {sg.predicted.iloc[0]:,.0f}); the weakest averaged {sg.actual.iloc[-1]:,.0f} (formula said {sg.predicted.iloc[-1]:,.0f}), and only {100*sg.kept.iloc[-1]:.0f}% of that group ordered at all.", "5. Customer lifetime value")

# %% [markdown]
# **What the CLV check tells me.** The result lines above are computed. If the formula ranks well but its totals are off, that is the known weakness of a one-number retention rate. For targeting (who is worth a phone call) ranking is what matters, and part 2 goes further with a proper model for the 90-day question.
#
# ## What I take into part 2
# * The cleaned tables are saved (`sales`, `returns`, `anon`), so part 2 starts from the same rows.
# * Recency is the strongest simple signal (H9), so the model must beat "bought recently".
# * Return count, order gaps and recent order counts are worth turning into features.
# * Seasonality (H1) means validating over several time points. A single split would mislead.

# %%
print("figures so far:", rep.count()); print(rep.res)
