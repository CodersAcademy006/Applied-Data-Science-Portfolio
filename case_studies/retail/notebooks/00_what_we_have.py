# %% [markdown]
# # Online Retail II, part 0: what is actually in this file?
#
# **The question.** A UK online shop sells gifts and homeware, mostly to other businesses (wholesalers). Which customers will buy again soon, and which are slipping away? If the shop knew that, it could send a reminder to the right people and leave the others alone.
#
# **The data.** Every line of every invoice from 1 Dec 2009 to 9 Dec 2011, from the UCI "Online Retail II" file. One row is one product on one invoice.
#
# **Why start by just reading rows.** Charts and models hide odd rows. If I read some real rows first, every later cleaning rule has a reason I can point to, and I won't be surprised later. I write what I notice as **Note** lines. They are copied into `NOTES.md`.
#
# **Words used in this notebook**
# * **Invoice**: one order. Several rows can share one invoice number.
# * **Cancellation**: an invoice number starting with `C`. It is a return or refund, so its quantities are negative.
# * **Customer ID**: a number the shop gives to registered customers. Guests have none.

# %%
import sys, pathlib, warnings, os
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import load_raw, SMOKE, RAW
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 40)
rep = Report("/tmp/retail_smoke" if SMOKE else PROJ)
print("smoke sample" if SMOKE else "full data", "| reading", RAW.name)
raw = load_raw()
print(raw.shape)
raw.head(8)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows tell me what one row means and whether anything is already strange.

# %%
raw.dtypes.to_frame("type").join(raw.isna().sum().rename("empty cells")).T

# %%
raw.sample(12, random_state=1).sort_values("date")

# %% [markdown]
# **Note 1.** Every row has an invoice, a product code (`stock`), a description, a quantity, a time, a unit price in pounds and a country. `Customer ID` is the only column with empty cells.
#
# **Note 2.** I add one column, `revenue = quantity x price`, so I can talk about money. Cancellations get negative revenue because their quantity is negative.

# %% [markdown]
# ## 2. How the file is laid out in time
# The original file has two Excel sheets, one per year. **Why check:** if two sheets cover the same dates, the same orders could be counted twice.

# %%
raw["month"] = raw.date.dt.to_period("M")
by_sheet = raw.groupby(["month", "sheet"]).size().unstack(fill_value=0)
sheets = list(by_sheet.columns)
print({s: (raw[raw.sheet == s].date.min().date().isoformat(), raw[raw.sheet == s].date.max().date().isoformat()) for s in sheets})
both = set(raw.loc[raw.sheet == sheets[0], "invoice"]) & set(raw.loc[raw.sheet == sheets[-1], "invoice"]) if len(sheets) > 1 else set()
rows_in_both = int(raw.invoice.isin(both).sum())
print(len(both), "invoice numbers appear in both sheets,", rows_in_both, "rows")
fig, ax = plt.subplots(figsize=(11, 3.8))
by_sheet.plot.bar(stacked=True, ax=ax, width=.85, color=["#4c78a8", "#f58518"][:len(sheets)])
ax.set_xlabel("month"); ax.set_ylabel("rows (product lines)"); ax.set_title("Rows per month, coloured by the sheet they came from")
ax.legend(title="sheet")
peak = by_sheet.sum(axis=1).idxmax()
ovl = by_sheet[(by_sheet > 0).all(axis=1)]
rep.fig(fig, "rows_per_month", f"Volume swings with the season: the busiest month is {peak} with {int(by_sheet.sum(axis=1).max()):,} rows. The two sheets overlap in {', '.join(str(m) for m in ovl.index) or 'no month'}, and {len(both):,} invoice numbers ({rows_in_both:,} rows) sit in both, so they must be de-duplicated.", "0. First look at the raw file")

# %% [markdown]
# **Note 3.** The two sheets are not separate periods. December 2010 is in both, and whole invoices appear twice. Counting both copies would inflate December 2010. I keep one copy (rule 1 in notebook 01).
#
# **Note 4.** Sales peak in the autumn (gift season before Christmas) and drop sharply in January. Any month-level comparison later has to respect that.

# %% [markdown]
# ## 3. Rows that look like something other than a sale
# **Why:** a "sales" table that includes refunds, postage fees and bank charges would give wrong totals and wrong customer behaviour. I look at each kind with real examples.

# %%
cancel = raw.invoice.str.startswith("C")
nonprod = ~raw.stock.str.match(r"^\d{5}")
print("cancellation rows:", int(cancel.sum()), "| non-product codes:", int(nonprod.sum()), "| price 0:", int((raw.price == 0).sum()),
      "| negative qty without C:", int(((raw.qty < 0) & ~cancel).sum()), "| no Customer ID:", int(raw.cust.isna().sum()))
raw[cancel].head(5)

# %%
raw[nonprod & ~cancel].groupby(["stock", "desc"], dropna=False).size().sort_values(ascending=False).head(12).to_frame("rows")

# %%
raw[(raw.price == 0) | ((raw.qty < 0) & ~cancel)].sample(min(10, int(((raw.price == 0) | ((raw.qty < 0) & ~cancel)).sum())), random_state=2)[["invoice", "stock", "desc", "qty", "price", "cust"]]

# %% [markdown]
# **Note 5.** Cancellation rows start with `C` and have negative quantity. Their invoice number is new, so they do not point back to the order they cancel. I keep them in a separate table to count returns per customer, and leave them out of the sales table.
#
# **Note 6.** Some stock codes are not products: postage, manual adjustments, bank charges, Amazon fees, samples. They are real money but they say nothing about what a customer likes to buy.
#
# **Note 7.** Rows with price 0 and negative quantity but no `C` look like stock write-offs ("damaged", "lost"). They carry no sale, so they go too.

# %% [markdown]
# ## 4. Who is missing a Customer ID?
# **Why this matters most:** my plan is to predict what each *customer* does next. A row with no Customer ID cannot be followed over time, so it cannot be part of that plan.

# %%
raw["has_id"] = raw.cust.notna()
share = raw.groupby("month").has_id.mean().rsub(1) * 100
rev_share = raw[raw.revenue > 0].groupby("month").apply(lambda g: g.loc[~g.has_id, "revenue"].sum() / g.revenue.sum() * 100)
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(share.index.astype(str), share.values, marker="o", label="share of rows"); ax.plot(rev_share.index.astype(str), rev_share.values, marker="s", label="share of sales money")
ax.set_ylabel("% without Customer ID"); ax.set_title("Rows with no Customer ID, by month"); ax.legend(); plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
overall = (1 - raw.has_id.mean()) * 100
rep.fig(fig, "missing_id_by_month", f"{overall:.1f}% of all rows have no Customer ID (between {share.min():.0f}% and {share.max():.0f}% depending on the month). On positive sales lines they carry {rev_share.mean():.0f}% of the money on average. The model cannot see these buyers at all.", "0. First look at the raw file")
rep.result("rows with no Customer ID (%)", round(float(overall), 2))

# %% [markdown]
# **Note 8.** A large slice of rows has no Customer ID. The real share on the full data is printed in the cell above and stored in `reports/results.json`. These rows are mostly guest checkouts. I set them aside and say clearly in the final write-up that the study only covers registered customers.

# %% [markdown]
# ## 5. Extreme values
# **Why:** one line with a quantity of tens of thousands, or a price of thousands of pounds, can dominate any total or average. I want to know before I average anything.

# %%
a = raw[~cancel & ~nonprod & (raw.price > 0)]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(np.log10(a.qty.clip(lower=1)), bins=60); ax[0].set_xlabel("quantity per line (log10: 1 = 10 items, 2 = 100, 3 = 1,000)"); ax[0].set_ylabel("rows")
ax[1].hist(np.log10(a.price), bins=60, color="C1"); ax[1].set_xlabel("unit price in pounds (log10: 0 = 1 pound, 1 = 10 pounds)")
rep.fig(fig, "qty_price_spread", f"Normal lines are small: the middle line has {a.qty.median():.0f} items at {a.price.median():.2f} pounds each. But the largest line has {int(a.qty.max()):,} items and the dearest unit costs {a.price.max():,.0f} pounds, so averages need care.", "0. First look at the raw file")
top = a.assign(abs_rev=a.revenue).nlargest(5, "abs_rev")[["invoice", "desc", "qty", "price", "revenue", "cust"]]
top

# %% [markdown]
# **Note 9.** Both extremes exist in the real data. Very large quantities are real wholesale orders, and usually a matching `C` invoice cancels them soon after. I keep a customer's real purchases but will show results with a log scale for money, so one giant order cannot hide everybody else.
#
# ## What I take into notebook 01
# 1. Two sheets overlap, so de-duplicate by invoice first.
# 2. Split the file into sales, returns and guest rows (no Customer ID) with a counted rule for each.
# 3. Write my guesses about the data down **before** I chart it.

# %%
print("figures so far:", rep.count())
