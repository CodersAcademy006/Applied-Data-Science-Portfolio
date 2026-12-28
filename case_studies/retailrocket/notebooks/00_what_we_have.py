# %% [markdown]
# # Retailrocket, part 0: what is actually in these files?
#
# **The question.** An online shop wants to show each visitor a short list of items they might want next. Nobody has rated anything. All we have is a log of what visitors did: looked at an item, put it in the cart, or bought it. Can we build a good "you might also like" list from that log, and can we measure honestly whether it works?
#
# **The data.** The Retailrocket e-commerce log: 4.5 months of events from one online shop in 2015. One row is one action by one visitor on one item. There are also item properties (one of them is the item's category) and a category tree.
#
# **Why start by just reading rows.** Charts and models hide odd rows. If I read real rows first, every cleaning rule later has a reason I can point to. I write what I notice as **Note** lines. They are copied into `NOTES.md`.
#
# **Words used in this notebook**
# * **Event**: one row. Its type is `view`, `addtocart` (the item went into the basket) or `transaction` (the item was bought).
# * **Visitor**: an anonymous browser id. There are no logins, so one person on two devices is two visitors.
# * **Implicit feedback**: a signal that comes from behaviour, with no star rating. A view probably means some interest, a purchase means a lot more, but nothing says "dislike".
# * **Catalogue**: the set of items the shop sells (here: every item that shows up in the events).

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from reportkit import Report, stage
from data import load_events, audit, SMOKE, EVENTS, EVNAME, TREE, ITEMCAT, DATA, category_depth, load_categories
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/retailrocket_smoke" if SMOKE else PROJ)
def note(n, text): display(Markdown(f"**Note {n}.** {text}"))
print("SMOKE sample (about 20,000 rows, synthetic categories)" if SMOKE else "full data", "| reading", EVENTS.name)
with stage("load", 600): raw = pd.read_parquet(EVENTS)
print(raw.shape)
raw.head(8)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows show what one row means and whether anything is already strange.

# %%
raw.dtypes.to_frame("type").join(raw.isna().sum().rename("empty cells")).T

# %%
raw.sample(12, random_state=1).sort_values("ts")

# %%
n_ev = raw.ev.value_counts().sort_index()
note(1, f"Columns: `ts` (time), `user` (visitor id), `ev` (0 = view, 1 = addtocart, 2 = transaction), `item`, `trans` (transaction id, -1 when the row is not a purchase) and `pos` (the row number in the original file, which I keep to check the file order). "
        f"The file has {len(raw):,} rows from {raw.user.nunique():,} visitors and {raw.item.nunique():,} items, between {raw.ts.min():%d %b %Y} and {raw.ts.max():%d %b %Y}.")
note(2, f"Action types: {n_ev.get(0,0):,} views, {n_ev.get(1,0):,} cart adds, {n_ev.get(2,0):,} purchase rows. There are no ratings anywhere, which is the whole point of this case: every signal is implicit.")

# %% [markdown]
# ## 2. How the log is laid out in time
# **Why check:** a recommender is judged on the future, so I need to know whether time is smooth, whether some days are missing and when the log starts and ends.

# %%
d = raw.assign(day=raw.ts.dt.normalize())
per_day = d.groupby(["day", "ev"]).size().unstack(fill_value=0).rename(columns=EVNAME)
fig, ax = plt.subplots(figsize=(11, 3.8))
per_day.plot.area(ax=ax, stacked=True, alpha=.85, color=["#4c78a8", "#f58518", "#54a24b"][:per_day.shape[1]])
ax.set_ylabel("events per day"); ax.set_xlabel(""); ax.set_title("Events per day by type")
tot = per_day.sum(1); med = tot.median(); thin = tot[tot < .25 * med]
rep.fig(fig, "events_per_day", f"{len(raw):,} events over {len(per_day)} calendar days. The busiest day has {tot.max():,} events ({tot.idxmax():%d %b}), the median day {med:,.0f}. {len(thin)} day(s) have less than a quarter of the median volume"
        + (f" ({', '.join(f'{x:%d %b}' for x in thin.index[:4])}{'...' if len(thin) > 4 else ''}), which is a partial day at the edge of the log or a logging gap." if len(thin) else ", so there are no logging gaps inside the period."), "0. What we have")

# %%
c = n_ev.rename(EVNAME)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(c.index[::-1], c.values[::-1], color=["#54a24b", "#f58518", "#4c78a8"][:len(c)]); ax.set_xscale("log")
for i, v in enumerate(c.values[::-1]): ax.text(v, i, f" {v:,}", va="center")
ax.set_xlabel("events (log scale)"); ax.set_title("How many of each action")
ratio_cart = c.get("view", 0) / max(c.get("addtocart", 1), 1); ratio_buy = c.get("view", 0) / max(c.get("transaction", 1), 1)
rep.fig(fig, "event_type_counts", f"Views outnumber cart adds {ratio_cart:,.0f} to 1 and purchases {ratio_buy:,.0f} to 1. So views carry the volume and purchases carry the value, and a recommender trained mostly on views has to be checked on purchases separately.", "0. What we have")

# %%
h = raw.ts.dt.hour.value_counts().sort_index(); w = raw.ts.dt.dayofweek.value_counts().sort_index()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
ax[0].bar(h.index, h.values, color="#4c78a8"); ax[0].set_xlabel("hour of day (timestamps are in UTC)"); ax[0].set_ylabel("events"); ax[0].set_title("By hour")
ax[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], w.reindex(range(7)).values, color="#f58518"); ax[1].set_title("By weekday")
rep.fig(fig, "hour_weekday", f"Activity peaks at {h.idxmax()}:00 UTC ({100*h.max()/h.sum():.1f}% of events) and is lowest at {h.idxmin()}:00 UTC ({100*h.min()/h.sum():.1f}%). Across the week the busiest day is {['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(w.idxmax())]} and the quietest {['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(w.idxmin())]}, a spread of {100*(w.max()-w.min())/w.mean():.0f}% of the average day.", "0. What we have")

# %% [markdown]
# ## 3. Is the file in time order, and are the ids consistent?
# **Why:** a time split only works if the timestamps are trustworthy. I also check that purchase rows and transaction ids line up.

# %%
a = audit(raw)
pd.Series(a, name="count").to_frame()

# %%
srt = raw.sort_values("pos")
step = srt.ts.diff().dt.total_seconds().dropna()
samp = srt.iloc[:: max(len(srt) // 2000, 1)]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(samp.pos, samp.ts, ".", ms=2); ax[0].set_xlabel("row number in the original file"); ax[0].set_ylabel("event time"); ax[0].set_title("Time against file position (2,000 rows)")
ax[1].hist(step.clip(-3600, 3600) / 60, bins=80, color="#4c78a8"); ax[1].set_yscale("log"); ax[1].set_xlabel("minutes between a row and the row before it (clipped at 60)"); ax[1].set_title("File-order time steps")
neg = (step < 0).mean()
rep.fig(fig, "file_order", f"{100*neg:.1f}% of rows have a timestamp earlier than the row before them, so the file is {'roughly ordered but with many out-of-order rows' if 0 < neg < .5 else ('sorted' if neg == 0 else 'close to random order')}. I sort by time myself before anything else, because a recommender must never see an event from after the moment it is asked.", "0. What we have")
note(3, f"Purchase rows without a transaction id: {a['transaction rows without a transaction id']}. Other rows with a transaction id: {a['non-transaction rows with a transaction id']}. So the transaction id is a clean marker of purchases ({'consistent' if a['transaction rows without a transaction id'] + a['non-transaction rows with a transaction id'] == 0 else 'check these rows'}).")
note(4, f"{a['exact duplicate rows (same visitor, time, action, item)']:,} rows repeat another row exactly (same visitor, millisecond, action and item). They are a logging double-fire and are removed in part 1.")

# %%
tx = raw[raw.ev == 2].groupby("trans").agg(items=("item", "nunique"), buyers=("user", "nunique"), rows=("item", "size"))
fig, ax = plt.subplots(figsize=(7, 3.4))
vc = tx["items"].clip(upper=10).value_counts().sort_index()
ax.bar(vc.index.astype(str).str.replace("10", "10+"), vc.values, color="#54a24b"); ax.set_yscale("log"); ax.set_xlabel("distinct items in one transaction"); ax.set_ylabel("transactions"); ax.set_title("Basket size")
share1 = (tx["items"] == 1).mean() if len(tx) else float("nan")
rep.fig(fig, "basket_size", f"{len(tx):,} transactions. {100*share1:.0f}% contain a single item and the largest has {int(tx['items'].max()) if len(tx) else 0} items. Most purchases are small baskets, so there are few 'bought together' pairs to learn from, and I will have to lean on views.", "0. What we have")

# %% [markdown]
# ## 4. Visitors
# **Why:** how many events does a typical visitor have? Recommenders learn from visitors with a history, so this tells me how much of the log is usable.

# %%
cnt = raw.groupby("user").size()
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(cnt, bins=np.unique(np.logspace(0, np.log10(cnt.max() + 1), 50).astype(int)), color="#4c78a8"); ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("events per visitor (log)"); ax.set_ylabel("visitors (log)"); ax.set_title("How many events each visitor has")
rep.fig(fig, "events_per_visitor_first_look", f"The median visitor has {cnt.median():.0f} event(s), {100*(cnt == 1).mean():.0f}% of visitors appear exactly once, and the busiest visitor has {cnt.max():,} events ({cnt.max()/cnt.median():,.0f} times the median). {'A person cannot plausibly browse like that over a few months, so part 1 looks at these abnormal visitors closely.' if cnt.max() >= 500 else 'There are no extreme visitors in this view of the data, so part 1 will check the rule on whatever is there.'}", "0. What we have")
note(5, f"{100*(cnt <= 1).mean():.0f}% of visitors leave a single event. A model that needs history cannot say anything about them (the cold-start problem, studied from part 2 on). The top 1% of visitors hold {100*cnt.sort_values(ascending=False).head(max(len(cnt)//100,1)).sum()/cnt.sum():.0f}% of all events.")

# %% [markdown]
# ## 5. Items and categories
# **Why:** the category of an item lets me ask later whether a method works better for some parts of the shop. The category lives in the item properties file as a property called `categoryid`, and it can change over time.

# %%
ic, parent, root = load_categories()
depth = category_depth(parent)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
dc = depth.value_counts().sort_index(); ax[0].bar(dc.index.astype(str), dc.values, color="#b279a2"); ax[0].set_xlabel("depth in the category tree (0 = top level)"); ax[0].set_ylabel("categories"); ax[0].set_title("Category tree")
cov = raw.item.drop_duplicates().isin(ic.index).mean()
per_cat = ic.reindex(raw.item.drop_duplicates()).value_counts()
ax[1].bar(range(min(30, len(per_cat))), per_cat.values[:30], color="#b279a2"); ax[1].set_xlabel("category rank (30 biggest)"); ax[1].set_ylabel("items"); ax[1].set_title("Items per category")
rep.fig(fig, "category_tree", f"The tree has {len(parent):,} categories over {int(depth.max())+1} levels and {int((parent.isna()).sum())} top-level categories. {100*cov:.1f}% of the items in the events have a category, and the biggest category holds {100*per_cat.iloc[0]/per_cat.sum():.1f}% of them. {'SMOKE MODE: categories are synthetic here, only the code path is tested.' if SMOKE else 'Categories are anonymous numbers, so I can compare them and have no names for them.'}", "0. What we have")

# %%
pc = DATA / "property_counts.csv"
if pc.exists() and not SMOKE:
    props = pd.read_csv(pc, index_col=0).rows.head(15)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([str(x)[:18] for x in props.index[::-1]], props.values[::-1], color="#9d755d"); ax.set_xscale("log"); ax.set_xlabel("rows in the item properties files (log)"); ax.set_title("Most common property names")
    rep.fig(fig, "property_names", f"The two item-property files have {int(pd.read_csv(pc, index_col=0).rows.sum()):,} rows. The most common property name is '{props.index[0]}' with {props.iloc[0]:,} rows. Property names and values are hashed, so only `categoryid` and `available` are readable; I use `categoryid` and leave the hashed text properties alone.", "0. What we have")
else:
    print("property_counts.csv not found (smoke mode or not built): skipping the property-name figure")

# %% [markdown]
# ## Notes to carry forward
# 1. Everything is implicit: three kinds of action, no ratings. Views are plentiful, purchases are rare.
# 2. Most visitors appear once, so many people in the future will have no history (cold start).
# 3. A few visitors have thousands of events. Part 1 sets a counted rule for them.
# 4. The file is not strictly time-ordered. I sort by time and never let a model see an event from the future.
# 5. The log is 4.5 months, which is enough for a train / validation / exam split in time.
rep.result("events_total", int(len(raw))); rep.result("visitors_total", int(raw.user.nunique())); rep.result("items_total", int(raw.item.nunique()))
rep.result("log_days", float((raw.ts.max() - raw.ts.min()).total_seconds() / 86400)); rep.result("smoke_mode", bool(SMOKE))
