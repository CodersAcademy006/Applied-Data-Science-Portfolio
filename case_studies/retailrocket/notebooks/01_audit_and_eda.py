# %% [markdown]
# # Retailrocket, part 1: clean the log, find the odd visitors, build sessions
#
# In part 0 I read raw rows and wrote down what looked odd. Now each oddity becomes a counted rule, and I look at the shape of the behaviour: the view-to-cart-to-buy funnel, the long tails of items and visitors, abnormal visitors, and sessions.
#
# **The question.** What does the log say about how people shop here, and what must a recommender survive? (Part 2 builds the recommenders.)
#
# **How this notebook works**
# 1. **Audit and clean.** Every rule logs how many rows and how many purchases it removes.
# 2. **Hypotheses first.** I write my guesses with numbers *before* I chart anything, then each one gets a verdict computed in code.
# 3. **Abnormal visitors.** A visitor with thousands of events is not an ordinary shopper. I choose a rule from the data and say what it costs.
# 4. **Sessions.** A session is one visit: events from the same visitor with no pause longer than 30 minutes. I show why 30 and what the sessions look like.
# 5. **What changes over time.** New items and new visitors keep appearing. This is what makes the time split in part 2 hard.
#
# **Words I use**
# * **Funnel**: the steps a shopper goes through: view, then add to cart, then buy. Each step has fewer people.
# * **Long tail**: a few items get most of the attention and most items get almost none.
# * **Session**: one visit, ended by a pause of more than 30 minutes.
# * **Cold start**: a visitor or item the model has never seen before, so it has nothing to go on.
# * **Log scale**: each step on an axis multiplies the value (for example by 10). I use it when a few giant values would squash everything else.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
from data import (load_events, audit, clean, user_stats, session_stats, SMOKE, CLEAN, DATA, EVNAME, BOT_EVENTS, GAP_MIN, load_categories)
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/retailrocket_smoke" if SMOKE else PROJ)
HYP = []
def verdict(tag, ok, text):
    HYP.append((tag, bool(ok)))
    display(Markdown(f"**{tag}: {'confirmed' if ok else 'not confirmed'}.** {text}"))
with stage("load", 600): raw = load_events()
print(raw.shape, "smoke" if SMOKE else "full")

# %% [markdown]
# ## 1. Hypotheses, written before looking
# I write these now with numbers, so I cannot bend them afterwards. Each verdict below says whether the data agrees.
#
# * **H1 (funnel).** Fewer than 8% of visitors who view something ever add to the cart, and fewer than 3% buy.
# * **H2 (item tail).** The top 1% of items take at least 25% of all views.
# * **H3 (one-shot visitors).** More than half of the visitors appear in a single session only.
# * **H4 (abnormal visitors).** Visitors with 500 or more events are under 0.1% of visitors but produce a share of purchases bigger than their share of events.
# * **H5 (sessions).** The median session has 2 events or fewer and 90% of sessions have fewer than 10.
# * **H6 (look before you buy).** At least half of the (visitor, item) purchases were preceded by a view of the same item by the same visitor.
# * **H7 (catalogue churn).** In the last 3 weeks of the log at least 15% of the viewed items had never been seen before that. This is the item cold-start rate.
# * **H8 (visitor churn).** In the last 3 weeks at least 50% of the active visitors are new, with no earlier event.
# * **H9 (bigger sessions buy more).** Sessions that touch more distinct items are likelier to include a cart add (positive rank correlation above 0.1).
# * **H10 (quick decisions).** Among purchases preceded by a view, the median time between the first view and the purchase is under one day.

# %% [markdown]
# ## 2. Audit: what is wrong with the table?
# **Why first:** every chart and model afterwards inherits the problems. I count them in one place.

# %%
a = audit(raw)
pd.Series(a, name="rows").to_frame()

# %%
issues = {k: v for k, v in a.items() if k not in ("rows",)}
fig, ax = plt.subplots(figsize=(9.5, 3.6))
ax.barh([k[:60] for k in list(issues)[::-1]], list(issues.values())[::-1], color="#c0504d"); ax.set_xscale("symlog")
for i, v in enumerate(list(issues.values())[::-1]): ax.text(max(v, 1), i, f" {v:,}", va="center")
ax.set_xlabel("rows or visitors affected (log scale)"); ax.set_title("Problems found in the raw table")
worst = max(issues, key=issues.get)
rep.fig(fig, "audit_scoreboard", f"Out of {a['rows']:,} rows the largest count is '{worst}' ({issues[worst]:,}). Exact duplicate rows number {a['exact duplicate rows (same visitor, time, action, item)']:,} and rows belonging to very heavy visitors {issues[[k for k in issues if 'events' in k and 'visitors with' in k][0]]:,}. Each of these needs a decision.", "1. Auditing and cleaning")

# %% [markdown]
# ## 3. Clean it, one logged rule at a time
# **Why this design:** each rule says what it removes and how many purchases go with it, so a reader can disagree with one rule without redoing the whole job. Abnormal visitors are set aside in a separate table, and part 2 trains with and without them.

# %%
with stage("clean", 900): ev, bots, log = clean(raw)
DATA.mkdir(exist_ok=True); ev.to_parquet(CLEAN)
lg = pd.DataFrame(log, columns=["rule", "rows removed", "purchase rows removed"]); lg["rows left"] = len(raw) - lg["rows removed"].cumsum()
display(lg)
fig, ax = plt.subplots(figsize=(9, 3))
ax.barh([r[:48] for r, _, _ in log][::-1], [max(x, 0) for _, x, _ in log][::-1], color="#c0504d"); ax.set_xscale("symlog")
for i, (_, x, pb) in enumerate(log[::-1]): ax.text(max(x, 1), i, f" {x:,} rows, {pb:,} purchase rows", va="center", fontsize=8)
ax.set_xlabel("rows removed (log scale)"); ax.set_title(f"What each cleaning rule removes (clean table keeps {len(ev):,} rows)"); ax.set_xlim(right=max(x for _, x, _ in log) * 40 + 10)
rep.fig(fig, "cleaning_rules", f"Cleaning keeps {len(ev):,} of {len(raw):,} rows ({100*len(ev)/len(raw):.1f}%). The abnormal-visitor rule removes {len(bots):,} rows ({100*len(bots)/len(raw):.1f}%) and {int((bots.ev == 2).sum()):,} of {int((raw.ev == 2).sum()):,} purchase rows ({100*(bots.ev == 2).sum()/max((raw.ev == 2).sum(), 1):.1f}%).", "1. Auditing and cleaning")
rep.result("rows raw", int(len(raw))); rep.result("rows clean", int(len(ev))); rep.result("rows in abnormal visitors", int(len(bots)))
print("clean events", len(ev), "| sessions", ev.sess.nunique(), "| visitors", ev.user.nunique(), "| items", ev.item.nunique())

# %% [markdown]
# ## 4. The funnel: view, cart, buy
# **Why:** the three actions have very different meaning and volume. Counting them at three levels (events, visitors, sessions) shows how steep the drop is, and H1 says how steep I expected it.

# %%
ss = session_stats(ev)
lv = {"events": [int((ev.ev == k).sum()) for k in range(3)],
      "visitors": [int(ev[ev.ev == k].user.nunique()) for k in range(3)],
      "sessions": [int((ss[c] > 0).sum()) for c in ("views", "carts", "buys")]}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a_, (name, v) in zip(ax, lv.items()):
    a_.bar(["view", "cart", "buy"], v, color=["#4c78a8", "#f58518", "#54a24b"]); a_.set_yscale("log"); a_.set_title(f"By {name}")
    for i, x in enumerate(v): a_.text(i, x, f"{x:,}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "funnel", f"Of {lv['visitors'][0]:,} visitors who viewed something, {100*lv['visitors'][1]/lv['visitors'][0]:.1f}% added to the cart and {100*lv['visitors'][2]/lv['visitors'][0]:.1f}% bought. Per session the rates are {100*lv['sessions'][1]/lv['sessions'][0]:.1f}% and {100*lv['sessions'][2]/lv['sessions'][0]:.1f}%. Purchases are rare, so evaluation on purchases rests on few visitors and needs wide error ranges.", "2. Funnel and long tails")
verdict("H1", lv["visitors"][1] / lv["visitors"][0] < .08 and lv["visitors"][2] / lv["visitors"][0] < .03,
        f"cart rate {100*lv['visitors'][1]/lv['visitors'][0]:.1f}% (guess: under 8%), purchase rate {100*lv['visitors'][2]/lv['visitors'][0]:.1f}% (guess: under 3%).")
rep.result("funnel visitors view/cart/buy", lv["visitors"])

# %%
wk = ev.assign(week=ev.ts.dt.to_period("W").dt.start_time).groupby("week").agg(v=("ev", lambda x: (x == 0).sum()), c=("ev", lambda x: (x == 1).sum()), b=("ev", lambda x: (x == 2).sum()))
wk = wk.iloc[1:-1] if len(wk) > 4 else wk
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(wk.index, 100 * wk.c / wk.v, label="cart adds per 100 views", color="#f58518"); ax.plot(wk.index, 100 * wk.b / wk.v, label="purchases per 100 views", color="#54a24b")
ax.set_ylabel("per 100 views"); ax.legend(); ax.set_title("Weekly conversion"); ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator()); ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
cvr = 100 * wk.b / wk.v
rep.fig(fig, "weekly_conversion", f"Purchases per 100 views run between {cvr.min():.2f} and {cvr.max():.2f} across weeks (average {cvr.mean():.2f}); the spread is {100*(cvr.max()-cvr.min())/cvr.mean():.0f}% of the average, so the buy rate {'drifts noticeably' if (cvr.max()-cvr.min())/cvr.mean() > .3 else 'is fairly steady'} week to week. A model fitted on old weeks and tested on new ones faces that drift.", "2. Funnel and long tails")

# %% [markdown]
# ## 5. Long tails of items and visitors
# **Why:** a recommender that always shows the most popular items looks good when attention is concentrated. How concentrated it is tells me how hard the baseline is to beat.

# %%
iv = ev[ev.ev == 0].groupby("item").size().sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].loglog(np.arange(1, len(iv) + 1), iv.values, color="#4c78a8"); ax[0].set_xlabel("item rank (1 = most viewed)"); ax[0].set_ylabel("views"); ax[0].set_title("Views per item, by rank")
cs = iv.cumsum() / iv.sum(); x = np.arange(1, len(iv) + 1) / len(iv)
ax[1].plot(100 * x, 100 * cs.values, color="#4c78a8"); ax[1].plot([0, 100], [0, 100], "k:", lw=1); ax[1].set_xlabel("% of items (most viewed first)"); ax[1].set_ylabel("% of all views"); ax[1].set_title("Share of views")
top1 = cs.iloc[max(int(len(iv) * .01) - 1, 0)]; top10 = cs.iloc[max(int(len(iv) * .10) - 1, 0)]; half = int((cs < .5).sum()) + 1
rep.fig(fig, "item_long_tail", f"{len(iv):,} items were viewed. The top 1% of items take {100*top1:.0f}% of views and the top 10% take {100*top10:.0f}%; half of all views land on only {half:,} items ({100*half/len(iv):.1f}% of the catalogue). {int((iv == 1).sum()):,} items were viewed exactly once.", "2. Funnel and long tails")
verdict("H2", top1 >= .25, f"the top 1% of items take {100*top1:.0f}% of views (guess: at least 25%).")
rep.result("top 1% items share of views", float(top1))

# %%
uv = user_stats(ev); n_sess = ev.groupby("user").sess.nunique()
cnt = uv.n.sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.loglog(np.arange(1, len(cnt) + 1), cnt.values, color="#4c78a8"); ax.set_xlabel("visitor rank (1 = most events)"); ax.set_ylabel("events"); ax.set_title("Events per visitor, by rank (clean data)")
rep.fig(fig, "visitor_long_tail", f"{len(cnt):,} visitors remain after cleaning: {100*(cnt == 1).mean():.0f}% have one event and {100*(cnt >= 5).mean():.1f}% have five or more, which is the group a history-based model can learn from or serve well. The top 1% of visitors hold {100*cnt.head(max(len(cnt)//100,1)).sum()/cnt.sum():.0f}% of the events.", "2. Funnel and long tails")
verdict("H3", (n_sess == 1).mean() > .5, f"{100*(n_sess == 1).mean():.0f}% of visitors have exactly one session (guess: more than half).")
rep.result("share of visitors with one session", float((n_sess == 1).mean()))

# %% [markdown]
# ## 6. Abnormal visitors: a rule and what it costs
# **Why:** some visitors have thousands of events. They may be bots (programs that crawl or buy), resellers or shared accounts. They would dominate any model trained on counts. I look at them before the cleaning rule was applied (so I use the raw table without exact duplicates).

# %%
dd = raw[~raw.duplicated(["user", "ts", "ev", "item"])]
us = user_stats(dd)
ths = [20, 50, 100, 200, 300, 500, 1000, 2000]
rows = []
for t in ths:
    b = us[us.n >= t]
    rows.append({"threshold": t, "visitors": len(b), "% of visitors": 100 * len(b) / len(us), "% of events": 100 * b.n.sum() / us.n.sum(),
                 "% of purchase rows": 100 * b.buys.sum() / max(us.buys.sum(), 1)})
sens = pd.DataFrame(rows); display(sens.round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(sens.threshold, sens["% of events"], "o-", label="events"); ax[0].plot(sens.threshold, sens["% of purchase rows"], "s-", label="purchase rows")
ax[0].set_xscale("log"); ax[0].axvline(BOT_EVENTS, color="k", ls=":"); ax[0].set_xlabel("flag visitors with at least this many events"); ax[0].set_ylabel("% of the whole log removed"); ax[0].legend(); ax[0].set_title("What each threshold removes")
ax[1].plot(sens.threshold, sens.visitors, "o-", color="#c0504d"); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].axvline(BOT_EVENTS, color="k", ls=":"); ax[1].set_xlabel("threshold (events)"); ax[1].set_ylabel("visitors flagged"); ax[1].set_title("How many visitors")
r = sens[sens.threshold == BOT_EVENTS].iloc[0] if (sens.threshold == BOT_EVENTS).any() else sens.iloc[-1]
rep.fig(fig, "bot_threshold", f"At the chosen threshold of {int(r.threshold)} events, {int(r.visitors)} visitors ({r['% of visitors']:.3f}% of visitors) are set aside. They own {r['% of events']:.1f}% of events and {r['% of purchase rows']:.1f}% of purchase rows, so the rule {'removes more purchases than events (they buy a lot)' if r['% of purchase rows'] > r['% of events'] else 'removes fewer purchases than events'}. The curves keep rising as the threshold falls, so there is no sharp cliff and the threshold is a judgement call; part 2 tests the choice.", "3. Abnormal visitors")
verdict("H4", r["% of visitors"] < .1 and r["% of purchase rows"] > r["% of events"], f"{r['% of visitors']:.3f}% of visitors (guess: under 0.1%), {r['% of events']:.1f}% of events and {r['% of purchase rows']:.1f}% of purchase rows (guess: purchase share above event share).")
rep.result("abnormal visitor threshold (events)", BOT_EVENTS); rep.result("abnormal visitors", int(r.visitors)); rep.result("abnormal share of purchase rows %", float(r["% of purchase rows"]))

# %%
edges = [0, 1, 9] + [e for e in (99,) if e < BOT_EVENTS - 1] + [BOT_EVENTS - 1, 10**9]
labs = ["1"] + [f"{edges[i]+1}-{edges[i+1]}" for i in range(1, len(edges) - 2)] + [f"{BOT_EVENTS}+"]
us["bucket"] = pd.cut(us.n, edges, labels=labs)
g = us.groupby("bucket", observed=True).agg(visitors=("n", "size"), events=("n", "sum"), views=("views", "sum"), carts=("carts", "sum"), buys=("buys", "sum"),
                                              items=("items", "sum"), gap=("median_gap_s", "median"))
g["cart per 100 views"] = 100 * g.carts / g.views; g["buy per 100 views"] = 100 * g.buys / g.views; g["distinct items per event"] = g["items"] / g.events
display(g.round(2))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
for a_, c, t in zip(ax, ["cart per 100 views", "buy per 100 views", "distinct items per event"], ["Cart adds per 100 views", "Purchases per 100 views", "Distinct items per event"]):
    a_.bar(g.index.astype(str), g[c], color=["#4c78a8"] * (len(g) - 1) + ["#c0504d"]); a_.set_title(t); a_.set_xlabel("events per visitor")
last = g.index[-1]
rep.fig(fig, "bot_vs_rest", f"The heaviest group ({last} events) adds {g['cart per 100 views'].iloc[-1]:.1f} items to the cart and buys {g['buy per 100 views'].iloc[-1]:.1f} per 100 views, against {g['cart per 100 views'].iloc[:-1].median():.1f} and {g['buy per 100 views'].iloc[:-1].median():.1f} for the other groups (median of group rates). Their distinct items per event is {g['distinct items per event'].iloc[-1]:.2f} against {g['distinct items per event'].iloc[:-1].median():.2f}. {('They behave differently from ordinary shoppers, which supports treating heavy visitors separately.' if str(last).endswith('+') else 'This group is below the threshold and is kept; it is shown only to see where behaviour starts to change.') if abs(g['buy per 100 views'].iloc[-1] - g['buy per 100 views'].iloc[:-1].median()) > .5 * g['buy per 100 views'].iloc[:-1].median() else 'Their rates look close to ordinary groups, so any rule here rests on volume alone.'}", "3. Abnormal visitors")

# %%
gaps = dd.sort_values(["user", "ts"]).assign(g=lambda d: d.groupby("user").ts.diff().dt.total_seconds()).dropna(subset=["g"])
gaps["abn"] = gaps.user.map(us.n).ge(BOT_EVENTS)
fig, ax = plt.subplots(figsize=(8, 3.5))
bins = np.logspace(-1, 6, 60)
share = lambda s: np.full(len(s), 1 / len(s))   # share of that group's pauses per bin; a density would squash the long pauses on log bins
ax.hist(gaps.g[~gaps.abn].clip(.1), bins=bins, alpha=.6, weights=share(gaps.g[~gaps.abn]), label="ordinary visitors", color="#4c78a8")
if gaps.abn.any(): ax.hist(gaps.g[gaps.abn].clip(.1), bins=bins, alpha=.6, weights=share(gaps.g[gaps.abn]), label=f"{BOT_EVENTS}+ events", color="#c0504d")
ax.set_xscale("log"); ax.set_xlabel("seconds since the same visitor's previous event"); ax.set_ylabel("share of that group's pauses"); ax.legend(); ax.set_title("Pauses between events")
mo, mb = gaps.g[~gaps.abn].median(), (gaps.g[gaps.abn].median() if gaps.abn.any() else np.nan)
rep.fig(fig, "gap_by_visitor_type", f"The median pause between a visitor's events is {mo:.0f} s for ordinary visitors" + (f" and {mb:.0f} s for the heavy group, {'much shorter, as a program or a very fast user would show' if mb < mo / 3 else 'not much shorter'}." if gaps.abn.any() else "; there is no heavy group in this data so no comparison."), "3. Abnormal visitors")

# %% [markdown]
# ## 7. Sessions
# **Why:** one visit is the natural unit for "people who looked at this also looked at that". The pause rule decides what counts as one visit, so I check how sensitive the session count is to that rule.

# %%
d2 = ev.sort_values(["user", "ts"]); pause = d2.groupby("user").ts.diff().dt.total_seconds().dropna() / 60
gs = [1, 5, 10, 15, 30, 60, 120, 480]
ns = [len(uv) + int((pause > g_).sum()) for g_ in gs]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(pause.clip(.01, 60 * 24 * 30), bins=np.logspace(-2, 4.7, 70), color="#4c78a8"); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].axvline(GAP_MIN, color="k", ls=":")
ax[0].set_xlabel("minutes between a visitor's consecutive events"); ax[0].set_ylabel("pauses"); ax[0].set_title("Pause lengths")
ax[1].plot(gs, ns, "o-"); ax[1].set_xscale("log"); ax[1].axvline(GAP_MIN, color="k", ls=":"); ax[1].set_xlabel("pause that ends a session (minutes)"); ax[1].set_ylabel("sessions"); ax[1].set_title("Session count against the rule")
i30 = gs.index(30)
rep.fig(fig, "session_gap_choice", f"{100*(pause <= GAP_MIN).mean():.0f}% of pauses are {GAP_MIN} minutes or shorter. Moving the rule from 15 to 60 minutes changes the number of sessions from {ns[gs.index(15)]:,} to {ns[gs.index(60)]:,} ({100*(ns[gs.index(15)]-ns[gs.index(60)])/ns[gs.index(15)]:.0f}% fewer), so the answer is {'fairly stable' if (ns[gs.index(15)]-ns[gs.index(60)])/ns[gs.index(15)] < .15 else 'sensitive'} to that choice. I use {GAP_MIN} minutes, a common web-analytics default.", "4. Sessions")
rep.result("sessions", int(ss.shape[0]))

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
ax[0].hist(ss.n.clip(upper=40), bins=np.arange(1, 42), color="#4c78a8"); ax[0].set_yscale("log"); ax[0].set_xlabel("events in the session (40 = 40 or more)"); ax[0].set_title("Session length")
ax[1].hist(ss.minutes.clip(.01, 600), bins=np.logspace(-2, 2.8, 50), color="#f58518"); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("minutes from first to last event"); ax[1].set_title("Session duration")
ax[2].hist(ss["items"].clip(upper=30), bins=np.arange(1, 32), color="#54a24b"); ax[2].set_yscale("log"); ax[2].set_xlabel("distinct items in the session (30 = 30 or more)"); ax[2].set_title("Items per session")
rep.fig(fig, "session_shapes", f"{len(ss):,} sessions. The median session has {ss.n.median():.0f} event(s) and {ss['items'].median():.0f} distinct item(s); 90% have {ss.n.quantile(.9):.0f} events or fewer and the longest has {ss.n.max():,}. {100*(ss['items'] >= 2).mean():.0f}% of sessions touch two or more different items, and only those can teach a model which items go together.", "4. Sessions")
verdict("H5", ss.n.median() <= 2 and ss.n.quantile(.9) < 10, f"median {ss.n.median():.0f} events (guess: 2 or fewer), 90th percentile {ss.n.quantile(.9):.0f} (guess: under 10).")
rep.result("sessions with 2+ distinct items %", float(100 * (ss["items"] >= 2).mean()))

# %%
b = pd.cut(ss["items"], [0, 1, 2, 4, 9, 10**6], labels=["1", "2", "3-4", "5-9", "10+"])
r_ = ss.groupby(b, observed=True).agg(n=("n", "size"), cart=("carts", lambda x: (x > 0).mean()), buy=("buys", lambda x: (x > 0).mean()))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
w = .38; xs = np.arange(len(r_))
ax.bar(xs - w/2, 100 * r_.cart, w, label="has a cart add", color="#f58518"); ax.bar(xs + w/2, 100 * r_.buy, w, label="has a purchase", color="#54a24b")
ax.set_xticks(xs); ax.set_xticklabels(r_.index.astype(str)); ax.set_xlabel("distinct items in the session"); ax.set_ylabel("% of sessions"); ax.legend(); ax.set_title("Bigger sessions, more carts and buys?")
rho = stats.spearmanr(ss["items"], ss.carts > 0)[0]
rep.fig(fig, "session_size_vs_conversion", f"Sessions with 10 or more items have a cart add {100*r_.cart.iloc[-1]:.1f}% of the time against {100*r_.cart.iloc[0]:.1f}% for single-item sessions. The rank correlation between items per session and having a cart add is {rho:.2f}.", "4. Sessions")
verdict("H9", rho > .1, f"rank correlation {rho:.2f} (guess: above 0.1).")

# %% [markdown]
# ## 8. Look before you buy, and how long it takes
# **Why:** if buyers nearly always view the item first, "what did you look at" is a strong clue for "what will you buy", and reminding them of items they viewed may beat any new suggestion. The time between first view and purchase tells me how long a prediction window should be.

# %%
fv = ev[ev.ev == 0].groupby(["user", "item"]).ts.min().rename("t_view"); fb = ev[ev.ev == 2].groupby(["user", "item"]).ts.min().rename("t_buy")
j = pd.concat([fb, fv], axis=1, join="inner"); j = j[j.t_view <= j.t_buy]
share_seen = len(j) / max(len(fb), 1)
dt = (j.t_buy - j.t_view).dt.total_seconds() / 86400
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].bar(["viewed same item first", "no earlier view"], [len(j), len(fb) - len(j)], color=["#54a24b", "#c0504d"]); ax[0].set_ylabel("(visitor, item) purchases"); ax[0].set_title("Purchases with an earlier view")
ax[1].hist(dt.clip(upper=60), bins=60, color="#54a24b"); ax[1].set_yscale("log"); ax[1].set_xlabel("days from first view to purchase (60 = 60 or more)"); ax[1].set_title("Time to buy")
rep.fig(fig, "view_before_buy", f"{100*share_seen:.0f}% of {len(fb):,} (visitor, item) purchases follow an earlier view of the same item. Among those, the median wait from first view to purchase is {dt.median():.2f} days and {100*(dt <= 1).mean():.0f}% buy within a day. For a purchase test I should therefore check how much of the score comes from items the visitor already saw.", "5. Behaviour before buying")
verdict("H6", share_seen >= .5, f"{100*share_seen:.0f}% of purchases follow a view of the same item (guess: at least 50%).")
verdict("H10", dt.median() < 1, f"median {dt.median():.2f} days (guess: under 1 day).")
rep.result("purchases preceded by a view %", float(100 * share_seen)); rep.result("median days view to buy", float(dt.median()))

# %%
vv = ev[ev.ev == 0].groupby(["user", "item"]).size(); rep_share = (vv > 1).mean()
fig, ax = plt.subplots(figsize=(7, 3.3))
ax.bar(vv.clip(upper=8).value_counts().sort_index().index.astype(str).str.replace("8", "8+"), vv.clip(upper=8).value_counts().sort_index().values, color="#4c78a8"); ax.set_yscale("log")
ax.set_xlabel("times the same visitor viewed the same item"); ax.set_ylabel("(visitor, item) pairs"); ax.set_title("Repeat views")
rep.fig(fig, "repeat_views", f"{100*rep_share:.1f}% of (visitor, item) view pairs are repeats, and the most any visitor viewed one item is {int(vv.max())} times. Part 2 therefore decides carefully whether to recommend items a visitor has already seen.", "5. Behaviour before buying")

# %% [markdown]
# ## 9. What changes over time
# **Why:** the exam will ask about the future. Brand-new items and brand-new visitors make that hard, and I want to see how common they are before choosing the split.

# %%
first_item = ev.groupby("item").ts.min(); first_user = ev.groupby("user").ts.min()
end = ev.ts.max(); last3 = end - pd.Timedelta(days=21)
act = ev[ev.ts >= last3]
vi = act[act.ev == 0]
new_item_share = (vi.item.map(first_item) >= last3).groupby(vi.item).first().mean() if len(vi) else np.nan
new_user_share = (act.user.map(first_user) >= last3).groupby(act.user).first().mean()
wk2 = ev.assign(week=ev.ts.dt.to_period("W").dt.start_time)
ni = wk2.assign(new=wk2.item.map(first_item).dt.to_period("W").dt.start_time == wk2.week).groupby("week").new.mean()
nu = wk2.assign(new=wk2.user.map(first_user).dt.to_period("W").dt.start_time == wk2.week).groupby("week").new.mean()
ni, nu = (ni.iloc[1:-1], nu.iloc[1:-1]) if len(ni) > 4 else (ni, nu)
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(ni.index, 100 * ni, "o-", label="events on items first seen that week"); ax.plot(nu.index, 100 * nu, "s-", label="events by visitors first seen that week")
ax.set_ylabel("% of the week's events"); ax.legend(); ax.set_title("New items and new visitors keep arriving"); ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator()); ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
rep.fig(fig, "churn_over_time", f"In a typical week {100*ni.mean():.0f}% of events are on items first seen that week and {100*nu.mean():.0f}% are by visitors first seen that week. In the last 3 weeks, {100*new_item_share:.0f}% of the viewed items and {100*new_user_share:.0f}% of the active visitors are new. A model trained on the past cannot say anything about these.", "6. Change over time")
verdict("H7", new_item_share >= .15, f"{100*new_item_share:.0f}% of items viewed in the last 3 weeks were new (guess: at least 15%).")
verdict("H8", new_user_share >= .5, f"{100*new_user_share:.0f}% of the visitors active in the last 3 weeks were new (guess: at least 50%).")
rep.result("new items share last 3 weeks %", float(100 * new_item_share)); rep.result("new visitors share last 3 weeks %", float(100 * new_user_share))

# %%
age = (ev.ts - ev.item.map(first_item)).dt.total_seconds() / 86400
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(age[ev.ev == 0].clip(upper=140), bins=70, color="#4c78a8", alpha=.7, density=True, label="views"); 
if (ev.ev == 2).any(): ax.hist(age[ev.ev == 2].clip(upper=140), bins=70, color="#54a24b", alpha=.6, density=True, label="purchases")
ax.set_yscale("log"); ax.set_xlabel("days since the item was first seen in the log"); ax.set_ylabel("share of events"); ax.legend(); ax.set_title("How old is the item when it is viewed or bought")
rep.fig(fig, "item_age_at_event", f"The median item is {age[ev.ev == 0].median():.0f} days old when viewed and {age[ev.ev == 2].median() if (ev.ev == 2).any() else float('nan'):.0f} days old when bought, measured from its first appearance in this log (items already alive when the log starts look young). {100*(age[ev.ev == 0] < 1).mean():.0f}% of views happen on the item's first day in the log.", "6. Change over time")

# %% [markdown]
# ## 10. Weekday and category
# **Why:** two quick checks that decide later groupings: does buying behaviour change across the week, and how is the shop split into categories?

# %%
wd = ev.assign(dow=ev.ts.dt.dayofweek).groupby("dow").agg(v=("ev", lambda x: (x == 0).sum()), b=("ev", lambda x: (x == 2).sum()))
rate = 100 * wd.b / wd.v
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rate.reindex(range(7)).values, color="#54a24b"); ax.set_ylabel("purchases per 100 views"); ax.set_title("Buying rate by weekday")
rep.fig(fig, "weekday_buy_rate", f"The buying rate ranges from {rate.min():.2f} ({['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(rate.idxmin())]}) to {rate.max():.2f} ({['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(rate.idxmax())]}) purchases per 100 views, a spread of {100*(rate.max()-rate.min())/rate.mean():.0f}% of the average. A 21-day window contains every weekday three times, so weekday effects average out in the exam.", "6. Change over time")

# %%
ic, parent, root = load_categories()
cat_ev = ev.assign(root=ev.item.map(root))
cv = cat_ev.groupby("root").agg(events=("ev", "size"), items=("item", "nunique"), buys=("ev", lambda x: (x == 2).sum())).sort_values("events", ascending=False)
unk = cat_ev.root.isna().mean()
top = cv.head(12)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].barh(top.index.astype(int).astype(str)[::-1], top.events.values[::-1], color="#b279a2"); ax[0].set_xlabel("events"); ax[0].set_ylabel("top-level category id"); ax[0].set_title("Events per top-level category"); ax[0].xaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
ax[1].barh(top.index.astype(int).astype(str)[::-1], (100 * top.buys / top.events).values[::-1], color="#54a24b"); ax[1].set_xlabel("purchase rows per 100 events"); ax[1].set_title("Buying rate per category")
rep.fig(fig, "root_categories", f"{len(cv):,} top-level categories cover the events; the 12 biggest hold {100*top.events.sum()/cv.events.sum():.0f}% of them and {100*unk:.1f}% of events are on items with no category. Buying rates in the 12 biggest range from {(100*top.buys/top.events).min():.2f} to {(100*top.buys/top.events).max():.2f} per 100 events. {'SMOKE MODE: categories are synthetic here.' if SMOKE else ''}", "6. Change over time")

# %% [markdown]
# ## Scoreboard of my guesses
# **Why:** an honest tally. A wrong guess tells me something new about the data.

# %%
sc = pd.DataFrame(HYP, columns=["hypothesis", "confirmed"]); display(sc)
rep.result("hypotheses confirmed", f"{int(sc.confirmed.sum())} of {len(sc)}")
print(f"{int(sc.confirmed.sum())} of {len(sc)} guesses confirmed; wrong: {', '.join(sc[~sc.confirmed].hypothesis) or 'none'}")

# %% [markdown]
# ## Decisions carried to part 2
# * Clean table cached to `data/clean.parquet` (exact duplicates removed; abnormal visitors set aside; sessions with a 30-minute pause rule).
# * The abnormal-visitor rule and the session rule are judgement calls with measured costs above. Part 2 trains with and without the abnormal visitors, and tries other session gaps.
# * Purchases are rare, so the exam is run separately for views, cart adds and purchases.
