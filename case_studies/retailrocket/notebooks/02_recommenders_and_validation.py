# %% [markdown]
# # Retailrocket, part 2: build the recommenders and test them on the next few weeks
#
# **The question.** Which simple recommender gives the best list of items, judged on what visitors actually did in the weeks after the model was built?
#
# **The split is the whole point.** A recommender is used on the future. So I cut the log by time:
# * **Train**: everything before the validation window. The models learn only from this.
# * **Validation**: the next 21 days. I compare models and tune settings here.
# * **Exam**: the last 21 days. It stays sealed until part 3. This notebook never reads an event from the exam window (it asserts that).
#
# **The models, all written by hand on sparse matrices, no recommender library**
# 1. **Most popular**: everybody gets the items with the most events overall. **Popular last N days**: the same, counted over the most recent days only.
# 2. **Co-visit** ("people who viewed this also viewed"): count how many sessions contain both items.
# 3. **Item-item cosine**: the same idea measured with a similarity score that discounts pairs of very popular items.
# 4. **SVD factors**: squeeze the visitor-by-item table into a few hidden "taste" dimensions with a truncated SVD (a quick stand-in for the alternating-least-squares method used on implicit data).
# 5. **Next item**: count which item tends to follow which inside a session, and use the visitor's last item.
# 6. **Random items** and **own recent items** as reference points.
#
# **Words I use**
# * **Hit rate at k (hit@k)**: the share of visitors for whom at least one item they later wanted is in the top k of the list. Simple, and easy to explain to a shop owner.
# * **Recall at k**: of all the items a visitor later wanted, the share that appeared in the top k.
# * **MRR (mean reciprocal rank)**: 1 divided by the position of the first good item (so first place scores 1, second place 0.5, nothing in the top 20 scores 0), averaged over visitors.
# * **Coverage**: the share of the whole catalogue that ever gets recommended to anyone. Low coverage means the model keeps pushing the same few items.
# * **Popularity bias**: how popular the recommended items are. I measure the average popularity percentile of the top 10 (1.0 is the most popular item in the shop).
# * **Warm visitor**: someone with at least one earlier event the model knows. **Cold visitor**: nothing is known, so every model can only show its fallback list (the most popular items).
# * **Bootstrap range**: redraw the visitors with replacement 200 times and recompute the number each time. The 2.5th to 97.5th percentile is the 95% range. If two models' ranges overlap, the gap between them may be luck.

# %%
import sys, pathlib, warnings, time, textwrap
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, recs as R, evalrec as E, viz as V
from data import SMOKE, BOOT, EVAL_USERS, WEIGHTS, load_events, load_clean, split_times, between, clean, add_sessions
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/retailrocket_smoke" if SMOKE else PROJ)
KS = E.KS; MIN_N = 1 if SMOKE else 30          # a group with fewer visitors than this is skipped with a printed note
SWEEP_USERS = 1500 if SMOKE else 5000            # tuning uses a sample of validation visitors for speed
FIT_SEC = {}
def fit(model, ctx):
    t = time.time(); model.fit(ctx); FIT_SEC[model.name] = FIT_SEC.get(model.name, 0) + time.time() - t; return model
with stage("load", 900): ev = load_clean()
sp_ = split_times(ev)
dev = ev[ev.ts < sp_["exam_start"]]
assert dev.ts.max() < sp_["exam_start"], "exam window leaked into development"
train = dev[dev.ts < sp_["valid_start"]]; valid = between(dev, sp_["valid_start"], sp_["exam_start"])
ctx = R.Ctx(train, sp_["valid_start"])
print(f"train {len(train):,} events | validation {len(valid):,} events | catalogue {ctx.n_items:,} items | exam window untouched ({(ev.ts >= sp_['exam_start']).sum():,} events sealed)")

# %% [markdown]
# ## 1. The split, drawn
# **Why:** a picture of the cut makes it obvious which events a model may and may not see.

# %%
per_day = ev.groupby(ev.ts.dt.normalize()).size()
fig, ax = plt.subplots(figsize=(11, 3.4))
for lo, hi, c, lab in [(sp_["start"], sp_["valid_start"], "#4c78a8", "train"), (sp_["valid_start"], sp_["exam_start"], "#f58518", "validation"), (sp_["exam_start"], sp_["end"] + pd.Timedelta(days=1), "#c0504d", "exam (sealed)")]:
    s = per_day[(per_day.index >= lo.normalize()) & (per_day.index < hi)]; ax.bar(s.index, s.values, color=c, label=lab, width=1.0)
ax.set_ylabel("events per day"); ax.legend(); ax.set_title("Train, validation and exam windows"); ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator()); ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
tr_days = (sp_["valid_start"] - sp_["start"]).days
rep.fig(fig, "time_split", f"Train covers {tr_days} days ({len(train):,} events), validation {D.WINDOW_DAYS} days ({len(valid):,} events) and the sealed exam the last {D.WINDOW_DAYS} days ({int((ev.ts >= sp_['exam_start']).sum()):,} events). The validation and exam windows hold {100*len(valid)/len(ev):.0f}% and {100*(ev.ts >= sp_['exam_start']).mean():.0f}% of the cleaned log.", "7. Time split and cold start")

# %% [markdown]
# ## 2. Who and what is new in the validation window? (cold start, counted separately)
# **Why:** a model can only recommend items it has seen, and can only personalise for visitors it has seen. If many of the future visitors and items are new, there is a ceiling on any score, and I should know it before judging models.

# %%
tr_users = np.unique(train.user.values)
cs = {}
for kind in ("view", "cart", "buy"):
    w = valid[valid.ev == E.KIND[kind]]
    pairs = w[["user", "item"]].drop_duplicates()
    inc = ctx.vocab.index(pairs.item.values) >= 0
    users = pd.Series(w.user.unique()); warm = users.isin(tr_users).mean() if len(users) else np.nan
    cs[kind] = {"pairs": len(pairs), "in catalogue %": 100 * inc.mean() if len(pairs) else np.nan, "visitors": len(users), "warm visitors %": 100 * warm}
cs = pd.DataFrame(cs).T; display(cs.round(1))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4))
ax[0].bar(cs.index, cs["in catalogue %"], color="#4c78a8"); ax[0].set_ylim(0, 100); ax[0].set_ylabel("% of (visitor, item) pairs"); ax[0].set_title("Item is in the training catalogue")
ax[1].bar(cs.index, cs["warm visitors %"], color="#54a24b"); ax[1].set_ylim(0, 100); ax[1].set_ylabel("% of visitors"); ax[1].set_title("Visitor has earlier events")
for a_ in ax: a_.set_xlabel("what the visitor did in the validation window")
rep.fig(fig, "cold_start_ceiling", f"For views, {cs.loc['view','in catalogue %']:.0f}% of the (visitor, item) pairs in the validation window are on items that existed in training, so no model can score above that ceiling; for purchases the figure is {cs.loc['buy','in catalogue %']:.0f}%. Only {cs.loc['view','warm visitors %']:.0f}% of the visitors who viewed something had been seen before, and {cs.loc['buy','warm visitors %']:.0f}% of the buyers. Everyone else is a cold start and gets only the fallback list.", "7. Time split and cold start")
rep.result("val warm visitors % (views)", float(cs.loc["view", "warm visitors %"])); rep.result("val items in catalogue % (views)", float(cs.loc["view", "in catalogue %"]))

# %% [markdown]
# ## 3. What counts as a hit?
# **Why this matters most:** "success" can mean several things, and the winner can change with the definition.
# * **View target**: the visitor looks at the item in the next 21 days. Plentiful, so the score is stable, but a view is a weak signal.
# * **Cart target**: the visitor adds the item to the cart.
# * **Buy target**: the visitor buys it. This is what the shop earns from, but there are few of them.
#
# In every case I count only items the visitor had **not touched before** the window, and I never recommend items they already touched. Recommending something already seen is easy to score and tells the shop little. How much I give up by this rule is measured next.

# %%
es = {k: E.build_eval(ctx, valid, k, exclude_seen=True) for k in ("view", "cart", "buy")}
es_seen = {k: E.build_eval(ctx, valid, k, exclude_seen=False) for k in ("view", "cart", "buy")}
st = pd.DataFrame({k: v.stats for k, v in es.items()}).T; display(st)
seen_share = {}
for k, v in es_seen.items():
    w_ = v.warm
    tot = int(v.R[w_].nnz); rep_ = int(v.R[w_].multiply(v.Seen[w_] > 0).nnz) if tot else 0
    seen_share[k] = 100 * rep_ / tot if tot else np.nan
fig, ax = plt.subplots(figsize=(6.5, 3.3))
ax.bar(list(seen_share), list(seen_share.values()), color=["#4c78a8", "#f58518", "#54a24b"]); ax.set_ylim(0, 100); ax.set_ylabel("% of target pairs"); ax.set_title("Targets the warm visitor had already touched before")
for i, (k, v) in enumerate(seen_share.items()): ax.text(i, 0 if np.isnan(v) else v, "n/a" if np.isnan(v) else f"{v:.0f}%", ha="center", va="bottom")
rep.fig(fig, "seen_share", f"Among warm visitors, {seen_share['view']:.0f}% of what they view, {seen_share['cart']:.0f}% of what they add to the cart and {seen_share['buy']:.0f}% of what they buy is an item they had already touched before the window. {'Purchases lean on earlier interest far more than views do' if seen_share['buy'] > seen_share['view'] + 10 else 'The three targets repeat to a similar degree'}, which is why I keep the strict 'new item' rule for the headline and test the relaxed rule separately.", "8. What counts as a hit")
rep.result("val warm visitors scored (view)", int(es["view"].warm.sum())); rep.result("val warm visitors scored (buy)", int(es["buy"].warm.sum()))

# %% [markdown]
# ## 4. Dumb baselines first
# **Why:** a model only means something against simple rules. If "show the 10 most popular items" is hard to beat, then I should know.

# %%
base = [R.RandomItems(), R.Popular(), R.Popular(7)]
for m in base: fit(m, ctx)
res = {m.name: E.score_model(m, es["view"], ctx) for m in base}
tab = E.table(res, es["view"].warm, BOOT)
display(tab[tab.metric == "hit"].pivot(index="model", columns="k", values="mean").round(4))
fig, ax = plt.subplots(figsize=(8.5, 3.6)); V.grouped_ci(ax, tab, "hit"); ax.set_ylabel("hit rate (views, warm visitors)"); ax.set_title("Baselines: hit rate with 95% bootstrap ranges")
bm, bv = V.best(tab, "hit", 10)
rep.fig(fig, "baselines_hit", f"On {int(es['view'].warm.sum()):,} warm visitors the best simple rule is '{bm}' with hit@10 {bv:.3f} (random items score {V.get(tab, 'Random items', 'hit', 10):.3f}). Counting popularity over the recent days{' beats' if V.get(tab, 'Popular last 7 days', 'hit', 10) > V.get(tab, 'Most popular', 'hit', 10) else ' does not beat'} all-time popularity ({V.get(tab, 'Popular last 7 days', 'hit', 10):.3f} against {V.get(tab, 'Most popular', 'hit', 10):.3f}).", "9. Baselines")

# %%
days = [1, 3, 7, 14, 28, 56]
rows = []
for d_ in days:
    m = fit(R.Popular(d_), ctx); r = E.score_model(m, es["view"], ctx); b = E.boot_means({"h": r["pu"]["hit10"]}, es["view"].warm, BOOT)["h"]
    rows.append((d_, *b, r["beyond"]["coverage10"]))
sw = pd.DataFrame(rows, columns=["days", "m", "lo", "hi", "cov"])
fig, ax = plt.subplots(figsize=(6.5, 3.4)); ax.errorbar(sw.days, sw.m, yerr=V.ci_err(sw.m, sw.lo, sw.hi), fmt="o-", capsize=3); ax.set_xscale("log"); ax.set_xticks(days); ax.set_xticklabels(days)
ax.set_xlabel("count popularity over the last N days of training"); ax.set_ylabel("hit@10 (views)"); ax.set_title("How recent should 'popular' be?")
bi = int(sw.m.idxmax()); width = float(((sw.hi - sw.lo) / 2).mean())
rep.fig(fig, "recent_popular_window", f"Best window is {int(sw.days[bi])} day(s) with hit@10 {sw.m[bi]:.3f}; the worst is {int(sw.days[int(sw.m.idxmin())])} day(s) at {sw.m.min():.3f}. The gap of {sw.m.max()-sw.m.min():.3f} is {'larger' if sw.m.max()-sw.m.min() > width else 'smaller'} than the typical half-width of a 95% range ({width:.3f}), so the window choice {'matters' if sw.m.max()-sw.m.min() > width else 'may not matter'}.", "9. Baselines")
rep.result("best popular window days", int(sw.days[bi]))

# %% [markdown]
# ## 5. All the recommenders, side by side on validation
# **Why:** same visitors, same targets, same top-k rule for every model. Each model uses the visitor's last 20 distinct items (newest weighted most) as the question it answers.

# %%
cv_ = fit(R.CoVisit(), ctx); co = fit(R.ItemCosine(), ctx); sv = fit(R.SVDRec(32), ctx); nx = fit(R.NextItem(), ctx)
models = base + [cv_, co, sv, nx]
print({k: round(v, 1) for k, v in FIT_SEC.items()})
res_v = {m.name: E.score_model(m, es["view"], ctx) for m in models}
tab_v = E.table(res_v, es["view"].warm, BOOT)
display(tab_v[tab_v.k.isin([10])].pivot(index="model", columns="metric", values="mean").round(4))
fig, ax = plt.subplots(figsize=(11, 3.8)); V.grouped_ci(ax, tab_v, "hit"); ax.set_ylabel("hit rate (views)"); ax.set_title("Hit rate at k = 5, 10, 20 (validation, warm visitors, 95% bootstrap ranges)")
nm = int(es["view"].warm.sum()); top, tv = V.best(tab_v, "hit", 10); runner, rv = V.best(tab_v, "hit", 10, exclude=(top,))
rep.fig(fig, "models_hit_at_k", f"On {nm:,} warm visitors the best model at k = 10 is '{top}' (hit@10 {tv:.3f}); the runner-up is '{runner}' ({rv:.3f}). Their 95% ranges {'overlap, so the order may be luck' if V.overlap(tab_v, top, runner, 'hit', 10) else 'do not overlap, so the gap is larger than the sampling noise'}. The best simple baseline scores {V.best(tab_v, 'hit', 10, exclude=[m.name for m in models[3:]])[1]:.3f}.", "10. Model comparison")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.7))
V.grouped_ci(ax[0], tab_v, "recall"); ax[0].set_ylabel("recall (share of wanted items found)"); ax[0].set_title("Recall at k")
t = tab_v[(tab_v.metric == "mrr")].set_index("model").reindex([m.name for m in models])
ax[1].bar(range(len(t)), t["mean"], yerr=V.ci_err(t["mean"], t.low, t.high), capsize=2, color="#b279a2"); ax[1].set_xticks(range(len(t))); ax[1].set_xticklabels([V.short(m, 10) for m in t.index], fontsize=7); ax[1].set_title("MRR (top 20)")
mr, mrv = V.best(tab_v, "mrr", 20); rc, rcv = V.best(tab_v, "recall", 10)
rep.fig(fig, "models_recall_mrr", f"Best recall@10 is '{rc}' at {rcv:.3f}, best MRR is '{mr}' at {mrv:.3f}. {'Both metrics crown the same model.' if rc == mr else 'The two metrics crown different models, which is possible because recall rewards finding many wanted items and MRR rewards a good first one.'} MRR is averaged over every visitor, including those with no hit in the top 20 (they score 0), so a value like {mrv:.3f} is small mainly because most visitors have no hit.", "10. Model comparison")

# %%
b_ = pd.DataFrame({m.name: {"coverage": res_v[m.name]["beyond"]["coverage10"], "pop": res_v[m.name]["beyond"]["pop_pct10"], "top1": res_v[m.name]["beyond"]["top1pct_share10"],
                            "hit": V.get(tab_v, m.name, "hit", 10)} for m in models}).T
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
ax[0].scatter(100 * b_.coverage, b_.hit, s=60, color="#4c78a8")
OFF = [(-6, -4, "right"), (-6, 7, "right"), (6, -8, "left")]  # the three best points sit close together; by coverage order their labels go left, up-left and right
for i_, (n_, r_) in enumerate(pd.concat([b_.nlargest(3, "hit").sort_values("coverage"), b_.drop(b_.nlargest(3, "hit").index)]).iterrows()): ox_, oy_, ha_ = OFF[i_] if i_ < 3 else (4, 3, "left"); ax[0].annotate(V.short(n_, 18), (100 * r_.coverage, r_.hit), fontsize=7, xytext=(ox_, oy_), textcoords="offset points", ha=ha_)
ax[0].set_xscale("symlog", linthresh=.1); ax[0].set_xticks([.1, 1, 10]); ax[0].set_xticklabels(["0.1", "1", "10"]); fig.subplots_adjust(wspace=.7); ax[0].set_xlabel("catalogue coverage at k=10 (% of items ever recommended, log-ish)"); ax[0].set_ylabel("hit@10"); ax[0].set_title("Accuracy against coverage"); ax[0].set_ylim(top=b_.hit.max() * 1.18)
ax[1].barh([V.short(i, 22) for i in b_.index][::-1], b_["pop"].values[::-1], color="#c0504d"); ax[1].set_xlim(0, 1); ax[1].set_xlabel("popularity percentile of the top 10 (1 = most popular)"); ax[1].set_title("Popularity bias")
real = b_.drop(index="Random items", errors="ignore"); bh = b_.hit.idxmax()
rep.fig(fig, "coverage_and_popularity_bias", f"'{real.coverage.idxmax()}' reaches the widest coverage among the non-random models ({100*real.coverage.max():.2f}% of the catalogue). Every non-random model recommends items from the very top of the popularity ranking (average percentile {real['pop'].min():.2f} to {real['pop'].max():.2f}), so this scale hardly separates them; coverage tells them apart better. The most accurate model, '{bh}', covers {100*b_.coverage[bh]:.2f}% of the catalogue (average popularity percentile {b_['pop'][bh]:.2f}).", "10. Model comparison")
rep.result("val best model hit@10 (views)", float(tv)); rep.result("val best model (views)", top)
rep.result("val hit10 by model", {m.name: V.get(tab_v, m.name, "hit", 10) for m in models})

# %% [markdown]
# ## 6. Views against purchases: does the winner change?
# **Why:** a model trained and judged on views may do worse on what earns money. I score the same models on the purchase target for the same visitors' behaviour.

# %%
if es["buy"].warm.sum() >= MIN_N:
    res_b = {m.name: E.score_model(m, es["buy"], ctx) for m in models}
    tab_b = E.table(res_b, es["buy"].warm, BOOT)
    ordr = [m.name for m in models]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for a_, tb, nm_, ttl in [(ax[0], tab_v, int(es["view"].warm.sum()), "View target"), (ax[1], tab_b, int(es["buy"].warm.sum()), "Buy target")]:
        t = tb[(tb.metric == "hit") & (tb.k == 10)].set_index("model").reindex(ordr)
        a_.bar(range(len(t)), t["mean"], yerr=V.ci_err(t["mean"], t.low, t.high), capsize=2, color="#4c78a8" if ttl[0] == "V" else "#54a24b"); a_.set_xticks(range(len(t))); a_.set_xticklabels([V.short(m, 10) for m in t.index], fontsize=7)
        a_.set_title(f"{ttl}: hit@10 (n = {nm_:,} warm visitors)")
    wv, _ = V.best(tab_v, "hit", 10); wb, wbv = V.best(tab_b, "hit", 10)
    mv = tab_v[(tab_v.metric == "hit") & (tab_v.k == 10)].set_index("model")["mean"].reindex(ordr); mb = tab_b[(tab_b.metric == "hit") & (tab_b.k == 10)].set_index("model")["mean"].reindex(ordr)
    rho_vb = stats.spearmanr(mv, mb)[0]
    rep.fig(fig, "views_vs_buys", f"The winner on views is '{wv}' and the winner on purchases is '{wb}' (hit@10 {wbv:.3f} on {int(es['buy'].warm.sum()):,} buying visitors). {'They are different models.' if wv != wb else 'It is the same model.'} The rank correlation between the two model orderings is {rho_vb:.2f}. Purchases give much wider ranges because few visitors buy, so a purchase gap needs the bootstrap range before it is believed.", "8. What counts as a hit")
    rep.result("val winner views", wv); rep.result("val winner buys", wb); rep.result("val rank correlation views vs buys", float(rho_vb) if np.isfinite(rho_vb) else None)
else:
    print(f"buy target has only {int(es['buy'].warm.sum())} warm visitors (< {MIN_N}): figure skipped")

# %%
rows = []
for kind in ("view", "buy"):
    if es_seen[kind].warm.sum() < MIN_N: print("skip", kind, "seen allowed: too few visitors"); continue
    for m in (R.Popular(7), R.OwnHistory(), co):
        if not hasattr(m, "ctx"): fit(m, ctx)
        r = E.score_model(m, es_seen[kind], ctx, exclude_seen=False); b = E.boot_means({"h": r["pu"]["hit10"]}, es_seen[kind].warm, BOOT)["h"]
        rows.append({"target": kind, "model": m.name, "mean": b[0], "lo": b[1], "hi": b[2]})
if rows:
    rr = pd.DataFrame(rows); display(rr.round(4))
    fig, ax = plt.subplots(figsize=(8, 3.5)); mods = list(dict.fromkeys(rr.model)); w = .38
    for i, kind in enumerate(rr.target.unique()):
        t = rr[rr.target == kind].set_index("model").reindex(mods)
        ax.bar(np.arange(len(mods)) + (i - .5) * w, t["mean"], w, yerr=V.ci_err(t["mean"], t.lo, t.hi), capsize=2, label=f"{kind} target")
    ax.set_xticks(range(len(mods))); ax.set_xticklabels([V.short(m, 16) for m in mods], fontsize=8); ax.set_ylabel("hit@10 with seen items allowed"); ax.legend(); ax.set_title("If recommending already-seen items is allowed")
    own = rr[rr.model == "Own recent items"].set_index("target")["mean"]; pop7 = rr[rr.model == "Popular last 7 days"].set_index("target")["mean"]
    rep.fig(fig, "seen_allowed", "With seen items allowed, 'own recent items' (a reminder of what the visitor looked at) scores hit@10 " + ", ".join(f"{own[k]:.3f} on {k}s" for k in own.index) + " against " + ", ".join(f"{pop7[k]:.3f}" for k in pop7.index) + " for last-7-days popularity. " + ("The reminder wins by a wide margin, so any score that allows repeats is mostly measuring memory of earlier behaviour." if (own > pop7).all() and (own - pop7).min() > .02 else "The reminder does not dominate here."), "8. What counts as a hit")

# %% [markdown]
# ## 7. Tuning, one setting at a time, on a sample of validation visitors
# **Why one at a time with ranges:** each plot answers a single question ("does this setting matter?"). If the best and worst values differ by less than the bootstrap range, I keep the simpler default and say so. Tuning uses {SWEEP_USERS} sampled validation visitors for speed; every number is still on validation, never the exam.

# %%
es_sw = E.build_eval(ctx, valid, "view", max_users=SWEEP_USERS, seed=1)
es_sw_buy = E.build_eval(ctx, valid, "buy", max_users=SWEEP_USERS, seed=1)
CHOSEN = {}
def run_hit(model, es_, ctx_=ctx, B=BOOT):
    r = E.score_model(model, es_, ctx_)
    return (*E.boot_means({"h": r["pu"]["hit10"]}, es_.warm, B)["h"], r["beyond"]["coverage10"])
def sweep(xs, results, name, xlabel, title, section, default, fmt=str):
    sw = pd.DataFrame(results, columns=["m", "lo", "hi", "cvg"], index=[fmt(x) for x in xs])
    if sw.m.isna().all(): print("no warm visitors, skipped", name); return default
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.errorbar(range(len(sw)), sw.m, yerr=V.ci_err(sw.m, sw.lo, sw.hi), fmt="o-", capsize=3, color="#4c78a8"); ax.set_xticks(range(len(sw))); ax.set_xticklabels(sw.index); ax.set_xlabel(xlabel); ax.set_ylabel("hit@10 (views)", color="#4c78a8"); ax.set_title(title)
    ax2 = ax.twinx(); ax2.plot(range(len(sw)), 100 * sw.cvg, "s--", color="#c0504d", alpha=.7); ax2.set_ylabel("coverage at 10 (% of catalogue)", color="#c0504d"); ax2.grid(False)
    bi = int(np.nanargmax(sw.m.values)); gap = float(sw.m.max() - sw.m.min()); width = float(((sw.hi - sw.lo) / 2).mean())
    meaningful = gap > width
    pick = xs[bi] if meaningful else default
    rep.fig(fig, name, f"Best value {sw.index[bi]} gives hit@10 {sw.m.iloc[bi]:.3f}; the worst gives {sw.m.min():.3f}. The gap of {gap:.3f} is {'larger' if meaningful else 'smaller'} than a typical 95% half-width ({width:.3f}), so " + (f"I switch to {sw.index[bi]}." if meaningful and pick != default else ("the default stays." if not meaningful else "the default is also the best.")) + f" Coverage ranges {100*sw.cvg.min():.2f}% to {100*sw.cvg.max():.2f}%.", section)
    return pick

alphas = [0.0, 0.25, 0.5, 0.75]
CHOSEN["covisit_alpha"] = sweep(alphas, [run_hit(cv_.with_alpha(a), es_sw) for a in alphas], "tune_covisit_alpha", "popularity dampening alpha (0 = raw counts)", "Co-visit: dampen popular items?", "11. Tuning", 0.0)
shr = [0, 5, 20, 50]
CHOSEN["cosine_shrink"] = sweep(shr, [run_hit(co.with_shrink(s), es_sw) for s in shr], "tune_cosine_shrink", "shrinkage (pulls down pairs with little support)", "Item cosine: how much to trust rare pairs", "11. Tuning", 10)
facs = [8, 16, 32, 64]
svm = {32: sv}
for f_ in facs:
    if f_ not in svm: svm[f_] = fit(R.SVDRec(f_), ctx)
CHOSEN["svd_factors"] = sweep(facs, [run_hit(svm[f_], es_sw) for f_ in facs], "tune_svd_factors", "number of hidden factors", "SVD: how many factors?", "11. Tuning", 32)
print("chosen so far:", CHOSEN)

# %%
nl = [1, 3, 5, 10, 20]
best_lin = co.with_shrink(CHOSEN["cosine_shrink"])
rows = [run_hit(best_lin, E.build_eval(ctx, valid, "view", max_users=SWEEP_USERS, seed=1, n_last=n_)) for n_ in nl]
CHOSEN["history_items"] = sweep(nl, rows, "tune_history_length", "how many of the visitor's latest items are used", "Item cosine: how much history helps", "11. Tuning", 20)
dc = [0.5, 0.8, 0.9, 1.0]
rows = [run_hit(best_lin, E.build_eval(ctx, valid, "view", max_users=SWEEP_USERS, seed=1, decay=d_)) for d_ in dc]
CHOSEN["history_decay"] = sweep(dc, rows, "tune_history_decay", "weight multiplier for each step further back (1 = no fading)", "Item cosine: should old items fade?", "11. Tuning", 0.9)

# %% [markdown]
# ## 8. What does the training signal do? (and a second look at views against buys)
# **Why:** items bought are a stronger signal than items viewed. If I weight purchases heavily when learning, buy hit rate may rise and view hit rate may fall. Three weightings (view / cart / buy): `1/1/1` treats all actions alike, `1/3/5` is my default, `1/5/20` is buy-heavy.

# %%
wts = {"1/1/1": np.array([1., 1, 1]), "1/3/5": WEIGHTS, "1/5/20": np.array([1., 5, 20])}
rows = []
for fam in ("Item-item cosine", "SVD factors"):
    for wn, w_ in wts.items():
        m = fit(R.ItemCosine(CHOSEN["cosine_shrink"], weights=w_) if fam == "Item-item cosine" else R.SVDRec(CHOSEN["svd_factors"], weights=w_), ctx)
        for kind, es_ in (("views", es_sw), ("buys", es_sw_buy)):
            if es_.warm.sum() >= MIN_N:
                r = run_hit(m, es_); rows.append({"family": fam, "weights": wn, "target": kind, "m": r[0], "lo": r[1], "hi": r[2]})
if rows:
    ww = pd.DataFrame(rows); display(ww.round(4))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a_, kind in zip(ax, ("views", "buys")):
        t = ww[ww.target == kind]
        for i, fam in enumerate(t.family.unique()):
            tt = t[t.family == fam].set_index("weights").reindex(list(wts))
            a_.errorbar(np.arange(3) + i * .08, tt.m, yerr=V.ci_err(tt.m, tt.lo, tt.hi), fmt="o-", capsize=3, label=fam)
        a_.set_xticks(range(3)); a_.set_xticklabels(list(wts)); a_.set_xlabel("training weights view/cart/buy"); a_.set_ylabel(f"hit@10 on {kind}"); a_.legend(fontsize=8); a_.set_title(f"Scored on {kind}")
    def pick(kind):
        t = ww[ww.target == kind]; return t.loc[t.m.idxmax()] if len(t) else None
    pv, pb = pick("views"), pick("buys")
    rep.fig(fig, "training_weights", f"On views the best training weights are {pv.weights if pv is not None else 'n/a'} ({pv.family if pv is not None else ''}, hit@10 {pv.m if pv is not None else float('nan'):.3f}); on purchases they are {pb.weights if pb is not None else 'n/a'} ({pb.family if pb is not None else ''}, {pb.m if pb is not None else float('nan'):.3f}). {'The best weighting differs between the two targets, so a model that wins on views can lose on buys.' if (pv is not None and pb is not None and pv.weights != pb.weights) else 'The same weighting wins on both targets here.'} The buy panel has wide ranges.", "8. What counts as a hit")
    CHOSEN["weights"] = list(wts[pv.weights]) if pv is not None else list(WEIGHTS)
else:
    CHOSEN["weights"] = list(WEIGHTS)

# %% [markdown]
# ## 9. Does it matter how sessions and abnormal visitors are handled?
# **Why:** two rules from part 1 were judgement calls (the 30-minute session pause and removing very heavy visitors). Here I change each and look at the score.

# %%
rows = []
raw_tr = train.drop(columns="sess")
for g_ in (10, 30, 60):
    ctx_g = R.Ctx(add_sessions(raw_tr, g_), sp_["valid_start"])
    for m in (R.CoVisit(), R.NextItem()):
        fit(m, ctx_g); r = run_hit(m, es_sw, ctx_g); rows.append({"gap": g_, "model": m.name.split(" (")[0], "m": r[0], "lo": r[1], "hi": r[2]})
if rows:
    gg = pd.DataFrame(rows); display(gg.round(4))
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    for nm_ in gg.model.unique():
        t = gg[gg.model == nm_]; ax.errorbar(range(len(t)), t.m, yerr=V.ci_err(t.m, t.lo, t.hi), fmt="o-", capsize=3, label=nm_)
    ax.set_xticks(range(3)); ax.set_xticklabels(["10", "30", "60"]); ax.set_xlabel("pause that ends a session (minutes)"); ax.set_ylabel("hit@10 (views)"); ax.legend(); ax.set_title("Does the session rule matter?")
    spread = gg.groupby("model").m.apply(lambda x: x.max() - x.min()); width = float(((gg.hi - gg.lo) / 2).mean())
    rep.fig(fig, "ablation_session_gap", f"Changing the session pause between 10 and 60 minutes moves hit@10 by at most {spread.max():.3f} ({spread.idxmax()}), against a typical 95% half-width of {width:.3f}. {'The session rule matters.' if spread.max() > width else 'The session rule does not matter beyond noise, so 30 minutes stays.'}", "12. Ablations")

# %%
with stage("with abnormal visitors", 900):
    ev_all = clean(load_events(), max_events=10**9)[0]
dev_all = ev_all[ev_all.ts < sp_["exam_start"]]; train_all = dev_all[dev_all.ts < sp_["valid_start"]]
ctx_all = R.Ctx(train_all, sp_["valid_start"])
es_all = E.build_eval(ctx_all, valid, "view", max_users=SWEEP_USERS, seed=1)      # same ordinary visitors, scored on the same window
rows = []
for nm_, mk in (("Popular last 7 days", lambda: R.Popular(7)), ("Co-visit", R.CoVisit), ("Item cosine", lambda: R.ItemCosine(CHOSEN["cosine_shrink"]))):
    for lab, c_, e_ in (("abnormal visitors removed", ctx, es_sw), ("abnormal visitors kept", ctx_all, es_all)):
        m = mk(); fit(m, c_); r = run_hit(m, e_, c_); rows.append({"model": nm_, "training data": lab, "m": r[0], "lo": r[1], "hi": r[2]})
bb = pd.DataFrame(rows); display(bb.round(4))
fig, ax = plt.subplots(figsize=(7.5, 3.5)); mods = list(dict.fromkeys(bb.model)); w = .38
for i, lab in enumerate(bb["training data"].unique()):
    t = bb[bb["training data"] == lab].set_index("model").reindex(mods); ax.bar(np.arange(len(mods)) + (i - .5) * w, t.m, w, yerr=V.ci_err(t.m, t.lo, t.hi), capsize=2, label=lab)
ax.set_xticks(range(len(mods))); ax.set_xticklabels(mods); ax.set_ylabel("hit@10 (views, ordinary visitors)"); ax.legend(fontsize=8); ax.set_title("Train with or without the abnormal visitors")
d_ = bb.pivot(index="model", columns="training data", values="m"); diff = (d_["abnormal visitors removed"] - d_["abnormal visitors kept"])
width = float(((bb.hi - bb.lo) / 2).mean())
rep.fig(fig, "ablation_abnormal_visitors", f"Scored on ordinary visitors, removing the abnormal visitors from training changes hit@10 by {diff.min():+.3f} to {diff.max():+.3f} depending on the model (typical 95% half-width {width:.3f}). {'Removal helps at least one model beyond the noise.' if diff.max() > width else ('Keeping them helps at least one model beyond the noise, so the rule is a cost.' if diff.min() < -width else 'The rule does not move the score beyond noise; I keep it because it removes visitors who are not shoppers.')}", "12. Ablations")
rep.result("abnormal visitor rule effect hit@10 (min..max)", f"{diff.min():+.3f}..{diff.max():+.3f}")

# %%
rows = []
for dd in (14, 28, 56, None):
    tw = train if dd is None else train[train.ts >= sp_["valid_start"] - pd.Timedelta(days=dd)]
    c_ = R.Ctx(tw, sp_["valid_start"]); e_ = E.build_eval(c_, valid, "view", max_users=SWEEP_USERS, seed=1)
    for nm_, mk in (("Popular last 7 days", lambda: R.Popular(7)), ("Co-visit", R.CoVisit), ("Item cosine", lambda: R.ItemCosine(CHOSEN["cosine_shrink"]))):
        m = mk(); fit(m, c_); r = run_hit(m, e_, c_); rows.append({"days": dd if dd else (sp_["valid_start"] - sp_["start"]).days, "model": nm_, "m": r[0], "lo": r[1], "hi": r[2]})
lc = pd.DataFrame(rows); display(lc.round(4))
fig, ax = plt.subplots(figsize=(7, 3.5))
for nm_ in lc.model.unique():
    t = lc[lc.model == nm_]; ax.errorbar(t.days, t.m, yerr=V.ci_err(t.m, t.lo, t.hi), fmt="o-", capsize=3, label=nm_)
ax.set_xlabel("days of history used for training (most recent days)"); ax.set_ylabel("hit@10 (views)"); ax.legend(fontsize=8); ax.set_title("Learning curve: how much history helps")
gain = lc[lc.model == "Item cosine"].sort_values("days"); width = float(((lc.hi - lc.lo) / 2).mean())
rep.fig(fig, "learning_curve", f"Item cosine scores {gain.m.iloc[0]:.3f} with {int(gain.days.iloc[0])} days of history and {gain.m.iloc[-1]:.3f} with {int(gain.days.iloc[-1])} days. The change of {gain.m.iloc[-1]-gain.m.iloc[0]:+.3f} is {'larger' if abs(gain.m.iloc[-1]-gain.m.iloc[0]) > width else 'smaller'} than the typical 95% half-width ({width:.3f}), so {'more history matters' if gain.m.iloc[-1] - gain.m.iloc[0] > width else 'extra history is not clearly worth it'}.", "12. Ablations")

# %% [markdown]
# ## 10. Is the ranking stable across time? (time-ordered folds)
# **Why:** one validation window could be a lucky one. I repeat the whole comparison on two earlier windows (each training only on events before its own start) and report mean and spread across the three.

# %%
folds = [sp_["valid_start"] - pd.Timedelta(days=14 * i) for i in range(3)]
rows = []
for i, cut in enumerate(folds):
    tr_f = dev[dev.ts < cut]; va_f = between(dev, cut, cut + pd.Timedelta(days=D.WINDOW_DAYS))
    c_ = R.Ctx(tr_f, cut); e_ = E.build_eval(c_, va_f, "view", max_users=SWEEP_USERS, seed=1)
    for nm_, mk in (("Popular last 7 days", lambda: R.Popular(7)), ("Co-visit", R.CoVisit), ("Item cosine", lambda: R.ItemCosine(CHOSEN["cosine_shrink"])), ("SVD", lambda: R.SVDRec(CHOSEN["svd_factors"])), ("Next item", R.NextItem)):
        if e_.warm.sum() < MIN_N: print("fold", i, "too few warm visitors, skipped"); break
        m = mk(); fit(m, c_); r = run_hit(m, e_, c_); rows.append({"fold": i, "model": nm_, "m": r[0], "n": int(e_.warm.sum())})
if rows:
    fd = pd.DataFrame(rows); display(fd.pivot(index="model", columns="fold", values="m").round(4))
    s_ = fd.groupby("model").m.agg(["mean", "std"]).sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(range(len(s_)), s_["mean"], yerr=s_["std"].fillna(0), capsize=3, color="#4c78a8", alpha=.7)
    for i_, mname in enumerate(s_.index):
        t = fd[fd.model == mname]; ax.plot([i_] * len(t), t.m, "k.", ms=7)
    ax.set_xticks(range(len(s_))); ax.set_xticklabels([V.short(m, 12) for m in s_.index], fontsize=8); ax.set_ylabel("hit@10 (views), mean and spread over folds"); ax.set_title("Three time-ordered folds")
    ranks = fd.pivot(index="model", columns="fold", values="m").rank(ascending=False)
    same = bool((ranks.idxmin() == ranks.idxmin().iloc[0]).all())
    rep.fig(fig, "rolling_folds", f"Over {fd.fold.nunique()} time-ordered folds the top model is '{s_.index[0]}' (mean hit@10 {s_['mean'].iloc[0]:.3f}, spread {s_['std'].iloc[0]:.3f}). {'The same model wins in every fold.' if same else 'The winner changes between folds, so the ranking is less stable than one window suggests.'}", "12. Ablations")
    rep.result("folds: top model mean hit@10", f"{s_.index[0]} {s_['mean'].iloc[0]:.3f} +- {s_['std'].iloc[0]:.3f}")

# %%
ft = pd.Series(FIT_SEC).sort_values()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh([V.short(i, 30) for i in ft.index], ft.values, color="#9d755d"); ax.set_xlabel("seconds spent fitting (summed over all fits in this notebook)"); ax.set_xscale("log"); ax.set_title("Fitting time")
rep.fig(fig, "fit_time", f"The slowest model to fit was '{ft.index[-1]}' ({ft.iloc[-1]:.1f} s in total) and the quickest '{ft.index[0]}' ({ft.iloc[0]:.2f} s). All fits together took {ft.sum():.0f} s on this machine.", "12. Ablations")

# %% [markdown]
# ## What I carry to the exam
# The settings below were chosen on validation only. A setting changes from its default only when the gap beat the bootstrap range.

# %%
for k_, v_ in CHOSEN.items(): rep.result(f"chosen: {k_}", v_)
rep.result("chosen: weights", [float(x) for x in CHOSEN["weights"]])
print(CHOSEN)
