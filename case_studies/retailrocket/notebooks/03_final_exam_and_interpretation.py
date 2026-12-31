# %% [markdown]
# # Retailrocket, part 3: the final exam, error analysis and why a recommendation was made
#
# **What happens here.** The last 21 days of the log have been sealed until now. Models are refitted on everything before them (train plus validation), using the settings picked in part 2, and scored once on the exam window. No setting is changed after seeing these numbers.
#
# **The model I would have shipped** is the winner of the validation comparison in part 2 (read from `results.json`). The exam may crown a different model; I report both.
#
# **Contents**
# 1. Exam scores with bootstrap ranges for k = 5, 10, 20, with paired gaps between models.
# 2. What counts as a hit: views, cart adds and purchases, and the case where already-seen items are allowed.
# 3. Cold visitors counted separately, and a second test inside sessions (predict the rest of a visit from its first half).
# 4. Error analysis by visitor activity, item popularity, category and recency.
# 5. Interpretation by two methods, plus a table of real example recommendations with the co-visit evidence.
#
# **Words:** see part 2 for hit rate, recall, MRR, coverage and popularity bias. **Paired gap**: the difference between two models on the same visitors, with its own bootstrap range. If the range includes zero, the models are not clearly different.

# %%
import sys, pathlib, warnings, time, textwrap
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, scipy.sparse as sp, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, recs as R, evalrec as E, viz as V
from data import SMOKE, BOOT, load_clean, split_times, between, WEIGHTS, load_categories
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/retailrocket_smoke" if SMOKE else PROJ)
MIN_N = 1 if SMOKE else 30
res_ = rep.res
CH = lambda k, d: res_.get(f"chosen: {k}", d)
with stage("load", 900): ev = load_clean()
sp_ = split_times(ev)
train = ev[ev.ts < sp_["exam_start"]]            # train plus validation
exam = ev[ev.ts >= sp_["exam_start"]]            # opened here, once
ctx = R.Ctx(train, sp_["exam_start"])
print(f"fit on {len(train):,} events, exam window {len(exam):,} events, catalogue {ctx.n_items:,}; settings from validation: " + str({k: v for k, v in res_.items() if k.startswith('chosen')}))
W = np.array(CH("weights", list(WEIGHTS)), float)
models = [R.RandomItems(), R.Popular(), R.Popular(int(res_.get("best popular window days", 7))), R.CoVisit(float(CH("covisit_alpha", 0.0))),
          R.ItemCosine(float(CH("cosine_shrink", 10)), weights=W), R.SVDRec(int(CH("svd_factors", 32)), weights=W), R.NextItem()]
with stage("fit", 1500):
    for m in models: m.fit(ctx)
own = R.OwnHistory().fit(ctx)
names = [m.name for m in models]; byname = dict(zip(names, models))
def family(n): return next((x for x in ("Random", "Most popular", "Popular last", "Co-visit", "Item-item cosine", "SVD", "Next item") if n.startswith(x)), n)
win_val = res_.get("val winner views")
head_name = next((n for n in names if win_val and family(n) == family(win_val)), names[4]); head = byname[head_name]
print("headline model (validation winner):", head_name)

# %% [markdown]
# ## 1. The exam
# Targets: items the visitor did **not touch before** and views / adds / buys in the exam window. Headline group: warm visitors (they have earlier events).

# %%
es = {k: E.build_eval(ctx, exam, k) for k in ("view", "cart", "buy")}
display(pd.DataFrame({k: v.stats for k, v in es.items()}).T)
res = {k: {m.name: E.score_model(m, es[k], ctx) for m in models} for k in es if es[k].warm.sum() >= MIN_N}
tab = {k: E.table(res[k], es[k].warm, BOOT) for k in res}
tv = tab["view"]; nW = int(es["view"].warm.sum())
top, topv = V.best(tv, "hit", 10); runner, rv = V.best(tv, "hit", 10, exclude=(top,))
display(tv[tv.k == 10].pivot(index="model", columns="metric", values="mean").round(4))
fig, ax = plt.subplots(figsize=(11, 3.8)); V.grouped_ci(ax, tv, "hit"); ax.set_ylabel("hit rate (views)"); ax.set_title("EXAM: hit rate at k = 5, 10, 20 (warm visitors, 95% bootstrap ranges)")
rep.fig(fig, "exam_hit_at_k", f"On {nW:,} warm exam visitors the best model at k = 10 is '{top}' (hit@10 {topv:.3f}, range {tv[(tv.model==top)&(tv.metric=='hit')&(tv.k==10)].low.iloc[0]:.3f} to {tv[(tv.model==top)&(tv.metric=='hit')&(tv.k==10)].high.iloc[0]:.3f}); runner-up '{runner}' {rv:.3f}. The model picked on validation was '{head_name}' ({V.get(tv, head_name, 'hit', 10):.3f}), {'the same as the exam winner' if head_name == top else 'second on the exam' + ('; the two 95% ranges overlap so the order may be luck' if V.overlap(tv, top, head_name, 'hit', 10) else '; the ranges do not overlap')}.", "13. Final exam")
rep.result("EXAM warm visitors (views)", nW); rep.result("EXAM best model (views)", top); rep.result("EXAM best hit@10 (views)", float(topv)); rep.result("EXAM headline model", head_name); rep.result("EXAM headline hit@10", float(V.get(tv, head_name, "hit", 10)))
bl = V.best(tv, "hit", 10, exclude=[n for n in names if family(n) in ("Random", "Co-visit", "Item-item cosine", "SVD", "Next item")])
rep.result("EXAM best simple baseline hit@10", float(bl[1]))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.7))
V.grouped_ci(ax[0], tv, "recall"); ax[0].set_ylabel("recall"); ax[0].set_title("Recall at k")
t = tv[tv.metric == "mrr"].set_index("model").reindex(names); ax[1].bar(range(len(t)), t["mean"], yerr=V.ci_err(t["mean"], t.low, t.high), capsize=2, color="#b279a2"); ax[1].set_xticks(range(len(t))); ax[1].set_xticklabels([V.short(m, 10) for m in t.index], fontsize=7); ax[1].set_title("MRR (top 20)")
rc, rcv = V.best(tv, "recall", 10); mr, mrv = V.best(tv, "mrr", 20)
rep.fig(fig, "exam_recall_mrr", f"Exam recall@10 is best for '{rc}' ({rcv:.3f}) and MRR for '{mr}' ({mrv:.3f}); {'one model leads both' if rc == mr else 'two different models lead the two metrics'}.", "13. Final exam")

# %%
ks_ = np.arange(1, 21)
fig, ax = plt.subplots(figsize=(8, 3.8))
for n_ in names: ax.plot(ks_, [res["view"][n_]["hit"][es["view"].warm][:, :k].any(1).mean() for k in ks_], label=V.short(n_, 22).replace("\n", " "))
ax.set_xlabel("k (length of the list)"); ax.set_ylabel("hit rate (views)"); ax.legend(fontsize=7); ax.set_title("Hit rate as the list grows")
c = {n_: res["view"][n_]["hit"][es["view"].warm][:, :20].any(1).mean() for n_ in names}
rep.fig(fig, "exam_hit_curve", f"Doubling the list from 10 to 20 raises '{top}' from {res['view'][top]['hit'][es['view'].warm][:, :10].any(1).mean():.3f} to {c[top]:.3f}. Random items reach {c['Random items']:.3f} at k = 20, which marks the floor.", "13. Final exam")

# %%
others = [n for n in names if n != top and n != "Random items"]
rows = [(n_, *E.boot_means({"d": res["view"][top]["pu"]["hit10"] - res["view"][n_]["pu"]["hit10"]}, es["view"].warm, BOOT)["d"]) for n_ in others]
gp = pd.DataFrame(rows, columns=["vs", "m", "lo", "hi"]); display(gp.round(4))
fig, ax = plt.subplots(figsize=(7.5, 3.5)); y = np.arange(len(gp))
ax.errorbar(gp.m, y, xerr=V.ci_err(gp.m, gp.lo, gp.hi), fmt="o", capsize=3); ax.axvline(0, color="k", ls=":"); ax.set_yticks(y); ax.set_yticklabels([V.short(v, 28).replace("\n", " ") for v in gp.vs]); ax.set_xlabel(f"hit@10 of '{top}' minus the model on the left"); ax.set_title("Paired gaps with 95% ranges")
clear = gp[gp.lo > 0]; unclear = gp[(gp.lo <= 0)]
rep.fig(fig, "exam_paired_gaps", f"'{top}' is clearly ahead (range above zero) of {len(clear)} of {len(gp)} models" + (f"; it is not clearly ahead of {', '.join(unclear.vs)}." if len(unclear) else "."), "13. Final exam")

# %%
vh = res_.get("val hit10 by model", {})
cmp_ = pd.DataFrame({"validation": pd.Series(vh), "exam": tv[(tv.metric == "hit") & (tv.k == 10)].set_index("model")["mean"]})
cmp_.index = [i for i in cmp_.index]
cmp_ = cmp_.dropna() if cmp_.dropna().shape[0] else cmp_
fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(len(cmp_)); w = .38
ax.bar(x - w/2, cmp_.validation.fillna(0), w, label="validation (part 2)"); ax.bar(x + w/2, cmp_.exam.fillna(0), w, label="exam"); ax.set_xticks(x); ax.set_xticklabels([V.short(i, 12) for i in cmp_.index], fontsize=7.5); ax.set_ylabel("hit@10 (views)"); ax.legend(); ax.set_title("Validation against exam")
dd = (cmp_.exam - cmp_.validation).dropna()
rep.fig(fig, "validation_vs_exam", (f"Exam minus validation hit@10 ranges from {dd.min():+.3f} to {dd.max():+.3f} across models (mean {dd.mean():+.3f}). " if len(dd) else "No models in common between the validation and exam tables. ") + "Exam models saw 21 more days of training and validation used the default settings and a sample of visitors, so small shifts are expected.", "13. Final exam")

# %% [markdown]
# ## 2. What counts as a hit?

# %%
kinds = [k for k in ("view", "cart", "buy") if k in tab]
fig, ax = plt.subplots(1, len(kinds), figsize=(4.6 * len(kinds), 3.8), squeeze=False)
winners = {}
for a_, k in zip(ax[0], kinds):
    t = tab[k][(tab[k].metric == "hit") & (tab[k].k == 10)].set_index("model").reindex(names)
    a_.bar(range(len(t)), t["mean"], yerr=V.ci_err(t["mean"], t.low, t.high), capsize=2, color={"view": "#4c78a8", "cart": "#f58518", "buy": "#54a24b"}[k]); a_.set_xticks(range(len(t))); a_.set_xticklabels([V.short(m, 10) for m in t.index], fontsize=6.5); a_.set_title(f"{k} target (n = {int(es[k].warm.sum()):,})")
    winners[k] = V.best(tab[k], "hit", 10)
if "buy" in tab:
    mvw = tab["view"][(tab["view"].metric == "hit") & (tab["view"].k == 10)].set_index("model")["mean"].reindex(names); mbw = tab["buy"][(tab["buy"].metric == "hit") & (tab["buy"].k == 10)].set_index("model")["mean"].reindex(names)
    rho = stats.spearmanr(mvw, mbw)[0]; flip = winners["view"][0] != winners["buy"][0]
    bt = tab["buy"]; ov = V.overlap(bt, winners["buy"][0], winners["view"][0], "hit", 10) if flip else None
    cap = f"Winners at hit@10: " + ", ".join(f"{k}: '{winners[k][0]}' ({winners[k][1]:.3f})" for k in kinds) + f". The rank correlation between the view and buy orderings is {'n/a (ties)' if not np.isfinite(rho) else f'{rho:.2f}'}. " + (("Purchases have a different winner than views; " + ("on purchases their ranges overlap, so the flip may be noise." if ov else "their ranges do not overlap, so the flip is real.")) if flip else "The same model wins views and purchases.")
    rep.result("EXAM winner buys", winners["buy"][0]); rep.result("EXAM rank correlation views vs buys", float(rho) if np.isfinite(rho) else None)
else:
    cap = "Too few buying visitors to score purchases: " + ", ".join(f"{k}: '{winners[k][0]}'" for k in kinds)
rep.fig(fig, "exam_views_carts_buys", cap, "14. What counts as a hit")

# %%
esS = {k: E.build_eval(ctx, exam, k, exclude_seen=False) for k in ("view", "buy")}
rows = []
for k, e_ in esS.items():
    if e_.warm.sum() < MIN_N: print("skip", k); continue
    for m in (byname[names[2]], own, head):
        r = E.score_model(m, e_, ctx, exclude_seen=False); b = E.boot_means({"h": r["pu"]["hit10"]}, e_.warm, BOOT)["h"]; rows.append({"target": k, "model": m.name, "m": b[0], "lo": b[1], "hi": b[2]})
if rows:
    rr = pd.DataFrame(rows); mods = list(dict.fromkeys(rr.model)); fig, ax = plt.subplots(figsize=(8, 3.5)); w = .38
    for i, k in enumerate(rr.target.unique()):
        t = rr[rr.target == k].set_index("model").reindex(mods); ax.bar(np.arange(len(mods)) + (i - .5) * w, t.m, w, yerr=V.ci_err(t.m, t.lo, t.hi), capsize=2, label=f"{k} target")
    ax.set_xticks(range(len(mods))); ax.set_xticklabels([V.short(m, 16) for m in mods], fontsize=8); ax.legend(); ax.set_ylabel("hit@10, seen items allowed"); ax.set_title("EXAM with repeats allowed")
    o = rr[rr.model == "Own recent items"].set_index("target").m; h_ = rr[rr.model == head_name].set_index("target").m
    rep.fig(fig, "exam_seen_allowed", "With already-seen items allowed, 'own recent items' scores " + ", ".join(f"{o[k]:.3f} on {k}s" for k in o.index) + f" against {head_name} at " + ", ".join(f"{h_[k]:.3f}" for k in h_.index) + ". " + ("A plain reminder beats the headline model, so how repeats are treated decides the scoreboard." if (o > h_).all() else "The headline model stays ahead of the reminder on at least one target."), "14. What counts as a hit")

# %% [markdown]
# ## 3. Cold visitors, and a test inside sessions

# %%
cold = ~es["view"].warm
tc = E.table({n_: res["view"][n_] for n_ in names}, cold, BOOT) if cold.sum() >= MIN_N else None
if tc is not None:
    fig, ax = plt.subplots(figsize=(9, 3.6)); w = .38; x = np.arange(len(names))
    for i, (lab, t) in enumerate((("warm", tv), ("cold", tc))):
        t = t[(t.metric == "hit") & (t.k == 10)].set_index("model").reindex(names); ax.bar(x + (i - .5) * w, t["mean"], w, yerr=V.ci_err(t["mean"], t.low, t.high), capsize=2, label=f"{lab} (n = {int(es['view'].warm.sum() if lab == 'warm' else cold.sum()):,})")
    ax.set_xticks(x); ax.set_xticklabels([V.short(m, 10) for m in names], fontsize=7); ax.legend(); ax.set_ylabel("hit@10 (views)"); ax.set_title("Warm against cold visitors")
    tc10 = tc[(tc.metric == "hit") & (tc.k == 10)].set_index("model")["mean"]; same = tc10[[n_ for n_ in names if family(n_) in ("Co-visit", "Item-item cosine", "SVD", "Next item")]].nunique() == 1
    rep.fig(fig, "exam_cold_vs_warm", f"Cold visitors are {100*cold.mean():.0f}% of the exam visitors who viewed a new item (with no history to use). Their best hit@10 is {tc10.max():.3f} against {topv:.3f} for warm visitors. {'All personalised models score the same for cold visitors because they all fall back to the popular list.' if same else 'Personalised models differ for cold visitors, which they should not, so check the fallback.'}", "15. Cold start and sessions")
    rep.result("EXAM cold share of view visitors %", float(100 * cold.mean()))
else:
    print("too few cold visitors, skipped")

# %%
w_ = exam[exam.item.isin(ctx.vocab.items)]
g = w_.groupby(["sess", "item"]).ts.min().reset_index()
g["r"] = g.groupby("sess").ts.rank(method="first") - 1; g["n"] = g.groupby("sess").item.transform("size"); g = g[g.n >= 3]
g["m"] = np.maximum(1, g.n // 2)
ctxe = g[g.r < g.m].assign(ev=0); tg = g[g.r >= g.m].assign(ev=0)
if g.sess.nunique() >= MIN_N:
    esB = E.build_eval(ctx, tg[["sess", "item", "ev"]], "view", key="sess", hist_ev=ctxe[["sess", "item", "ev", "ts"]], seed=3)
    resB = {m.name: E.score_model(m, esB, ctx) for m in models}; tB = E.table(resB, np.ones(len(esB.keys), bool), BOOT)
    fig, ax = plt.subplots(figsize=(10.5, 3.7)); V.grouped_ci(ax, tB, "hit"); ax.set_ylabel("hit rate"); ax.set_title("EXAM inside sessions: guess the second half of a visit from the first half")
    bB, bBv = V.best(tB, "hit", 10); nx = V.get(tB, [n_ for n_ in names if n_.startswith("Next")][0], "hit", 10)
    rep.fig(fig, "exam_session_task", f"On {len(esB.keys):,} exam sessions with 3 or more items, the best model is '{bB}' (hit@10 {bBv:.3f}). The session-based next-item model scores {nx:.3f}. {'The ranking differs from the visitor-level test (winner there: ' + top + ').' if bB != top else 'It is the same winner as in the visitor-level test.'}", "15. Cold start and sessions")
    rep.result("EXAM session task best model", bB); rep.result("EXAM session task best hit@10", float(bBv))
else:
    esB = None; print("too few sessions for the session task")

# %% [markdown]
# ## 4. Error analysis

# %%
Seen_n = np.asarray(es["view"].Seen.getnnz(1)); wm = es["view"].warm
buck = pd.cut(Seen_n, [0, 1, 4, 19, 10**9], labels=["1 item", "2-4", "5-19", "20+"])
sel = [head_name, byname[names[2]].name]
rows = []
for b_ in buck.categories:
    mk = wm & (buck == b_)
    if mk.sum() < MIN_N: print("activity bucket", b_, "has", int(mk.sum()), "visitors: skipped"); continue
    for n_ in sel:
        m, lo, hi = E.boot_means({"h": res["view"][n_]["pu"]["hit10"]}, mk, BOOT)["h"]; rows.append({"bucket": str(b_), "model": n_, "m": m, "lo": lo, "hi": hi, "n": int(mk.sum())})
if rows:
    ac = pd.DataFrame(rows); bks = list(dict.fromkeys(ac.bucket)); fig, ax = plt.subplots(figsize=(7.5, 3.6)); w = .38
    for i, n_ in enumerate(sel):
        t = ac[ac.model == n_].set_index("bucket").reindex(bks); ax.bar(np.arange(len(bks)) + (i - .5) * w, t.m, w, yerr=V.ci_err(t.m, t.lo, t.hi), capsize=2, label=n_)
    ax.set_xticks(range(len(bks))); ax.set_xticklabels([f"{b}\n(n={int(ac[ac.bucket == b].n.iloc[0])})" for b in bks]); ax.set_xlabel("distinct items the visitor touched before"); ax.set_ylabel("hit@10 (views)"); ax.legend(fontsize=8); ax.set_title("Error analysis by visitor activity")
    a1 = ac[ac.model == head_name].set_index("bucket").m
    rep.fig(fig, "error_by_activity", f"For '{head_name}' hit@10 goes from {a1.iloc[0]:.3f} for the least active group ({a1.index[0]}) to {a1.iloc[-1]:.3f} for the most active ({a1.index[-1]}). {('The rise is clear' if ac[ac.model == head_name].set_index('bucket').lo.iloc[-1] > ac[ac.model == head_name].set_index('bucket').hi.iloc[0] else 'The ranges of the first and last group overlap, so the rise may be noise.') if a1.iloc[-1] > a1.iloc[0] else 'More history does not help here.'}{'' if a1.is_monotonic_increasing else ' The curve is not a straight climb (the groups in between do not rise in order).'} The last group is small (n={int(ac[ac.bucket == a1.index[-1]].n.iloc[0])}), so its range is wide.", "16. Error analysis")

# %%
bi_ = res["view"][head_name]["rec"]; bp_ = res["view"][names[2]]["rec"]
rows_, cols_, hh = E.pair_hits(es["view"].R, bi_, 10); _, _, hp = E.pair_hits(es["view"].R, bp_, 10)
wmask = wm[rows_]
pct = ctx.pop_pct[cols_]
pb = pd.cut(pct, [-.01, .5, .9, .99, 1.0], labels=["tail (bottom 50%)", "middle (50-90%)", "upper (90-99%)", "top 1%"])
out = []
for b_ in pb.categories:
    mk = wmask & (pb == b_)
    if mk.sum() < MIN_N: continue
    for n_, h_ in ((head_name, hh), (names[2], hp)):
        m, lo, hi = E.boot_means({"h": h_.astype(float)}, mk, BOOT)["h"]; out.append({"bucket": str(b_), "model": n_, "m": m, "lo": lo, "hi": hi, "n": int(mk.sum())})
if out:
    po = pd.DataFrame(out); bks = list(dict.fromkeys(po.bucket)); fig, ax = plt.subplots(figsize=(8, 3.6)); w = .38
    for i, n_ in enumerate((head_name, names[2])):
        t = po[po.model == n_].set_index("bucket").reindex(bks); ax.bar(np.arange(len(bks)) + (i - .5) * w, t.m, w, yerr=V.ci_err(t.m, t.lo, t.hi), capsize=2, label=n_)
    ax.set_xticks(range(len(bks))); ax.set_xticklabels([f"{b}\n(n={int(po[po.bucket == b].n.iloc[0]):,})" for b in bks], fontsize=8); ax.set_ylabel("share of wanted pairs found (top 10)"); ax.legend(fontsize=8); ax.set_title("Error analysis by item popularity")
    h_ = po[po.model == head_name].set_index("bucket").m
    rep.fig(fig, "error_by_item_popularity", f"For '{head_name}' the share of wanted pairs found is {h_.iloc[0]:.3f} for {h_.index[0]} items and {h_.iloc[-1]:.3f} for {h_.index[-1]} items. {'The model finds popular items far more easily than unpopular ones, the usual popularity bias.' if h_.iloc[-1] > 2 * max(h_.iloc[0], 1e-9) else 'Success is spread more evenly over popularity levels.'} Pairs are treated as independent in the ranges.", "16. Error analysis")

# %%
ic, parent, root = load_categories()
rt = root.reindex(ctx.vocab.items[cols_]).values
dfc = pd.DataFrame({"root": rt, "hit": hh, "w": wmask}); dfc = dfc[dfc.w & dfc.root.notna()]
cc = dfc.groupby("root").hit.agg(["mean", "size"]).sort_values("size", ascending=False)
cc = cc[cc["size"] >= MIN_N].head(10)
if len(cc):
    ci = [E.boot_means({"h": dfc[dfc.root == r_].hit.astype(float)}, np.ones((dfc.root == r_).sum(), bool), BOOT)["h"] for r_ in cc.index]
    fig, ax = plt.subplots(figsize=(8, 3.6)); m = np.array([c[0] for c in ci]); lo = np.array([c[1] for c in ci]); hi = np.array([c[2] for c in ci])
    ax.bar(range(len(cc)), m, yerr=V.ci_err(m, lo, hi), capsize=2, color="#b279a2"); ax.set_xticks(range(len(cc))); ax.set_xticklabels([f"{int(r_)}\n(n={int(n_)})" for r_, n_ in zip(cc.index, cc["size"])], fontsize=7.5)
    ax.set_xlabel("top-level category id (and wanted pairs)"); ax.set_ylabel("share found in top 10"); ax.set_title("Error analysis by category" + (" (synthetic categories in smoke mode)" if SMOKE else ""))
    rep.fig(fig, "error_by_category", f"Across the {len(cc)} biggest top-level categories the share of wanted items found ranges from {m.min():.3f} (category {int(cc.index[int(m.argmin())])}) to {m.max():.3f} (category {int(cc.index[int(m.argmax())])}); the spread is {'wider' if m.max()-m.min() > np.mean(hi-lo)/2 else 'narrower'} than a typical 95% half-width ({np.mean(hi-lo)/2:.3f}).", "16. Error analysis")
else:
    print("no category has enough pairs")

# %%
last = ctx.ev.groupby("user").ts.max().reindex(es["view"].keys)
dsl = ((sp_["exam_start"] - last).dt.total_seconds() / 86400).values
rb = pd.cut(dsl, [-1, 1, 3, 7, 14, 10**4], labels=["<1 day", "1-3", "3-7", "7-14", "14+"])
rows = []
for b_ in rb.categories:
    mk = wm & (rb == b_)
    if mk.sum() < MIN_N: continue
    m, lo, hi = E.boot_means({"h": res["view"][head_name]["pu"]["hit10"]}, mk, BOOT)["h"]; rows.append({"bucket": str(b_), "m": m, "lo": lo, "hi": hi, "n": int(mk.sum())})
if rows:
    rc_ = pd.DataFrame(rows); fig, ax = plt.subplots(figsize=(6.8, 3.4)); ax.errorbar(range(len(rc_)), rc_.m, yerr=V.ci_err(rc_.m, rc_.lo, rc_.hi), fmt="o-", capsize=3)
    ax.set_xticks(range(len(rc_))); ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(rc_.bucket, rc_.n)]); ax.set_xlabel("time since the visitor's last event before the exam"); ax.set_ylabel("hit@10 (views)"); ax.set_title("Response curve: how fresh is the history")
    rep.fig(fig, "response_recency", f"For '{head_name}' hit@10 is {rc_.m.iloc[0]:.3f} when the last event was {rc_.bucket.iloc[0]} ago and {rc_.m.iloc[-1]:.3f} when it was {rc_.bucket.iloc[-1]} ago. {'Fresher history works better.' if rc_.m.iloc[0] > rc_.m.iloc[-1] else 'Fresh history does not work better here.'}", "16. Error analysis")

# %%
b_ = pd.DataFrame({n_: {"cov": res["view"][n_]["beyond"]["coverage10"], "pop": res["view"][n_]["beyond"]["pop_pct10"], "hit": V.get(tv, n_, "hit", 10)} for n_ in names}).T
real = b_.drop(index="Random items", errors="ignore")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8)); ax[0].scatter(100 * b_["cov"], b_.hit, s=60)
OFF = [(-6, -4, "right"), (-6, 7, "right"), (6, -8, "left")]  # the three best points sit close together; by coverage order their labels go left, up-left and right
for i_, (n_, r_) in enumerate(pd.concat([b_.nlargest(3, "hit").sort_values("cov"), b_.drop(b_.nlargest(3, "hit").index)]).iterrows()): ox_, oy_, ha_ = OFF[i_] if i_ < 3 else (4, 3, "left"); ax[0].annotate(V.short(n_, 16).replace("\n", " "), (100 * r_["cov"], r_.hit), fontsize=6.5, xytext=(ox_, oy_), textcoords="offset points", ha=ha_)
ax[0].set_xscale("symlog", linthresh=.1); ax[0].set_xticks([.1, 1, 10]); ax[0].set_xticklabels(["0.1", "1", "10"]); fig.subplots_adjust(wspace=.7); ax[0].set_xlabel("coverage at 10 (% of catalogue)"); ax[0].set_ylabel("hit@10"); ax[0].set_title("EXAM accuracy against coverage")
ax[1].barh([V.short(i, 22).replace("\n", " ") for i in b_.index][::-1], b_["pop"].values[::-1], color="#c0504d"); ax[1].set_xlim(0, 1); ax[1].set_xlabel("popularity percentile of top 10"); ax[1].set_title("Popularity bias")
rep.fig(fig, "exam_coverage_popularity", f"'{real['cov'].idxmax()}' has the widest coverage among non-random models ({100*real['cov'].max():.2f}%), and every non-random model recommends items from the very top of the popularity ranking (average percentile {real['pop'].min():.2f} to {real['pop'].max():.2f}), so that scale hardly separates them. The exam winner '{top}' covers {100*b_['cov'][top]:.2f}% of the catalogue.", "16. Error analysis")
rep.result("EXAM coverage@10 of best model %", float(100 * b_["cov"][top]))

# %% [markdown]
# ## 5. Why was this recommended? Two methods
# **Method 1: take things away.** Hide one of the visitor's history slots (newest, second newest, ...) and measure how much hit@10 falls. **Method 2: shuffle.** Give every visitor somebody else's history. If personal history matters, hit@10 should fall towards the popular-list level. Both use the item-item cosine model, which is linear, so its scores can also be split exactly by history item (shown with real examples below).

# %%
lin = next(m for m in models if family(m.name) == "Item-item cosine")
smp = np.flatnonzero(wm)[: (1500 if SMOKE else 5000)]
if len(smp) >= MIN_N:
    keys = es["view"].keys[smp]; Rm = es["view"].R[smp]; Sn = es["view"].Seen[smp]
    pt = R.pair_table(ctx.ev[ctx.ev.user.isin(keys)], ctx.vocab, WEIGHTS, R.N_LAST, "user")
    def h10(H, model=lin):
        rec = model.recommend(H, 10, Sn); return float(E.per_user(rec, Rm, (10,))[0]["hit10"].mean())
    Hfull = R.to_csr(pt, keys, ctx.n_items, R.DECAY); base_h = h10(Hfull)
    drops = [base_h - h10(R.to_csr(pt[pt["rank"] != s_], keys, ctx.n_items, R.DECAY)) for s_ in range(5)]
    perm = [h10(Hfull[np.random.default_rng(s).permutation(len(keys))]) for s in range(3)]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.5))
    ax[0].bar([f"{i+1}" for i in range(5)], drops, color="#4c78a8"); ax[0].set_xlabel("history slot hidden (1 = newest item)"); ax[0].set_ylabel("drop in hit@10"); ax[0].set_title("Method 1: hide one slot")
    ax[1].bar(["real history", "shuffled history"], [base_h, float(np.mean(perm))], yerr=[0, float(np.std(perm))], color=["#54a24b", "#c0504d"]); ax[1].set_ylabel("hit@10"); ax[1].set_title("Method 2: shuffle histories")
    rep.fig(fig, "interpretation_two_methods", f"Hiding the newest item costs {drops[0]:+.3f} hit@10 and the 5th newest {drops[4]:+.3f}, so {'recent items carry the most signal' if drops[0] >= max(drops[1:]) else 'older items matter about as much as the newest'}. Shuffling histories across visitors moves hit@10 from {base_h:.3f} to {np.mean(perm):.3f} (spread {np.std(perm):.3f}), so personal history {'does' if base_h - np.mean(perm) > 2 * np.std(perm) else 'does not clearly'} matter. Both methods agree: {'yes' if drops[0] > 0 and base_h > np.mean(perm) else 'no'}.", "17. Interpretation")
    rep.result("EXAM hit@10 real vs shuffled history", f"{base_h:.3f} vs {np.mean(perm):.3f}")

# %%
cv = next(m for m in models if family(m.name) == "Co-visit")
def label(j): return f"{int(ctx.vocab.items[j])} (cat {int(ic.get(int(ctx.vocab.items[j]), -1))})"
H_, S_, R_, K_ = es["view"].H, es["view"].Seen, es["view"].R, es["view"].keys
ex_rec = lin.recommend(H_[:400], 5, S_[:400])
hits = [i for i in range(len(ex_rec)) if wm[i] and R_[i, ex_rec[i]].sum() > 0][:3]; miss = [i for i in range(len(ex_rec)) if wm[i] and i not in hits and H_[i].nnz >= 2][:3]
rows = []
for i in hits + miss:
    hist = H_[i].indices[np.argsort(-H_[i].data)][:3]
    rows.append({"visitor": int(K_[i]), "recently looked at": ", ".join(label(j) for j in hist), "top 5 recommended": ", ".join(("*" if R_[i, j] else "") + label(j) for j in ex_rec[i]), "wanted later": ", ".join(label(j) for j in R_[i].indices[:3]), "found": i in hits})
ex = pd.DataFrame(rows); pd.set_option("display.max_colwidth", 90); display(ex)
if len(ex):
    fig, ax = plt.subplots(figsize=(14, 0.7 + 1.1 * len(ex))); ax.axis("off")
    tb = ax.table(cellText=[[textwrap.fill(str(v), 34) for v in r] for r in ex.values], colLabels=list(ex.columns), loc="center", cellLoc="left"); tb.auto_set_font_size(False); tb.set_fontsize(6.5); tb.scale(1, 3.2)
    rep.fig(fig, "example_recommendations", f"{int(ex.found.sum())} of {len(ex)} example visitors got at least one wanted item in their top 5 from '{lin.name}' (a * marks a found item). Items are anonymous ids with their category, so the table shows the mechanics, and the evidence for each pick is on the next figures.", "17. Interpretation")

# %%
if len(ex):
    i = (hits + miss)[0]; hist = H_[i].indices[np.argsort(-H_[i].data)][:5]
    recs_ = ex_rec[i][:3]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
    cm = np.array([[cv.C[h, j] for j in recs_] for h in hist], float)
    im = ax[0].imshow(cm, cmap="Blues"); ax[0].set_xticks(range(len(recs_))); ax[0].set_xticklabels([f"rec {k+1}" for k in range(len(recs_))]); ax[0].set_yticks(range(len(hist))); ax[0].set_yticklabels([f"history {k+1}" for k in range(len(hist))])
    for a_ in range(cm.shape[0]):
        for b2 in range(cm.shape[1]): ax[0].text(b2, a_, f"{int(cm[a_, b2])}", ha="center", va="center", fontsize=9)
    ax[0].set_title("Sessions containing both items (co-visit counts)"); ax[0].grid(False)
    ctr = R.contributions(lin, H_[i], int(recs_[0])); ks_c = list(ctr)
    ax[1].barh([f"history item {label(k)}" for k in ks_c][::-1], [ctr[k] for k in ks_c][::-1], color="#54a24b"); ax[1].set_xlabel("share of the cosine score of recommendation 1"); ax[1].set_title("Score split by history item (exact for a linear model)")
    tot = sum(ctr.values()) or 1
    rep.fig(fig, "why_this_recommendation", f"For visitor {int(K_[i])}, recommendation 1 ({label(int(recs_[0]))}) gets {100*max(ctr.values(), default=0)/tot:.0f}% of its score from a single history item, and its best-matching history item shares {int(cm[:, 0].max())} session(s) with it in the training data. Larger counts mean more sessions agree; small counts mean the pick rests on thin evidence.", "17. Interpretation")

# %%
supp = []
for i in range(min(400, len(ex_rec))):
    if H_[i].nnz == 0: continue
    h = H_[i].indices[np.argmax(H_[i].data)]; supp.append(float(cv.C[h, ex_rec[i][0]]))
supp = np.array(supp)
if len(supp):
    fig, ax = plt.subplots(figsize=(6.8, 3.4)); ax.hist(np.clip(supp, 0, 50), bins=25, color="#4c78a8"); ax.set_xlabel("sessions containing both the newest history item and recommendation 1 (50 = 50 or more)"); ax.set_ylabel("visitors"); ax.set_title("How much evidence backs the top pick?")
    rep.fig(fig, "evidence_strength", f"For {len(supp)} warm exam visitors, the median top pick shares {np.median(supp):.0f} session(s) with the newest history item; {100*(supp < 3).mean():.0f}% rest on fewer than 3 sessions. Picks with so little support are the first place to look when a recommendation seems odd.", "17. Interpretation")

# %% [markdown]
# ## Summary

# %%
gap_b = E.boot_means({'d': res['view'][top]['pu']['hit10'] - res['view'][bl[0]]['pu']['hit10']}, es['view'].warm, BOOT)['d']
summ = pd.DataFrame({"hit@10 (views)": tv[(tv.metric == "hit") & (tv.k == 10)].set_index("model")["mean"], "recall@10": tv[(tv.metric == "recall") & (tv.k == 10)].set_index("model")["mean"], "MRR@20": tv[tv.metric == "mrr"].set_index("model")["mean"],
                     "coverage@10 %": 100 * b_["cov"], "popularity pct": b_["pop"]}).reindex(names).round(4)
display(summ)
fig, ax = plt.subplots(figsize=(11, 0.6 + 0.4 * len(summ))); ax.axis("off")
tb = ax.table(cellText=summ.reset_index().values.astype(str), colLabels=["model"] + list(summ.columns), loc="center"); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.5); tb.auto_set_column_width(col=list(range(len(summ.columns) + 1)))
rep.fig(fig, "exam_scoreboard", f"Exam scoreboard on {nW:,} warm visitors. Best hit@10 {topv:.3f} ('{top}') against {bl[1]:.3f} for the best simple baseline ('{bl[0]}'); the paired gap is {gap_b[0]:+.3f} (95% range {gap_b[1]:+.3f} to {gap_b[2]:+.3f}), which is {'clearly above zero' if gap_b[1] > 0 else 'not clearly above zero'}.", "13. Final exam")
rep.result("EXAM gain over best baseline hit@10", float(topv - bl[1]))
print(rep.count(), "figures in this notebook run")
