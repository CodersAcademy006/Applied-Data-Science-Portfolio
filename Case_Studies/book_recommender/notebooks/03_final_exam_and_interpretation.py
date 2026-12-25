# %% [markdown]
# # Book recommender, part 3: the sealed exam, error analysis and why a recommendation was made
#
# **The question, again.** Do personalised book lists beat "most popular", and how much of that survives on ratings no model or tuning step has ever seen?
#
# **The exam.** The exam ratings are the 20% of each reader's ratings I set aside at the start. Models are now refit on train plus validation, with the settings frozen in part 2, and scored once. Nothing is tuned here.
#
# **Plan**
# 1. The headline numbers with bootstrap ranges and paired gaps.
# 2. Variety: coverage, popularity bias, how unequally books are shown.
# 3. What counts as a hit (rating threshold).
# 4. Where the model fails: readers, books, genres, authors.
# 5. Cold start on the exam: readers with little history, books with none.
# 6. Rating prediction and calibration.
# 7. Why was a book recommended? Two methods: scramble or thin out the history, and switch parts of the hybrid off. Plus real examples.
#
# **Words I use**
# * **Paired gap**: for each reader, model A's score minus model B's score, averaged; the bootstrap range is on that average. Comparing two models on the same readers is stricter than comparing their separate ranges.
# * **Calibration**: when the model says "about 4.1 stars", do those books really average about 4.1?
# * **Ablation**: switch one ingredient off and see how much the result falls.

# %%
import sys, pathlib, warnings, time, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import scipy.sparse as sp
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, recs as R, evalrec as E
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/book_recommender_smoke" if D.SMOKE else PROJ)
if D.SMOKE: rep.res.update(json.loads((pathlib.Path("/tmp/book_recommender_smoke/reports/results.json")).read_text()))
N = 10000; BOOT = D.BOOT
cfg = rep.res["final item-item settings"]; SVD_K = rep.res["final SVD factors"]; HW = rep.res["chosen hybrid weights"]
print("frozen settings:", cfg, SVD_K, HW)
with stage("load and split", 300):
    r, books, info = D.load_clean(); r, cold = D.split(r)
    nu = int(r.u.max()) + 1; T, vocab = D.tag_matrix(books)
pop_pct = books.ratings_count.rank(pct=True).values; share = (books.ratings_count / books.ratings_count.sum()).values
cold_mask = np.zeros(N, bool); cold_mask[cold] = True
train = r[r.part.isin(["train", "val", "light"])]
assert not r.loc[train.index].part.isin(["exam", "cold_exam"]).any()
ctx = R.Ctx(D.csr(train, nu, N, "rating"), books, T, cold)
users = D.pick_eval_users(r, "exam")
H = E.hist_matrix(r, ["train", "val", "light"], users, N); Rel = E.rel_matrix(r, "exam", users, N)
assert H.multiply(Rel).nnz == 0
IDX = E.boot_idx(len(users), BOOT)
print(f"exam readers: {len(users):,} | history ratings used: {len(train):,} | exam ratings never seen before this notebook: {int((r.part=='exam').sum()):,}")
rep.result("exam readers", int(len(users)))
def bars(ax, names, stats, colors=None):
    m = np.array([s[0] for s in stats]); lo = np.array([s[1] for s in stats]); hi = np.array([s[2] for s in stats])
    ax.bar(names, m, yerr=np.vstack([m - lo, hi - m]), color=colors or "#4c78a8", capsize=3)
def fit(m): m.fit(ctx); return m
rnd, pf, pg, tr, au = [fit(m) for m in (R.Random(), R.PopFile(), R.PopGR(), R.TopRated(), R.SameAuthor())]
knn = fit(R.ItemKNN(cfg["k"], cfg["damping"], cfg["kind"], cfg["history"])); svd = fit(R.SVD(SVD_K)); con = fit(R.Content())
hy = R.Hybrid([knn, svd, con, au, pg], [HW[k] for k in ("neighbours", "SVD", "tags", "author", "Goodreads popularity")], "Hybrid")
models = [rnd, pf, pg, tr, au, knn, svd, con, hy]
with stage("exam scoring", 900): ex = {m.name: E.run(m, H, Rel) for m in models}

# %% [markdown]
# ## 1. The headline numbers

# %%
names = [m.name for m in models]; st = {n: E.boot(ex[n]["hit10"], idx=IDX) for n in names}
display(pd.DataFrame({n: {"hit@10": st[n][0], "low": st[n][1], "high": st[n][2], "recall@10": ex[n]["recall10"].mean(), "ndcg@10": ex[n]["ndcg10"].mean()} for n in names}).T.round(4))
fig, ax = plt.subplots(figsize=(9.5, 3.9)); bars(ax, names, [st[n] for n in names]); ax.set_ylabel("hit@10 on the sealed exam"); ax.tick_params(axis="x", rotation=28); ax.set_title("Exam: hit@10 with 95% ranges")
best_pop = max([pf.name, pg.name], key=lambda n: st[n][0]); best = max(names, key=lambda n: st[n][0])
rep.fig(fig, "exam_hit", f"On {len(users):,} exam readers the best model is '{best}' with hit@10 {st[best][0]:.3f} (range {st[best][1]:.3f} to {st[best][2]:.3f}); the best popularity list ('{best_pop}') scores {st[best_pop][0]:.3f} and random books {st[rnd.name][0]:.3f}.", "1. Headline")
for k_, n in [("exam hit@10 random", rnd.name), ("exam hit@10 most rated in file", pf.name), ("exam hit@10 goodreads popular", pg.name), ("exam hit@10 highest average", tr.name), ("exam hit@10 same author", au.name),
              ("exam hit@10 item-item", knn.name), ("exam hit@10 SVD", svd.name), ("exam hit@10 tags", con.name), ("exam hit@10 hybrid", hy.name)]:
    rep.result(k_, float(st[n][0])); rep.result(k_ + " low", float(st[n][1])); rep.result(k_ + " high", float(st[n][2]))
rep.result("exam hit@10 best simple rule", float(max(st[n][0] for n in (pf.name, pg.name, tr.name, au.name))))

# %%
pairs = [(hy.name, pg.name), (hy.name, au.name), (hy.name, knn.name), (hy.name, con.name), (knn.name, pg.name), (con.name, pg.name)]
gp = [(a, b, *E.paired(ex[a]["hit10"], ex[b]["hit10"], IDX)) for a, b in pairs]
fig, ax = plt.subplots(figsize=(8, 3.6)); y = np.arange(len(gp))[::-1]
ax.errorbar([g[2] for g in gp], y, xerr=[[g[2] - g[3] for g in gp], [g[4] - g[2] for g in gp]], fmt="o", capsize=3); ax.axvline(0, color="k", ls=":")
ax.set_yticks(y); ax.set_yticklabels([f"{a} minus {b}" for a, b, *_ in gp], fontsize=8); ax.set_xlabel("paired gap in hit@10 (95% range)"); ax.set_title("Who beats whom, on the same readers")
g0 = gp[0]; gh = gp[1]
rep.fig(fig, "exam_paired_gaps", f"Hybrid minus the Goodreads popularity list is {g0[2]:+.3f} ({g0[3]:+.3f} to {g0[4]:+.3f}). Hybrid minus the same-author rule is {gh[2]:+.3f} ({gh[3]:+.3f} to {gh[4]:+.3f}), and hybrid minus item-item cosine alone {gp[2][2]:+.3f} ({gp[2][3]:+.3f} to {gp[2][4]:+.3f}); a range that includes 0 means a tie.", "1. Headline")
rep.result("exam gap hybrid minus popular", float(g0[2])); rep.result("exam gap hybrid minus popular low", float(g0[3])); rep.result("exam gap hybrid minus popular high", float(g0[4]))
rep.result("exam gap hybrid minus same author", float(gh[2])); rep.result("exam gap hybrid minus item-item", float(gp[2][2]))

# %%
ks = [5, 10, 20]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for n in (rnd.name, pg.name, au.name, knn.name, con.name, hy.name): ax.plot(ks, [ex[n][f"hit{k}"].mean() for k in ks], "o-", label=n)
ax.set_xticks(ks); ax.set_xlabel("list length k"); ax.set_ylabel("hit rate"); ax.legend(fontsize=7); ax.set_title("Exam hit rate by list length")
rep.fig(fig, "exam_by_k", f"At k = 20 the hybrid reaches {ex[hy.name]['hit20'].mean():.3f} (k = 5: {ex[hy.name]['hit5'].mean():.3f}) and the Goodreads popularity list {ex[pg.name]['hit20'].mean():.3f} (k = 5: {ex[pg.name]['hit5'].mean():.3f}); the hybrid with 5 books minus the popularity list with 20 books is {ex[hy.name]['hit5'].mean() - ex[pg.name]['hit20'].mean():+.3f}.", "1. Headline")

# %%
vk = {"Random": "val hit@10 random", "Goodreads popular": "val hit@10 best popularity list", "Same author": "val hit@10 same author", "Item-item": "val hit@10 tuned neighbours", "Hybrid": "val hit@10 hybrid"}
ek = {"Random": rnd.name, "Goodreads popular": pg.name, "Same author": au.name, "Item-item": knn.name, "Hybrid": hy.name}
vv = [rep.res[v] for v in vk.values()]; ee = [ex[ek[k]]["hit10"].mean() for k in vk]
fig, ax = plt.subplots(figsize=(7.5, 3.6)); x = np.arange(len(vk)); ax.bar(x - .2, vv, .4, label="validation (part 2)", color="#f58518"); ax.bar(x + .2, ee, .4, label="exam (this notebook)", color="#e45756"); ax.set_xticks(x); ax.set_xticklabels(list(vk), fontsize=8); ax.set_ylabel("hit@10"); ax.legend(); ax.set_title("Validation against exam")
dd = np.array(ee) - np.array(vv)
rep.fig(fig, "val_vs_exam", f"Exam minus validation hit@10 ranges from {dd.min():+.3f} to {dd.max():+.3f}; the hybrid moved by {dd[-1]:+.3f} ({vv[-1]:.3f} to {ee[-1]:.3f}). Exam readers have more of their history available (validation ratings are added), so small rises are expected and a large fall would signal over-tuning.", "1. Headline")
rep.result("exam minus validation, hybrid", float(dd[-1]))

# %% [markdown]
# ## 2. Variety and popularity bias on the exam

# %%
bp = {n: E.beyond(ex[n]["top"], 10, pop_pct, N, share) for n in names}
show = [rnd.name, pg.name, au.name, knn.name, svd.name, con.name, hy.name]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
for a, key, lab in zip(ax, ["coverage", "pop_pct", "gini", "novelty"], ["coverage (share of 10,000 books shown)", "avg popularity percentile of top 10", "Gini of exposure", "novelty (higher = rarer)"]):
    a.barh(show, [bp[n][key] for n in show], color="#4c78a8"); a.set_xlabel(lab, fontsize=8)
    if key != "coverage": a.set_yticklabels([])
rep.fig(fig, "exam_beyond", f"The hybrid shows {100*bp[hy.name]['coverage']:.0f}% of the catalogue to at least one reader (popularity list: {100*bp[pg.name]['coverage']:.2f}%), with picks at popularity percentile {bp[hy.name]['pop_pct']:.2f} and a Gini of exposure {bp[hy.name]['gini']:.2f}; the same-author rule covers {100*bp[au.name]['coverage']:.0f}% and item-item {100*bp[knn.name]['coverage']:.0f}%.", "2. Variety")
for n_, k_ in [(hy.name, "hybrid"), (knn.name, "item-item"), (con.name, "tags"), (pg.name, "goodreads popular")]:
    rep.result(f"exam coverage % {k_}", float(100 * bp[n_]["coverage"])); rep.result(f"exam popularity percentile {k_}", float(bp[n_]["pop_pct"])); rep.result(f"exam gini {k_}", float(bp[n_]["gini"]))

# %%
fig, ax = plt.subplots(figsize=(6, 4))
for n in (rnd.name, pg.name, knn.name, con.name, hy.name):
    c = np.sort(np.bincount(ex[n]["top"][:, :10].ravel(), minlength=N).astype(float)); cs = np.cumsum(c) / c.sum(); ax.plot(np.arange(1, N + 1) / N * 100, cs * 100, label=n)
ax.plot([0, 100], [0, 100], "k:", lw=1); ax.set_xlabel("% of books (least shown first)"); ax.set_ylabel("cumulative % of top-10 slots"); ax.legend(fontsize=7); ax.set_title("How unequally are the slots shared?")
c = np.bincount(ex[hy.name]["top"][:, :10].ravel(), minlength=N); top20 = np.sort(c)[::-1][:20].sum() / c.sum() * 100
rep.fig(fig, "exposure_lorenz", f"The 20 most-shown books take {top20:.1f}% of the hybrid's top-10 slots (an even spread would be {20/N*100:.1f}%). The popularity list gives 100% of the slots to 10 books.", "2. Variety")
rep.result("hybrid top 20 books share of slots %", float(top20))
top_books = books.set_index("item").title.reindex(np.argsort(-c)[:10]).to_frame("title").assign(times_shown=np.sort(c)[::-1][:10])
display(top_books)

# %%
# %% [markdown]
# ## 2b. The popularity trap on the exam
# A held-out like is **easy to find** if it is by an author whose book the reader already liked or is one of the 200 most popular Goodreads books; all others are **hard to find** (definition and reasons in part 2). The sweet-spot penalties below were chosen on validation in part 2 and are applied here without change.

# %%
es = E.easy_setup(H, ctx.A, ctx.author_id, ctx.gr)
trap = {n: E.trap_scores(ex[n]["top"], Rel, es) for n in names}
tn = [pg.name, au.name, knn.name, svd.name, con.name, hy.name]
hs = {n: E.boot(trap[n]["hard_hit"], idx=IDX) for n in tn}
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4)); x = np.arange(len(tn))
ax[0].bar(x - .2, [st[n][0] for n in tn], .4, label="any held-out like", color="#4c78a8"); ax[0].bar(x + .2, [hs[n][0] for n in tn], .4, yerr=np.array([[hs[n][0] - hs[n][1], hs[n][2] - hs[n][0]] for n in tn]).T, capsize=3, label="only hard-to-find likes", color="#e45756")
ax[0].set_xticks(x); ax[0].set_xticklabels(tn, rotation=30, ha="right", fontsize=7); ax[0].set_ylabel("exam hit@10"); ax[0].set_ylim(0, max(st[n][0] for n in tn) * 1.3); ax[0].legend(fontsize=7, loc="upper left"); ax[0].set_title("Accuracy with and without easy hits")
ax[1].bar(x, [100 * trap[n]["easy_share"] for n in tn], color="#f58518"); ax[1].set_xticks(x); ax[1].set_xticklabels(tn, rotation=30, ha="right", fontsize=7); ax[1].set_ylabel("% of the model's hits that were easy"); ax[1].set_title("Share of hits that were easy")
rep.fig(fig, "exam_trap_models", f"On the exam {100*trap[hy.name]['easy_pairs_share']:.0f}% of held-out likes are easy to find. The hybrid scores {st[hy.name][0]:.3f} on any like and {hs[hy.name][0]:.3f} on hard-to-find likes (range {hs[hy.name][1]:.3f} to {hs[hy.name][2]:.3f}); {100*trap[hy.name]['easy_share']:.0f}% of its hits and {100*trap[hy.name]['easy_slots']:.0f}% of its top-10 slots are easy. The same-author rule has {100*trap[au.name]['easy_share']:.0f}% easy hits and the popularity list {100*trap[pg.name]['easy_share']:.0f}%, which is true by construction because those two rules only list easy books.", "2. Variety and the trap")
rep.result("exam share of held-out likes that are easy %", float(100 * trap[hy.name]["easy_pairs_share"]))
for n_, k_ in [(hy.name, "hybrid"), (knn.name, "item-item"), (con.name, "tags"), (au.name, "same author"), (pg.name, "goodreads popular")]:
    rep.result(f"exam easy share of hits % {k_}", float(100 * trap[n_]["easy_share"])); rep.result(f"exam hard-to-find hit@10 {k_}", float(hs[n_][0] if n_ in hs else E.boot(trap[n_]["hard_hit"], idx=IDX)[0]))
rep.result("exam hybrid easy slots %", float(100 * trap[hy.name]["easy_slots"]))

# %%
SW_ = (float(rep.res["sweet spot popularity penalty"]), float(rep.res["sweet spot author penalty"]))
variants = [("no penalty", (0, 0)), ("popularity penalty only", (SW_[0], 0)), ("author penalty only", (0, SW_[1])), ("sweet spot (both)", SW_)]
vr = {}
for lab, (lp, la) in variants:
    o = ex[hy.name] if (lp, la) == (0, 0) else E.run(R.EasyPenalty(hy, lp, la, ctx.gr, ctx.A), H, Rel)
    t = E.trap_scores(o["top"], Rel, es); vr[lab] = (o, t, E.beyond(o["top"], 10, pop_pct, N, share))
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8)); labs = [v[0] for v in variants]
bars(ax[0], labs, [E.boot(vr[l][0]["hit10"], idx=IDX) for l in labs]); ax[0].set_ylabel("hit@10, any like"); ax[0].tick_params(axis="x", rotation=25, labelsize=7); ax[0].set_title("Any like")
bars(ax[1], labs, [E.boot(vr[l][1]["hard_hit"], idx=IDX) for l in labs], "#e45756"); ax[1].set_ylabel("hit@10, hard-to-find likes"); ax[1].tick_params(axis="x", rotation=25, labelsize=7); ax[1].set_title("Hard-to-find likes")
ax[2].bar(labs, [100 * vr[l][2]["coverage"] for l in labs], color="#54a24b"); ax[2].set_ylabel("coverage %"); ax[2].tick_params(axis="x", rotation=25, labelsize=7); ax[2].set_title("Variety")
gh_ = E.paired(vr["sweet spot (both)"][1]["hard_hit"], vr["no penalty"][1]["hard_hit"], IDX); ga_ = E.paired(vr["sweet spot (both)"][0]["hit10"], vr["no penalty"][0]["hit10"], IDX)
rep.fig(fig, "exam_trap_sweetspot", f"Applying the validation sweet spot (popularity {SW_[0]:g}, author {SW_[1]:g}) to the exam changes hard-to-find hit@10 by {gh_[0]:+.3f} (range {gh_[1]:+.3f} to {gh_[2]:+.3f}), any-like hit@10 by {ga_[0]:+.3f} ({ga_[1]:+.3f} to {ga_[2]:+.3f}) and coverage from {100*vr['no penalty'][2]['coverage']:.0f}% to {100*vr['sweet spot (both)'][2]['coverage']:.0f}%; easy slots go from {100*vr['no penalty'][1]['easy_slots']:.0f}% to {100*vr['sweet spot (both)'][1]['easy_slots']:.0f}%.", "2. Variety and the trap")
rep.result("exam popularity-only hard-to-find hit@10", float(vr["popularity penalty only"][1]["hard_hit"].mean())); rep.result("exam author-only hard-to-find hit@10", float(vr["author penalty only"][1]["hard_hit"].mean())); rep.result("exam sweet spot any-like hit@10", float(vr["sweet spot (both)"][0]["hit10"].mean()))
rep.result("exam sweet spot gap hard-to-find hit@10", float(gh_[0])); rep.result("exam sweet spot gap hard-to-find low", float(gh_[1])); rep.result("exam sweet spot gap hard-to-find high", float(gh_[2]))
rep.result("exam sweet spot gap any-like hit@10", float(ga_[0])); rep.result("exam sweet spot coverage %", float(100 * vr["sweet spot (both)"][2]["coverage"])); rep.result("exam no penalty coverage %", float(100 * vr["no penalty"][2]["coverage"]))
rep.result("exam sweet spot hard-to-find hit@10", float(vr["sweet spot (both)"][1]["hard_hit"].mean())); rep.result("exam no penalty hard-to-find hit@10", float(vr["no penalty"][1]["hard_hit"].mean()))

# %% [markdown]
# ## 3. What counts as a hit?
# **Why:** "liked" means 4 or 5 stars by my choice. If the verdict flips for other choices, the choice drives the story.

# %%
rows = []
for lab, thr in [("3 stars or more", 3), ("4 stars or more (headline)", 4), ("5 stars only", 5)]:
    Rl = E.rel_matrix(r, "exam", users, N, like=thr); keep = np.asarray(Rl.sum(1)).ravel() > 0
    for n in (pg.name, au.name, knn.name, hy.name):
        o = E.run({pg.name: pg, au.name: au, knn.name: knn, hy.name: hy}[n], H, Rl); rows.append((lab, n, o["hit10"][keep].mean(), int(keep.sum())))
th = pd.DataFrame(rows, columns=["target", "model", "hit", "n"]); pv = th.pivot(index="target", columns="model", values="hit").reindex(["3 stars or more", "4 stars or more (headline)", "5 stars only"])
fig, ax = plt.subplots(figsize=(8, 3.6)); pv.plot(kind="bar", ax=ax, rot=0); ax.set_xlabel("what counts as a relevant book"); ax.set_ylabel("hit@10 (readers with at least one such book)"); ax.legend(fontsize=7); ax.set_title("Sensitivity to the like threshold")
ratio = (pv[hy.name] / pv[pg.name].clip(lower=1e-9))
rep.fig(fig, "threshold_sensitivity", f"The hybrid beats the Goodreads popularity list under every definition (ratios {', '.join(f'{v:.0f}x' for v in ratio.values)} for 3+, 4+ and 5 stars only); {'the order of the models never changes' if len({tuple(pv.loc[i].sort_values().index) for i in pv.index}) == 1 else 'the order of some models changes'}. Readers counted differ by definition: {', '.join(str(int(x)) for x in th.groupby('target', sort=False).n.first().reindex(pv.index).values)}.", "3. Hit definition")

# %% [markdown]
# ## 4. Where does the model fail?

# %%
nh = np.asarray((H > 0).sum(1)).ravel()
bins = pd.cut(nh, [0, 3, 6, 12, 30, 1000], labels=["<=3", "4-6", "7-12", "13-30", "31+"])
rows = []
for n in (pg.name, au.name, knn.name, con.name, hy.name):
    for b_ in bins.categories:
        m_ = np.asarray(bins == b_)
        if m_.sum() >= 15: rows.append((n, str(b_), ex[n]["hit10"][m_].mean(), int(m_.sum())))
hb = pd.DataFrame(rows, columns=["model", "history", "hit", "n"]); pv = hb.pivot(index="history", columns="model", values="hit").reindex([str(b) for b in bins.categories if str(b) in set(hb.history)])
fig, ax = plt.subplots(figsize=(8, 3.8)); pv.plot(kind="bar", ax=ax, rot=0); ax.set_xlabel("ratings in the reader's history"); ax.set_ylabel("hit@10"); ax.legend(fontsize=7); ax.set_title("Exam hit rate by history length")
rep.fig(fig, "hit_by_history", f"The hybrid scores {pv[hy.name].iloc[0]:.3f} for readers with {pv.index[0]} ratings and {pv[hy.name].iloc[-1]:.3f} for readers with {pv.index[-1]}; the popularity list stays between {pv[pg.name].min():.3f} and {pv[pg.name].max():.3f}. Readers per group: {', '.join(f'{k} {int(v)}' for k, v in hb.groupby('history').n.first().reindex(pv.index).items())}.", "4. Errors")

# %%
Rc = Rel.tocoo(); ru, ri = Rc.row, Rc.col
def item_hit(n, k=10): return (ex[n]["top"][ru, :k] == ri[:, None]).any(1)
dec = pd.qcut(pop_pct[ri], 10, labels=False)
fig, ax = plt.subplots(figsize=(8, 3.8)); 
for n in (pg.name, knn.name, con.name, hy.name):
    h_ = item_hit(n); rc_ = pd.Series(h_).groupby(dec).mean() * 100; ax.plot(rc_.index + 1, rc_.values, "o-", label=n)
ax.set_xlabel("Goodreads popularity decile of the liked book (10 = most popular)"); ax.set_ylabel("% of held-out likes found in the top 10"); ax.legend(fontsize=7); ax.set_title("Which kinds of liked books are found?")
hh = pd.Series(item_hit(hy.name)).groupby(dec).mean() * 100; kk = pd.Series(item_hit(knn.name)).groupby(dec).mean() * 100
rep.fig(fig, "recall_by_item_popularity", f"The hybrid finds {hh.iloc[-1]:.1f}% of held-out likes that are among the most popular tenth of books and {hh.iloc[0]:.1f}% of those in the least popular tenth; item-item cosine finds {kk.iloc[-1]:.1f}% and {kk.iloc[0]:.1f}%. {'Rarely rated books are harder for every model' if hh.iloc[0] < hh.iloc[-1] else 'Popular books are not easier to find'}.", "4. Errors")
rep.result("hybrid recall of likes, most popular decile %", float(hh.iloc[-1])); rep.result("hybrid recall of likes, least popular decile %", float(hh.iloc[0]))

# %%
Lh = (H >= D.LIKE).astype(np.float32).tocsr(); P = (Lh @ ctx.A).tocsr()
known = np.asarray(P[ru, ctx.author_id[ri]]).ravel() > 0
rows = [(n, "author already liked in history", item_hit(n)[known].mean() * 100) for n in (pg.name, knn.name, con.name, hy.name)] + [(n, "author new to the reader", item_hit(n)[~known].mean() * 100) for n in (pg.name, knn.name, con.name, hy.name)]
ak = pd.DataFrame(rows, columns=["model", "case", "pct"]).pivot(index="case", columns="model", values="pct")
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ak.plot(kind="bar", ax=ax, rot=0); ax.set_xlabel(""); ax.set_ylabel("% of held-out likes found in the top 10"); ax.legend(fontsize=7); ax.set_title("Is the hit an author the reader already liked?")
hits_h = item_hit(hy.name); sh_auth = 100 * (hits_h & known).sum() / max(hits_h.sum(), 1)
rep.fig(fig, "hit_by_author_known", f"{100*known.mean():.0f}% of held-out likes are by an author whose book the reader already liked; the hybrid finds {ak.loc['author already liked in history', hy.name]:.1f}% of those and {ak.loc['author new to the reader', hy.name]:.1f}% of likes by new authors, and {sh_auth:.0f}% of all its hits are by an author already liked.", "4. Errors")
rep.result("share of held-out likes by a known author %", float(100 * known.mean())); rep.result("hybrid recall of likes by a new author %", float(ak.loc["author new to the reader", hy.name])); rep.result("popular list recall of likes by a new author %", float(ak.loc["author new to the reader", pg.name])); rep.result("hybrid recall of likes by a known author %", float(ak.loc["author already liked in history", hy.name])); rep.result("share of hybrid hits by a known author %", float(sh_auth))

# %%
gen = {}
for nm, pat in [("fantasy", "fantasy"), ("romance", "romance"), ("mystery", "mystery"), ("sci-fi", "science-fiction"), ("horror", "horror"), ("non-fiction", "non-fiction"), ("young adult", "young-adult"), ("classics", "classics")]:
    if pat in vocab: gen[nm] = np.asarray(T[:, vocab.index(pat)].todense()).ravel()
gm = pd.DataFrame(gen); glab = gm.idxmax(1).where(gm.max(1) > .15, "other").values
gg = pd.DataFrame({"genre": glab[ri], "hy": item_hit(hy.name), "pop": item_hit(pg.name), "knn": item_hit(knn.name)})
gt = gg.groupby("genre").agg(n=("hy", "size"), hybrid=("hy", "mean"), popular=("pop", "mean"), item_item=("knn", "mean")).query("n >= 50").sort_values("hybrid"); gt[["hybrid", "popular", "item_item"]] *= 100
fig, ax = plt.subplots(figsize=(8, 4)); gt[["hybrid", "item_item", "popular"]].plot(kind="barh", ax=ax); ax.set_xlabel("% of held-out likes in the top 10"); ax.set_ylabel("book's strongest genre tag"); ax.set_title("Found likes by genre"); ax.legend(fontsize=7)
rep.fig(fig, "recall_by_genre", f"By genre the hybrid finds between {gt.hybrid.min():.1f}% ({gt.index[0]}) and {gt.hybrid.max():.1f}% ({gt.index[-1]}) of held-out likes; the popularity list stays under {gt.popular.max():.1f}% everywhere. Groups with fewer than 50 likes are left out ({int((gg.groupby('genre').size()<50).sum())} groups).", "4. Errors")

# %%
nrel = ex[hy.name]["nrel"]; hit = ex[hy.name]["hit10"] > 0
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, v, lab in [(ax[0], nh, "history length"), (ax[1], nrel, "held-out likes"), (ax[2], np.asarray(Lh.sum(1)).ravel(), "liked books in history")]:
    cut = np.unique(np.quantile(v, [0, .2, .4, .6, .8, 1])); g_ = pd.cut(v, cut, include_lowest=True)
    t_ = pd.Series(hit).groupby(g_).mean() * 100; a.bar(range(len(t_)), t_.values, color="#4c78a8"); a.set_xticks(range(len(t_))); a.set_xticklabels([f"{int(i.left)}-{int(i.right)}" for i in t_.index], fontsize=7, rotation=20); a.set_xlabel(lab + " (quintiles)"); a.set_ylabel("% readers with a hit")
rep.fig(fig, "hit_by_reader_traits", f"Readers with more held-out likes are easier to hit (the top fifth by held-out likes has hit rate {100*hit[nrel >= np.quantile(nrel, .8)].mean():.0f}%, the bottom fifth {100*hit[nrel <= np.quantile(nrel, .2)].mean():.0f}%), and readers with more liked books in their history are easier to serve; these are partly a counting effect, as more targets give more chances.", "4. Errors")

# %% [markdown]
# ## 5. Cold start on the exam

# %%
Hk_users = users[:3000]; Hk = H[:3000]; Rk = Rel[:3000]; IDXk = E.boot_idx(3000, BOOT, 3) if len(users) >= 3000 else IDX
KN = [0, 1, 2, 3, 5, 10, 1000]; rows = []
for k_ in KN:
    Hh = E.reveal(Hk, k_, seed=5)
    for m in (pg, knn, con, hy): o = E.run(m, Hh, Rk); rows.append((m.name, k_, *E.boot(o["hit10"], idx=IDXk)))
cs = pd.DataFrame(rows, columns=["model", "k", "hit", "lo", "hi"])
fig, ax = plt.subplots(figsize=(8, 3.9)); xs = [min(k, 30) for k in KN]
for m in (pg, knn, con, hy): d = cs[cs.model == m.name]; ax.plot(xs, d.hit, "o-", label=m.name); ax.fill_between(xs, d.lo, d.hi, alpha=.12)
ax.set_xticks(xs); ax.set_xticklabels(["0", "1", "2", "3", "5", "10", "all"]); ax.set_xlabel("ratings of the reader that the model may see"); ax.set_ylabel("hit@10"); ax.legend(fontsize=8); ax.set_title("Exam cold-start curve")
c_ = cs[cs.model == hy.name].set_index("k").hit
vr = rep.res["cold reader hit@10 with 1 rating (hybrid)"] / rep.res["reader hit@10 with full history (hybrid)"]; er = c_[1] / c_[1000]
rep.fig(fig, "cold_user_exam", f"With no ratings the hybrid scores {c_[0]:.3f}, with one {c_[1]:.3f}, with three {c_[3]:.3f} and with the full history {c_[1000]:.3f} (3,000 exam readers). One rating gives {100*er:.0f}% of the full-history hit rate here against {100*vr:.0f}% on validation in part 2.", "5. Cold start")
rep.result("exam cold reader hit@10 0 ratings", float(c_[0])); rep.result("exam cold reader hit@10 1 rating", float(c_[1])); rep.result("exam cold reader hit@10 3 ratings", float(c_[3]))

# %%
cu = np.sort(r[(r.part == "cold_exam") & (r.rating >= 4)].u.unique()); cu = cu[np.isin(cu, np.unique(train.u))]
if len(cu) > 4000: cu = np.sort(np.random.default_rng(4).choice(cu, 4000, replace=False))
Hc = E.hist_matrix(r, ["train", "val", "light"], cu, N); Rc_ = E.rel_matrix(r, "cold_exam", cu, N); IDXc = E.boot_idx(len(cu), BOOT, 4)
cm = [rnd, pg, au, knn, svd, con, hy]
rc = {m.name: E.run(m, Hc, Rc_, cold_mask) for m in cm}; sc = {m.name: E.boot(rc[m.name]["hit10"], idx=IDXc) for m in cm}
fig, ax = plt.subplots(figsize=(8.5, 3.7)); bars(ax, [m.name for m in cm], [sc[m.name] for m in cm]); ax.set_ylabel("hit@10 among the 500 cold books"); ax.tick_params(axis="x", rotation=22); ax.set_title("Exam: books nobody has rated")
cb = max(cm, key=lambda m: sc[m.name][0]); gcold = E.paired(rc[cb.name]["hit10"], rc[rnd.name]["hit10"], IDXc)
rep.fig(fig, "cold_item_exam", f"For {len(cu):,} readers ranking only the 500 cold books, random picks hit {sc[rnd.name][0]:.3f}, item-item cosine {sc[knn.name][0]:.3f}, tags {sc[con.name][0]:.3f}, the same-author rule {sc[au.name][0]:.3f} and the hybrid {sc[hy.name][0]:.3f}. Best: '{cb.name}', {gcold[0]:+.3f} over random (range {gcold[1]:+.3f} to {gcold[2]:+.3f}).", "5. Cold start")
rep.result("exam cold books hit@10 random", float(sc[rnd.name][0])); rep.result("exam cold books hit@10 tags", float(sc[con.name][0])); rep.result("exam cold books hit@10 same author", float(sc[au.name][0])); rep.result("exam cold books hit@10 hybrid", float(sc[hy.name][0])); rep.result("exam cold books hit@10 item-item", float(sc[knn.name][0]))

# %% [markdown]
# ## 6. Predicting stars: errors and calibration

# %%
ep = r[r.part == "exam"]
if len(ep) > 60000: ep = ep.sample(60000, random_state=0)
bias = R.BiasModel().fit(ctx); im = R.ItemMean().fit(ctx); kr = R.KnnRating(bias, knn.S).fit(ctx)
class Const:
    name = "Overall mean"
    def predict(self, u, i): return np.full(len(u), ctx.mu)
rm, pr = [], {}
for m in (Const(), im, bias, kr):
    met, p = E.rating_metrics(m, ep); rm.append((m.name, met["rmse"], met["mae"])); pr[m.name] = p
rm = pd.DataFrame(rm, columns=["model", "rmse", "mae"]); display(rm.round(4))
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.barh(rm.model[::-1], rm.rmse[::-1], color="#4c78a8"); ax.set_xlim(rm.rmse.min() - .1, rm.rmse.max() + .03); ax.set_xlabel("exam RMSE (stars, lower is better)"); ax.set_title("Exam: predicting star ratings")
rep.fig(fig, "exam_rmse", f"On {len(ep):,} exam ratings the overall mean gives RMSE {rm.rmse[0]:.3f}, book and reader offsets {rm.rmse[2]:.3f} and the neighbour residuals {rm.rmse[3]:.3f}, an improvement of {100*(rm.rmse[0]-rm.rmse[3])/rm.rmse[0]:.1f}% over the mean.", "6. Ratings")
rep.result("exam RMSE overall mean", float(rm.rmse[0])); rep.result("exam RMSE offsets", float(rm.rmse[2])); rep.result("exam RMSE neighbours residual", float(rm.rmse[3]))

# %%
p = pr[kr.name]; q = pd.qcut(p, 10, duplicates="drop"); cal = pd.DataFrame({"pred": p, "act": ep.rating.values}).groupby(q).mean()
p2 = pr[bias.name]; cal2 = pd.DataFrame({"pred": p2, "act": ep.rating.values}).groupby(pd.qcut(p2, 10, duplicates="drop")).mean()
fig, ax = plt.subplots(figsize=(5.5, 4.4)); ax.plot([1, 5], [1, 5], "k:", lw=1); ax.plot(cal.pred, cal.act, "o-", label=kr.name); ax.plot(cal2.pred, cal2.act, "s-", label=bias.name); ax.set_xlabel("average predicted stars in the decile"); ax.set_ylabel("average actual stars"); ax.legend(fontsize=7); ax.set_title("Calibration of rating predictions")
gap = (cal.pred - cal.act).abs().mean()
rep.fig(fig, "rating_calibration", f"Across ten prediction deciles the neighbour model is off by {gap:.3f} stars on average (low decile: predicted {cal.pred.iloc[0]:.2f}, actual {cal.act.iloc[0]:.2f}; high decile: predicted {cal.pred.iloc[-1]:.2f}, actual {cal.act.iloc[-1]:.2f}). {'Predictions are too extreme at the ends' if (cal.act.iloc[-1] < cal.pred.iloc[-1] - .05 or cal.act.iloc[0] > cal.pred.iloc[0] + .05) else 'The curve follows the diagonal closely'}.", "6. Ratings")
rep.result("rating calibration mean abs gap stars", float(gap))

# %%
cnt = np.asarray(ctx.B.sum(1)).ravel()[ep.u.values]; gb = pd.cut(cnt, [0, 4, 9, 29, 1000], labels=["<5", "5-9", "10-29", "30+"])
rb = pd.DataFrame({"g": gb, "e": (pr[kr.name] - ep.rating.values) ** 2, "e0": (pr[bias.name] - ep.rating.values) ** 2}).groupby("g").agg(rmse=("e", lambda x: np.sqrt(x.mean())), rmse0=("e0", lambda x: np.sqrt(x.mean())), n=("e", "size"))
fig, ax = plt.subplots(figsize=(6.5, 3.5)); x = np.arange(len(rb)); ax.bar(x - .2, rb.rmse0, .4, label=bias.name); ax.bar(x + .2, rb.rmse, .4, label=kr.name); ax.set_xticks(x); ax.set_xticklabels(rb.index); ax.set_xlabel("ratings the reader has in training"); ax.set_ylabel("exam RMSE"); ax.legend(fontsize=7); ax.set_title("Rating error by reader history")
rep.fig(fig, "rmse_by_history", f"RMSE is {rb.rmse.iloc[0]:.3f} for readers with {rb.index[0]} training ratings and {rb.rmse.iloc[-1]:.3f} for readers with {rb.index[-1]}; readers per group: {', '.join(f'{k} {v:,}' for k, v in rb.n.items())}.", "6. Ratings")

# %% [markdown]
# ## 7. Why was this book recommended? Two methods
# **Method 1: tamper with the history.** (a) Give every reader somebody else's history (shuffle). (b) Hide a growing share of the reader's own history. If the model really uses a reader's own taste, both should hurt, and the shuffle should drop the hybrid towards the popularity level.
# **Method 2: switch parts of the hybrid off.** Set one weight to zero, rescore, and see how much hit@10 falls.

# %%
rng = np.random.default_rng(0); perm = rng.permutation(H.shape[0])
sm = [R.Lazy(hy, H[perm]), ]
o_shuf = E.run(sm[0], H, Rel)
fracs = [0, .25, .5, .75, .9]; drop = {}
for f in fracs:
    Hd = H.tocoo(); keep = rng.random(Hd.nnz) >= f; Hd = sp.csr_matrix((Hd.data[keep], (Hd.row[keep], Hd.col[keep])), shape=H.shape)
    drop[f] = E.run(R.Lazy(hy, Hd), H, Rel)["hit10"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
ax[0].bar(["own\nhistory", "someone else's\nhistory", "Goodreads\npopular list"], [ex[hy.name]["hit10"].mean(), o_shuf["hit10"].mean(), ex[pg.name]["hit10"].mean()], color=["#54a24b", "#e45756", "#bab0ac"]); ax[0].set_ylabel("hit@10"); ax[0].set_title("Method 1a: shuffle histories"); ax[0].tick_params(axis="x", labelsize=8)
ax[1].plot([100 * f for f in fracs], [drop[f].mean() for f in fracs], "o-"); ax[1].set_xlabel("% of the reader's own history hidden"); ax[1].set_ylabel("hit@10"); ax[1].set_title("Method 1b: thin out the history")
rep.fig(fig, "tamper_history", f"With somebody else's history the hybrid falls from {ex[hy.name]['hit10'].mean():.3f} to {o_shuf['hit10'].mean():.3f} (popularity list {ex[pg.name]['hit10'].mean():.3f}); hiding half of the reader's own ratings costs {ex[hy.name]['hit10'].mean()-drop[.5].mean():.3f} and hiding 90% costs {ex[hy.name]['hit10'].mean()-drop[.9].mean():.3f}.", "7. Interpretation")
rep.result("hybrid hit@10 with shuffled histories", float(o_shuf["hit10"].mean())); rep.result("hybrid hit@10 with 50% history hidden", float(drop[.5].mean()))

# %%
S2 = 2000 if len(users) >= 2000 else len(users); Hq, Rq = H[:S2], Rel[:S2]; IDXq = E.boot_idx(S2, BOOT, 6)
parts = [("neighbours", knn), ("SVD", svd), ("tags", con), ("author", au), ("Goodreads popularity", pg)]
Z = {k_: R.zrow(np.asarray(m.score(Hq), dtype=np.float32)) for k_, m in parts}
wv = [HW[k_] for k_, _ in parts]
def with_w(w): return E.run(R.Fixed(sum(wi * Z[k_] for wi, (k_, _) in zip(w, parts) if wi)), Hq, Rq)["hit10"]
full = with_w(wv); rows = [("all parts", *E.boot(full, idx=IDXq))]
for j, (k_, _) in enumerate(parts):
    if wv[j]: w2 = list(wv); w2[j] = 0; h2 = with_w(w2); gd = E.paired(full, h2, IDXq); rows.append((f"without {k_}", *E.boot(h2, idx=IDXq), *gd))
for j, (k_, _) in enumerate(parts):
    if wv[j]: w2 = [0] * len(wv); w2[j] = wv[j]; h2 = with_w(w2); rows.append((f"only {k_}", *E.boot(h2, idx=IDXq)))
ab = pd.DataFrame([(a_[0], a_[1], a_[2], a_[3]) for a_ in rows], columns=["variant", "hit", "lo", "hi"])
loss = pd.DataFrame([(a[0], a[4], a[5], a[6]) for a in rows if len(a) == 7], columns=["variant", "loss", "lo", "hi"])
display(ab.round(4))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); bars(ax[0], ab.variant, list(zip(ab.hit, ab.lo, ab.hi))); ax[0].tick_params(axis="x", rotation=40, labelsize=7); ax[0].set_ylabel("hit@10 on 2,000 exam readers"); ax[0].set_title("Hybrid with parts switched off or alone")
ax[1].barh(loss.variant[::-1], loss.loss[::-1], xerr=[loss.loss[::-1] - loss.lo[::-1], loss.hi[::-1] - loss.loss[::-1]], color="#e45756", capsize=3); ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlabel("loss in hit@10 when the part is removed (95% range)"); ax[1].set_title("Method 2: ablation")
big = loss.loc[loss.loss.idxmax()]
others = ", ".join("%s %.3f" % (v.replace("without ", ""), l) for v, l in zip(loss.variant, loss.loss) if v != big.variant)
verdict_ = f"Removing the other parts costs at most {loss.loss[loss.variant != big.variant].max():.3f}, so '{big.variant.replace('without ', '')}' carries most of the result" if big.loss > 3 * max(loss.loss[loss.variant != big.variant].max(), 1e-9) else "No single part dominates"
rep.fig(fig, "component_ablation", f"Removing '{big.variant.replace('without ', '')}' costs the most ({big.loss:.3f}, range {big.lo:.3f} to {big.hi:.3f}); the other losses are {others}. {verdict_}.", "7. Interpretation")
rep.result("ablation biggest loss part", big.variant); rep.result("ablation biggest loss", float(big.loss)); del Z

# %%
Vf = svd.V; k_show = 8
sv_ = np.linalg.norm(Vf, axis=0); order = np.argsort(-sv_)[:k_show]
gnames = list(gm.columns); ind = np.stack([(glab == g_).astype(float) for g_ in gnames], 1)
cor = np.array([[np.corrcoef(Vf[:, f], ind[:, g_])[0, 1] if ind[:, g_].std() > 0 else 0 for g_ in range(len(gnames))] for f in order])
fig, ax = plt.subplots(figsize=(7.5, 3.8)); im_ = ax.imshow(cor, cmap="RdBu_r", vmin=-.5, vmax=.5, aspect="auto"); ax.set_xticks(range(len(gnames))); ax.set_xticklabels(gnames, rotation=40, ha="right"); ax.set_yticks(range(k_show)); ax.set_yticklabels([f"factor {i+1}" for i in range(k_show)]); ax.grid(False); plt.colorbar(im_)
ax.set_title("What the first SVD factors respond to (correlation with genre label)")
mx = np.unravel_index(np.abs(cor).argmax(), cor.shape)
rep.fig(fig, "svd_factor_genres", f"The strongest link between a factor and a genre is factor {mx[0]+1} with {gnames[mx[1]]} (correlation {cor[mx]:+.2f}); the first {k_show} factors correlate with the {len(gnames)} genre labels by at most {np.abs(cor).max():.2f}, so they are partly genre directions and partly something the tags do not name.", "7. Interpretation")

# %%
# real examples: for a few readers, the recommended books and the history books that pushed them (item-item evidence)
ex_rows = []; ids = np.flatnonzero((np.asarray(Lh.sum(1)).ravel() >= 6) & (ex[hy.name]["hit10"] > 0))[:5]
titles = books.set_index("item").title
Sk = knn.S.tocsr()
for u_ in ids:
    hist = np.flatnonzero(np.asarray(Lh[u_].todense()).ravel()); rl = Rel[u_].indices
    for j in ex[hy.name]["top"][u_, :3]:
        col = np.asarray(Sk[hist][:, j].todense()).ravel(); b_ = hist[np.argsort(-col)[:2]] if col.max() > 0 else []
        ex_rows.append({"reader row": int(u_), "recommended": titles[j], "because the reader liked": " | ".join(titles[x] for x in b_) or "(tags or author, no neighbour evidence)", "was it a held-out like": bool(j in rl)})
exdf = pd.DataFrame(ex_rows); display(exdf)
rep.result("example explanations", exdf.to_dict("records"))
share_ev = 100 * (exdf["because the reader liked"] != "(tags or author, no neighbour evidence)").mean()
rep.result("share of example picks with neighbour evidence %", float(share_ev))

# %% [markdown]
# ## 8. Summary of the exam

# %%
hl = pd.DataFrame({"hit@10": [st[n][0] for n in show], "low": [st[n][1] for n in show], "high": [st[n][2] for n in show]}, index=show).round(4); display(hl)
fig, ax = plt.subplots(figsize=(8, 3.6)); y = np.arange(len(show))[::-1]; ax.errorbar(hl["hit@10"], y, xerr=[hl["hit@10"] - hl.low, hl.high - hl["hit@10"]], fmt="o", capsize=3); ax.set_yticks(y); ax.set_yticklabels(show, fontsize=8); ax.set_xlabel("exam hit@10 with 95% bootstrap range"); ax.set_title("Final exam summary")
rep.fig(fig, "exam_summary", f"Final exam: hybrid {st[hy.name][0]:.3f}, item-item {st[knn.name][0]:.3f}, tags {st[con.name][0]:.3f}, same author {st[au.name][0]:.3f}, SVD {st[svd.name][0]:.3f}, Goodreads popular {st[pg.name][0]:.3f}, random {st[rnd.name][0]:.3f}. The exam ratings were read once, after all settings were frozen.", "8. Summary")
