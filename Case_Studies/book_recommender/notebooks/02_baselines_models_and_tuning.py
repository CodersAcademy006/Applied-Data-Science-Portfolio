# %% [markdown]
# # Book recommender, part 2: the split, simple rules, models, tuning and cold start
#
# **The question.** Does a list made for one reader beat "show everybody the most popular books"? And what happens for readers or books the model barely knows?
#
# **The split is the heart of it.** The file has no timestamps, so I cannot test on the future. Instead every reader gives away part of their own ratings:
# * **Exam (sealed)**: a random 20% of each reader's ratings (at least one). This notebook never opens it; it asserts that.
# * **Validation**: a random 20% of what is left. I compare models and tune settings here.
# * **Train**: the rest. The models learn only from this.
# * **Light readers**: readers with fewer than 5 usable ratings stay in training and are never tested.
# * **Cold books**: 500 books chosen at random have all their ratings hidden from training. They test what happens with a book nobody has rated yet.
#
# **The task.** For a reader, rank all books they have not rated and show 10. A **hit** means at least one of the 10 is a book they later rated 4 or 5 stars (a "like") in the held-out part.
#
# **Words I use**
# * **Hit rate at k (hit@k)**: share of readers with at least one held-out like in the top k.
# * **Recall at k**: share of a reader's held-out likes that appear in the top k.
# * **NDCG at k**: a score that gives more credit when the liked book is near the top of the list (1 is perfect).
# * **Coverage**: share of the 10,000 books that appear in anybody's top 10. Low coverage means the model keeps showing the same few books.
# * **Popularity bias**: how popular the recommended books are. I report the average popularity percentile of the top 10 (1.0 = the most popular book on Goodreads).
# * **Gini of exposure**: how unequally the books share the top-10 slots (0 = every book shown equally often, 1 = one book gets all of them).
# * **Bootstrap range**: redraw the readers with replacement many times and recompute the number; the 2.5th to 97.5th percentile is the 95% range.
# * **Cold start**: a reader with little history, or a book with no ratings.

# %%
import sys, pathlib, warnings, time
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
N = 10000; BOOT = D.BOOT
FIT = {}
def fit(m, ctx):
    t = time.time(); m.fit(ctx); FIT[m.name] = FIT.get(m.name, 0) + time.time() - t; return m
with stage("load and split", 300):
    r, books, info = D.load_clean(); r, cold = D.split(r)
    nu = int(r.u.max()) + 1; T, vocab = D.tag_matrix(books)
books["gr_pct"] = books.ratings_count.rank(pct=True); pop_pct = books.gr_pct.values
share = (books.ratings_count / books.ratings_count.sum()).values
cold_mask = np.zeros(N, bool); cold_mask[cold] = True
train = r[r.part.isin(["train", "light"])]
assert not (r[r.part.isin(["exam", "cold_exam"])].index.isin(train.index)).any()
ctx = R.Ctx(D.csr(train, nu, N, "rating"), books, T, cold)
users_val = D.pick_eval_users(r, "val")
H_val = E.hist_matrix(r, ["train", "light"], users_val, N); Rel_val = E.rel_matrix(r, "val", users_val, N)
assert (H_val.multiply(Rel_val)).nnz == 0, "a validation like is also in the history"
IDX = E.boot_idx(len(users_val), BOOT)
print(f"train {len(train):,} ratings | validation readers asked: {len(users_val):,} | sealed exam ratings: {int((r.part=='exam').sum()):,} (not read here)")

# %% [markdown]
# ## 1. The split, drawn
# **Why:** a picture of the cut shows exactly what a model may and may not see.

# %%
pc = r.part.value_counts().reindex(["train", "light", "val", "exam", "cold_val", "cold_exam"])
fig, ax = plt.subplots(figsize=(7.5, 3.4)); cols = ["#4c78a8", "#9ecae9", "#f58518", "#e45756", "#bab0ac", "#8c8c8c"]
ax.bar(pc.index, pc.values, color=cols); ax.set_ylabel("ratings"); ax.set_title("Ratings by part of the split")
for k, v in enumerate(pc.values): ax.text(k, v, f"{100*v/len(r):.0f}%", ha="center", va="bottom")
ax.set_ylim(0, pc.max() * 1.12)
rep.fig(fig, "split_parts", f"Train holds {pc['train']:,} ratings ({100*pc['train']/len(r):.0f}%), validation {pc['val']:,} and the sealed exam {pc['exam']:,}; light readers add {pc['light']:,} training ratings, and the {len(cold)} cold books hold {pc['cold_val']+pc['cold_exam']:,} ratings that no model trains on.", "1. The split")
rep.result("train ratings", int(pc["train"] + pc["light"])); rep.result("val ratings", int(pc["val"])); rep.result("exam ratings", int(pc["exam"]))

# %%
nh = r[r.part.isin(["train", "val", "exam"])].groupby("u").part.value_counts().unstack(fill_value=0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist(nh.train.clip(upper=60), bins=60, color="#4c78a8"); ax[0].set_xlabel("train ratings per tested reader (capped at 60)"); ax[0].set_ylabel("readers"); ax[0].set_title("History a model sees")
ax[1].hist(nh.exam.clip(upper=20), bins=20, color="#e45756"); ax[1].set_xlabel("exam ratings per tested reader (capped at 20)"); ax[1].set_ylabel("readers"); ax[1].set_title("What is held back")
rep.fig(fig, "holdout_sizes", f"The {len(nh):,} tested readers have a median of {int(nh.train.median())} training ratings and hold back a median of {int(nh.exam.median())} for the exam; {100*(nh.train<=3).mean():.0f}% have only 3 or fewer ratings to learn from.", "1. The split")
rep.result("tested readers", int(len(nh)))

# %% [markdown]
# ## 2. Simple rules first
# **Why:** a model only means something against simple rules. If "show the most popular" is hard to beat, I should know.
# Four rules: random books, the most-rated books in this file, the most popular books on Goodreads (from `books.csv`, which uses all ratings ever and is therefore information the file itself does not hold), and the best-averaged books (average shrunk towards the overall mean). A fifth rule uses the reader's own history: books by authors whose books the reader liked.

# %%
def ev(m, H=H_val, Rel=Rel_val, allowed=None):
    return E.run(m, H, Rel, allowed)
def bb(o, key="hit10", idx=IDX): return E.boot(o[key], idx=idx)
def bars(ax, names, stats, colors=None, horizontal=False):
    m = np.array([s[0] for s in stats]); lo = np.array([s[1] for s in stats]); hi = np.array([s[2] for s in stats]); err = np.vstack([m - lo, hi - m])
    if horizontal: ax.barh(names, m, xerr=err, color=colors or "#4c78a8", capsize=3)
    else: ax.bar(names, m, yerr=err, color=colors or "#4c78a8", capsize=3)
base = [R.Random(), R.PopFile(), R.PopGR(), R.TopRated(), R.SameAuthor()]
res = {}
for m in base: res[m.name] = ev(fit(m, ctx))
st = [bb(res[m.name]) for m in base]
display(pd.DataFrame({"hit@10": [s[0] for s in st], "low": [s[1] for s in st], "high": [s[2] for s in st]}, index=[m.name for m in base]).round(4))
fig, ax = plt.subplots(figsize=(8.5, 3.6)); bars(ax, [m.name for m in base], st); ax.set_ylabel("hit@10 on validation readers"); ax.tick_params(axis="x", rotation=18); ax.set_title("Simple rules with 95% bootstrap ranges")
h = {m.name: s[0] for m, s in zip(base, st)}; pop_best = max(h["Most rated in this file"], h["Most popular on Goodreads"]); rnd = h["Random"]
rep.fig(fig, "baselines_hit", f"On {len(users_val):,} validation readers, random books score hit@10 {rnd:.3f}, the best popularity list {pop_best:.3f} ({pop_best/max(rnd,1e-9):.1f} times random), the best-averaged books {h['Highest average rating']:.3f}, and the same-author rule {h['Same author as liked books']:.3f} ({h['Same author as liked books']/max(pop_best,1e-9):.0f} times the best popularity list).", "2. Simple rules")
rep.result("val hit@10 random", rnd); rep.result("val hit@10 best popularity list", float(pop_best)); rep.result("val hit@10 same author", float(h["Same author as liked books"]))

# %% [markdown]
# ### Why is "most popular" so weak here?
# I suspected the flat-count sampling from part 1. A direct check: if popularity helped, held-out likes would pile up on popular books. I count how the held-out likes spread over Goodreads popularity deciles.

# %%
vl = r[(r.part == "val") & (r.rating >= 4)]
dec = pd.qcut(pop_pct[vl.i.values], 10, labels=False)
share_dec = np.bincount(dec, minlength=10) / len(vl) * 100
top10 = res["Most popular on Goodreads"]["top"][:, :10]; shown = np.bincount(pd.qcut(pop_pct[top10.ravel()], 10, labels=False, duplicates="drop"), minlength=10)
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar(np.arange(1, 11), share_dec, color="#4c78a8"); ax.axhline(10, color="k", ls=":"); ax.set_xlabel("Goodreads popularity decile of the book (10 = most popular)"); ax.set_ylabel("% of held-out likes"); ax.set_title("Where held-out likes fall")
rep.fig(fig, "likes_by_popularity_decile", f"The most popular decile holds {share_dec[-1]:.1f}% of the held-out likes and the least popular decile {share_dec[0]:.1f}% (an even spread would be 10%). {'Because likes are spread almost evenly, a list of popular books has little reason to hit.' if share_dec.max() - share_dec.min() < 4 else 'Likes lean towards some deciles, so popularity carries some signal.'}", "2. Simple rules")
rep.result("share of val likes in top popularity decile %", float(share_dec[-1]))

# %%
ks = [5, 10, 20]
fig, ax = plt.subplots(figsize=(7, 3.5))
for m in base: ax.plot(ks, [res[m.name][f"hit{k}"].mean() for k in ks], "o-", label=m.name)
ax.set_xticks(ks); ax.set_xlabel("list length k"); ax.set_ylabel("hit rate"); ax.legend(fontsize=8); ax.set_title("Simple rules by list length")
rep.fig(fig, "baselines_by_k", f"Going from 5 to 20 books lifts the same-author rule from {res['Same author as liked books']['hit5'].mean():.3f} to {res['Same author as liked books']['hit20'].mean():.3f} and the best popularity list from {res[max(['Most rated in this file','Most popular on Goodreads'], key=lambda n: res[n]['hit10'].mean())]['hit5'].mean():.3f} to {res[max(['Most rated in this file','Most popular on Goodreads'], key=lambda n: res[n]['hit10'].mean())]['hit20'].mean():.3f}; {'the order of the rules is the same at k = 5, 10 and 20' if len({tuple(sorted(base, key=lambda m: -res[m.name][f'hit{k}'].mean())[i].name for i in range(len(base))) for k in ks}) == 1 else 'the order of the rules changes with k'}.", "2. Simple rules")

# %% [markdown]
# ## 3. The models
# All written by hand on sparse tables, no recommender library.
# 1. **Item-item cosine**: two books are similar when the same readers rated them (cosine of the two columns, damped when few readers rated both). A reader's score for a book adds up its similarity to the books in their history. Two versions: plain "did they rate it" (binary) and ratings centred on each reader's own average.
# 2. **SVD**: squeeze the reader-by-book table into a few hidden taste directions with a truncated singular value decomposition (SVD, a way to find the strongest patterns in a table), and score by projecting the reader's history onto them.
# 3. **Content (tags)**: describe each book by its cleaned tags (part 1), build a reader's profile from the tags of liked books, and rank books by cosine to the profile. It works for books nobody rated.
# 4. **Hybrid**: a weighted sum of the above plus the same-author rule (weights tuned below).

# %%
knn_b = fit(R.ItemKNN(50, 10, "binary"), ctx); knn_c = fit(R.ItemKNN(50, 10, "centered"), ctx)
svd = fit(R.SVD(32), ctx); con = fit(R.Content(), ctx)
models = [knn_b, knn_c, svd, con]
for m in models: res[m.name] = ev(m)
print({k: round(v, 1) for k, v in FIT.items()})
allm = base + models
tab = pd.DataFrame({m.name: {"hit@10": res[m.name]["hit10"].mean(), "recall@10": res[m.name]["recall10"].mean(), "ndcg@10": res[m.name]["ndcg10"].mean(),
                             **{k_: v for k_, v in E.beyond(res[m.name]["top"], 10, pop_pct, N, share).items()}} for m in allm}).T
display(tab.round(4))
fig, ax = plt.subplots(figsize=(9, 3.8)); bars(ax, [m.name for m in allm], [bb(res[m.name]) for m in allm]); ax.set_ylabel("hit@10 (validation)"); ax.tick_params(axis="x", rotation=28); ax.set_title("All models and rules, hit@10 with 95% ranges")
bestm = max(models, key=lambda m: res[m.name]["hit10"].mean()); bv = res[bestm.name]["hit10"].mean()
others = ", ".join("%s %.3f" % (m.name, res[m.name]["hit10"].mean()) for m in models if m is not bestm)
rep.fig(fig, "models_hit", f"The best single model on validation is '{bestm.name}' with hit@10 {bv:.3f} ({bv/max(pop_best,1e-9):.0f} times the best popularity list); the others are {others}.", "3. Models")
rep.result("val hit@10 best single model", float(bv)); rep.result("val best single model", bestm.name)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
bars(ax[0], [m.name for m in allm], [bb(res[m.name], "ndcg10") for m in allm]); ax[0].set_ylabel("NDCG@10"); ax[0].tick_params(axis="x", rotation=40); ax[0].set_title("NDCG@10")
bars(ax[1], [m.name for m in allm], [bb(res[m.name], "recall10") for m in allm], "#54a24b"); ax[1].set_ylabel("recall@10"); ax[1].tick_params(axis="x", rotation=40); ax[1].set_title("Recall@10")
rep.fig(fig, "models_ndcg_recall", f"By NDCG@10 the best model is '{max(allm, key=lambda m: res[m.name]['ndcg10'].mean()).name}' ({max(res[m.name]['ndcg10'].mean() for m in allm):.3f}); by recall@10 it is '{max(allm, key=lambda m: res[m.name]['recall10'].mean()).name}' ({max(res[m.name]['recall10'].mean() for m in allm):.3f}). {'The ranking of models is the same on hit rate, NDCG and recall' if [m.name for m in sorted(allm, key=lambda m: -res[m.name]['hit10'].mean())] == [m.name for m in sorted(allm, key=lambda m: -res[m.name]['ndcg10'].mean())] == [m.name for m in sorted(allm, key=lambda m: -res[m.name]['recall10'].mean())] else 'The ranking of models differs a little between hit rate, NDCG and recall'}.", "3. Models")

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for m in allm: ax.plot(ks, [res[m.name][f"hit{k}"].mean() for k in ks], "o-", label=m.name)
ax.set_xticks(ks); ax.set_xlabel("list length k"); ax.set_ylabel("hit rate"); ax.legend(fontsize=7, ncol=2); ax.set_title("Hit rate by list length")
rep.fig(fig, "models_by_k", f"At k = 20 the best model reaches {max(res[m.name]['hit20'].mean() for m in allm):.3f}, about {max(res[m.name]['hit20'].mean() for m in allm)/max(res[bestm.name]['hit5'].mean(),1e-9):.1f} times its own k = 5 score; {'the same model leads at k = 5 and k = 20' if max(allm, key=lambda m: res[m.name]['hit5'].mean()).name == max(allm, key=lambda m: res[m.name]['hit20'].mean()).name else 'the leader changes between k = 5 and k = 20'}.", "3. Models")

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.4))
for j_, m in enumerate(allm):
    b_ = E.beyond(res[m.name]["top"], 10, pop_pct, N, share); ax.scatter(b_["coverage"] * 100, res[m.name]["hit10"].mean(), s=70)
    ax.annotate(m.name, (b_["coverage"] * 100, res[m.name]["hit10"].mean()), fontsize=7, xytext=(4, 3 + 9 * (j_ % 3 if res[m.name]["hit10"].mean() < .02 else 0)), textcoords="offset points")
ax.set_xlabel("coverage: % of the 10,000 books that appear in someone's top 10"); ax.set_ylabel("hit@10"); ax.set_title("Accuracy against variety")
cov = {m.name: E.beyond(res[m.name]["top"], 10, pop_pct, N, share)["coverage"] for m in allm}
rep.fig(fig, "coverage_vs_hit", f"The most popular lists cover only {100*min(cov['Most rated in this file'], cov['Most popular on Goodreads']):.2f}% of the catalogue (the same 10 books for everybody) while '{bestm.name}' covers {100*cov[bestm.name]:.0f}%; random lists cover {100*cov['Random']:.0f}%.", "3. Models")
rep.result("val coverage best single model %", float(100 * cov[bestm.name]))

# %%
bp = {m.name: E.beyond(res[m.name]["top"], 10, pop_pct, N, share) for m in allm}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, key, lab in zip(ax, ["pop_pct", "gini", "novelty"], ["average popularity percentile of the top 10", "Gini of exposure (0 = even)", "novelty (higher = rarer books)"]):
    v = [bp[m.name][key] for m in allm]; a.barh([m.name for m in allm], v, color="#4c78a8"); a.set_xlabel(lab)
    if key != "pop_pct": a.set_yticklabels([])
rep.fig(fig, "popularity_bias_models", f"The Goodreads-popular list sits at percentile {bp['Most popular on Goodreads']['pop_pct']:.2f} by definition; '{bestm.name}' recommends books at percentile {bp[bestm.name]['pop_pct']:.2f} with a Gini of exposure {bp[bestm.name]['gini']:.2f}, against {bp['Random']['gini']:.2f} for random lists. {'The personalised model leans to popular books' if bp[bestm.name]['pop_pct'] > .6 else 'The personalised model does not lean heavily to popular books'}.", "3. Models")
rep.result("val pop percentile best single model", float(bp[bestm.name]["pop_pct"])); rep.result("val gini best single model", float(bp[bestm.name]["gini"]))

# %% [markdown]
# ## 4. Tuning on a sample of validation readers
# **Why a sample:** each setting needs a refit, so I try settings on 2,000 validation readers and report the final choice on all of them. The exam is not used.

# %%
SW = 2000 if not D.SMOKE else 400
sel = np.sort(np.random.default_rng(1).choice(len(users_val), min(SW, len(users_val)), replace=False))
Hs, Rs = H_val[sel], Rel_val[sel]; IDXs = E.boot_idx(len(sel), BOOT, 1)
def sw(model, **kw): return ev(model, Hs, Rs, **kw)
big = fit(R.ItemKNN(200, 10, "binary"), ctx)
rows = []
for k_ in (10, 25, 50, 100, 200):
    m = R.ItemKNN(k_, 10); m.S = R.trim(big.S, k_); m.name = f"knn k={k_}"
    o = sw(m); rows.append((k_, *E.boot(o["hit10"], idx=IDXs), E.beyond(o["top"], 10, pop_pct, N, share)["coverage"]))
kn = pd.DataFrame(rows, columns=["k", "m", "lo", "hi", "cov"]); display(kn.round(4))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.errorbar(kn.k, kn.m, yerr=[kn.m - kn.lo, kn.hi - kn.m], fmt="o-", capsize=3); ax.set_xscale("log"); ax.set_xticks(kn.k); ax.set_xticklabels(kn.k); ax.set_xlabel("neighbours kept per book"); ax.set_ylabel("hit@10"); ax.set_title("Item-item cosine: number of neighbours")
bi = int(kn.m.idxmax()); K_BEST = int(kn.k[bi]); span = kn.m.max() - kn.m.min(); half = ((kn.hi - kn.lo) / 2).mean()
rep.fig(fig, "knn_neighbours", f"Best is {K_BEST} neighbours (hit@10 {kn.m[bi]:.3f}); the whole range from {int(kn.k.iloc[0])} to {int(kn.k.iloc[-1])} neighbours spans {span:.3f}, which is {'larger' if span > half else 'smaller'} than a typical 95% half-width of {half:.3f}, so the choice {'matters' if span > half else 'may not matter'}.", "4. Tuning")
rep.result("chosen neighbours", K_BEST)

# %%
rows = []
for sh in (0, 5, 10, 25, 50):
    m = fit(R.ItemKNN(K_BEST, sh, "binary"), ctx); o = sw(m); rows.append((sh, *E.boot(o["hit10"], idx=IDXs)))
sh_ = pd.DataFrame(rows, columns=["shrink", "m", "lo", "hi"]); display(sh_.round(4))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.errorbar(sh_.shrink.astype(str), sh_.m, yerr=[sh_.m - sh_.lo, sh_.hi - sh_.m], fmt="o-", capsize=3); ax.set_xlabel("damping: pairs rated by few readers are shrunk by co/(co + damping)"); ax.set_ylabel("hit@10"); ax.set_title("Item-item cosine: damping")
bi = int(sh_.m.idxmax()); SHRINK = float(sh_.shrink[bi])
rep.fig(fig, "knn_shrink", f"Best damping is {SHRINK:g} (hit@10 {sh_.m[bi]:.3f}); {'no damping is the best setting' if bi == 0 else f'with no damping the score is {sh_.m[0]:.3f}, a difference of {sh_.m[bi]-sh_.m[0]:+.3f}'}; the largest damping tried scores {sh_.m.iloc[-1]:.3f}.", "4. Tuning")
rep.result("chosen damping", SHRINK)

# %%
rows = []
for kind in ("binary", "centered"):
    for hist in ("rated", "liked"):
        m = fit(R.ItemKNN(K_BEST, SHRINK, kind, hist), ctx); o = sw(m); rows.append((f"{kind} / history: {hist}", *E.boot(o["hit10"], idx=IDXs)))
kd = pd.DataFrame(rows, columns=["variant", "m", "lo", "hi"]); display(kd.round(4))
fig, ax = plt.subplots(figsize=(7.5, 3.4)); bars(ax, kd.variant, list(zip(kd.m, kd.lo, kd.hi))); ax.set_ylabel("hit@10"); ax.set_title("Item-item cosine: what goes into the similarity and the history")
bk_ = kd.loc[kd.m.idxmax()]
KIND = bk_.variant.split(" / ")[0]; HIST = bk_.variant.split("history: ")[1]
rep.fig(fig, "knn_variants", f"The best variant is '{bk_.variant}' at {bk_.m:.3f}; the worst is '{kd.loc[kd.m.idxmin(),'variant']}' at {kd.m.min():.3f}. Centring on each reader's own mean {'helps' if kd.m[kd.variant.str.startswith('centered')].max() > kd.m[kd.variant.str.startswith('binary')].max() else 'does not help'} here.", "4. Tuning")
rep.result("chosen kind", KIND); rep.result("chosen history", HIST)

# %%
rows = []
for k_ in (8, 16, 32, 64, 128):
    m = fit(R.SVD(k_), ctx); o = sw(m); rows.append((k_, *E.boot(o["hit10"], idx=IDXs), E.beyond(o["top"], 10, pop_pct, N, share)["coverage"]))
sv = pd.DataFrame(rows, columns=["k", "m", "lo", "hi", "cov"]); display(sv.round(4))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.errorbar(sv.k, sv.m, yerr=[sv.m - sv.lo, sv.hi - sv.m], fmt="o-", capsize=3, color="#e45756"); ax.set_xscale("log"); ax.set_xticks(sv.k); ax.set_xticklabels(sv.k); ax.set_xlabel("hidden taste directions kept"); ax.set_ylabel("hit@10"); ax.set_title("SVD: number of factors")
bi = int(sv.m.idxmax()); SVD_K = int(sv.k[bi])
rep.fig(fig, "svd_factors", f"SVD improves from {sv.m.iloc[0]:.3f} with {int(sv.k.iloc[0])} factors to {sv.m.max():.3f} with {SVD_K}; {'it still stays well below item-item cosine' if sv.m.max() < kn.m.max() * .8 else 'it gets close to item-item cosine'} ({kn.m.max():.3f}). Coverage of the top 10 runs from {100*sv['cov'].iloc[0]:.0f}% with {int(sv.k.iloc[0])} factors to {100*sv['cov'].iloc[-1]:.0f}% with {int(sv.k.iloc[-1])}.", "4. Tuning")
rep.result("chosen SVD factors", SVD_K)

# %% [markdown]
# ## 5. The hybrid: which weights?
# **Why:** the neighbours, the tags and the author rule see different things. I search a small grid of weights on the same 2,000 validation readers. Every component is first standardised per reader (mean 0, spread 1 across books) so that weights are comparable.

# %%
knn = fit(R.ItemKNN(K_BEST, SHRINK, KIND, HIST), ctx); svd = fit(R.SVD(SVD_K), ctx)
comp = {"neighbours": knn, "SVD": svd, "tags": con, "author": base[-1], "Goodreads popularity": base[2]}
Z = {k_: R.zrow(np.asarray(m.score(Hs).todense() if sp.issparse(m.score(Hs)) else m.score(Hs), dtype=np.float32)) for k_, m in comp.items()}
import itertools
grid = list(itertools.product([0, 1], [0, .5], [0, .5, 1], [0, .25, .5], [0, .1]))
out = []
for w in grid:
    if sum(w) == 0: continue
    S = sum(wi * Z[k_] for wi, k_ in zip(w, comp)); o = E.run(R.Fixed(S), Hs, Rs); out.append((*w, o["hit10"].mean()))
gd = pd.DataFrame(out, columns=list(comp) + ["hit10"]).sort_values("hit10", ascending=False).reset_index(drop=True)
display(gd.head(8).round(4))
top8 = gd.head(8)[::-1]
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh([", ".join(f"{k_[:5]} {v:g}" for k_, v in row.items() if v) for _, row in top8[list(comp)].iterrows()], top8.hit10, color="#4c78a8"); ax.set_xlabel("hit@10 on the 2,000 tuning readers"); ax.set_title("Best hybrid weights (components with weight 0 left out)")
W = gd.iloc[0][list(comp)].values.astype(float); single = {k_: E.run(R.Fixed(Z[k_]), Hs, Rs)["hit10"].mean() for k_ in ("neighbours", "tags", "author")}
rep.fig(fig, "hybrid_weights", f"Best grid combination: {', '.join(f'{k_} {w:g}' for k_, w in zip(comp, W) if w)} with hit@10 {gd.hit10[0]:.3f}, against {single['neighbours']:.3f} for neighbours alone and {single['tags']:.3f} for tags alone ({len(gd)} combinations tried, so the top of this table is a little optimistic).", "5. Hybrid")
HW = dict(zip(comp, map(float, W))); rep.result("chosen hybrid weights", HW)
del Z

# %%
hy = R.Hybrid([knn, svd, con, base[-1], base[2]], list(W), "Hybrid")
res["Hybrid"] = ev(hy); models = [knn, svd, con, hy]
for m in (knn, svd): res[m.name] = ev(m)
res_t = {m.name: res[m.name] for m in base + models}
names = [m.name for m in base + models]
fig, ax = plt.subplots(figsize=(9.5, 3.8)); bars(ax, names, [bb(res_t[n]) for n in names]); ax.set_ylabel("hit@10 (all validation readers)"); ax.tick_params(axis="x", rotation=28); ax.set_title("Tuned models on all validation readers")
rank = sorted(names, key=lambda n: -res_t[n]["hit10"].mean())
order4 = " > ".join("%s (%.3f)" % (n, res_t[n]["hit10"].mean()) for n in rank[:4])
d_h = E.paired(res_t["Hybrid"]["hit10"], res_t[rank[0] if rank[0] != "Hybrid" else rank[1]]["hit10"], IDX)
rep.fig(fig, "tuned_validation", f"After tuning, the order on {len(users_val):,} validation readers is {order4}. The hybrid minus the next best model is {d_h[0]:+.3f} (95% range {d_h[1]:+.3f} to {d_h[2]:+.3f}).", "5. Hybrid")
rep.result("val hit@10 hybrid", float(res_t["Hybrid"]["hit10"].mean()))
rep.result("val hit@10 tuned neighbours", float(res_t[knn.name]["hit10"].mean()))

# %% [markdown]
# ## 6. The popularity trap: how much of the accuracy is books the reader would have found anyway?
# **The idea of this study.** Hit rate rewards a model for listing a book the reader later liked. But some of those books were easy: the reader would likely have found them without any recommender. I call a held-out like **easy to find** when
# * it is by an author whose book the reader already liked (they would look for the next one), or
# * it is one of the 200 most popular books on Goodreads (everybody sees those).
#
# Every other held-out like is **hard to find**. The **non-obvious hit rate** is the share of readers for whom at least one hard-to-find like is in the top 10. A recommender is only useful for the part it adds on top of what readers do anyway. First I measure how much of each model's accuracy is easy, then I re-rank with two penalties (popularity, same author) to draw the accuracy against non-obvious accuracy and variety.

# %%
es_v = E.easy_setup(Hs, ctx.A, ctx.author_id, ctx.gr)
ru_, ri_, ez_ = E.easy_pairs(Rs, es_v)
rows = []
for m in (base[2], base[-1], knn, svd, con, hy):
    o = sw(m); t = E.trap_scores(o["top"], Rs, es_v); rows.append((m.name, o["hit10"].mean(), t["hard_hit"].mean(), t["easy_share"], t["easy_slots"]))
tm = pd.DataFrame(rows, columns=["model", "hit", "hard", "easy_share", "easy_slots"]); display(tm.round(4))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); x = np.arange(len(tm))
ax[0].bar(x - .2, tm.hit, .4, label="any held-out like", color="#4c78a8"); ax[0].bar(x + .2, tm.hard, .4, label="only hard-to-find likes", color="#e45756"); ax[0].set_xticks(x); ax[0].set_xticklabels(tm.model, rotation=30, ha="right", fontsize=7); ax[0].set_ylabel("hit@10"); ax[0].set_ylim(0, tm.hit.max() * 1.3); ax[0].legend(fontsize=7, loc="upper left"); ax[0].set_title("Accuracy with and without easy hits")
ax[1].bar(x, 100 * tm.easy_share, color="#f58518"); ax[1].set_xticks(x); ax[1].set_xticklabels(tm.model, rotation=30, ha="right", fontsize=7); ax[1].set_ylabel("% of the model's hits that were easy"); ax[1].set_title("How much of the score is the trap")
bh = tm.loc[tm.hit.idxmax()]
rep.fig(fig, "trap_by_model", f"{100*ez_.mean():.0f}% of all held-out likes are easy to find. The hybrid scores {tm.hit.iloc[-1]:.3f} on any like but {tm.hard.iloc[-1]:.3f} on hard-to-find likes, and {100*tm.easy_share.iloc[-1]:.0f}% of its hits were easy; for the Goodreads popularity list the easy share of hits is {100*tm.easy_share.iloc[0]:.0f}%. {100*tm.easy_slots.iloc[-1]:.0f}% of the hybrid's top-10 slots go to easy books.", "6. The popularity trap")
rep.result("val share of held-out likes that are easy %", float(100 * ez_.mean())); rep.result("val hybrid easy share of hits %", float(100 * tm.easy_share.iloc[-1])); rep.result("val hybrid hit@10 hard-to-find", float(tm.hard.iloc[-1]))

# %%
LP = (0, .5, 1, 2); LA = (0, 1, 3, 6)
rows = []
for la in LA:
    for lp in LP:
        o = sw(R.EasyPenalty(hy, lp, la, ctx.gr, ctx.A)); t = E.trap_scores(o["top"], Rs, es_v); b_ = E.beyond(o["top"], 10, pop_pct, N, share)
        rows.append((lp, la, o["hit10"].mean(), t["hard_hit"].mean(), t["easy_slots"], b_["coverage"], b_["pop_pct"], *E.boot(t["hard_hit"], idx=IDXs)[1:]))
gz = pd.DataFrame(rows, columns=["lp", "la", "hit", "hard", "easy_slots", "cov", "pop", "hard_lo", "hard_hi"]); display(gz.round(4))
fig, ax = plt.subplots(figsize=(6.8, 4.4))
for la, c_ in zip(LA, ("#4c78a8", "#f58518", "#e45756", "#54a24b")):
    d = gz[gz.la == la]; ax.plot(d.hit, d.hard, "o-", color=c_, label=f"author penalty {la}")
    for _, r_ in d.iterrows(): ax.annotate(f"{r_.lp:g}", (r_.hit, r_.hard), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("hit@10 on any held-out like"); ax.set_ylabel("hit@10 on hard-to-find likes only"); ax.legend(fontsize=8); ax.set_title("Accuracy against non-obvious accuracy (labels = popularity penalty)")
g00 = gz[(gz.lp == 0) & (gz.la == 0)].iloc[0]; gb = gz.loc[gz.hard.idxmax()]
rep.fig(fig, "trap_frontier", f"Without penalties the hybrid scores {g00.hit:.3f} on any like and {g00.hard:.3f} on hard-to-find likes. The best non-obvious score on the grid is {gb.hard:.3f} (popularity penalty {gb.lp:g}, author penalty {gb.la:g}), where the any-like score is {gb.hit:.3f}, so {100*(gb.hard-g00.hard)/max(g00.hard,1e-9):+.0f}% on hard likes for {100*(gb.hit-g00.hit)/max(g00.hit,1e-9):+.0f}% on all likes.", "6. The popularity trap")

# %%
pv_h = gz.pivot(index="la", columns="lp", values="hard"); pv_c = gz.pivot(index="la", columns="lp", values="cov") * 100
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4))
for a, pvv, lab, cm_ in [(ax[0], pv_h, "hit@10 on hard-to-find likes", "Blues"), (ax[1], pv_c, "coverage % of the catalogue", "Greens")]:
    im_ = a.imshow(pvv.values, cmap=cm_, aspect="auto"); a.set_xticks(range(len(LP))); a.set_xticklabels(LP); a.set_yticks(range(len(LA))); a.set_yticklabels(LA); a.set_xlabel("popularity penalty"); a.set_ylabel("author penalty"); a.set_title(lab); a.grid(False); plt.colorbar(im_, ax=a, shrink=.8)
    for i_ in range(len(LA)):
        for j_ in range(len(LP)): a.text(j_, i_, f"{pvv.values[i_, j_]:.3f}" if pvv is pv_h else f"{pvv.values[i_, j_]:.0f}", ha="center", va="center", fontsize=8)
rep.fig(fig, "trap_heatmaps", f"Hard-to-find accuracy ranges from {gz.hard.min():.3f} to {gz.hard.max():.3f} across the grid and coverage from {100*gz['cov'].min():.0f}% to {100*gz['cov'].max():.0f}%; the same-author penalty moves hard-to-find accuracy by {pv_h.max(0).max()-pv_h.iloc[0].max():+.3f} at its best popularity setting.", "6. The popularity trap")

# %%
keep = gz[gz.hit >= .8 * g00.hit]; sweet = keep.loc[keep.hard.idxmax()]
fig, ax = plt.subplots(figsize=(6.8, 4.2)); sc = ax.scatter(gz["cov"] * 100, gz.hard, c=gz.hit, cmap="viridis", s=70); plt.colorbar(sc, label="hit@10 on any like")
ax.scatter([sweet["cov"] * 100], [sweet.hard], s=260, facecolors="none", edgecolors="#e45756", lw=2); ax.annotate("sweet spot", (sweet["cov"] * 100, sweet.hard), xytext=(8, -14), textcoords="offset points", color="#e45756")
ax.scatter([g00["cov"] * 100], [g00.hard], marker="s", s=60, color="k"); ax.annotate("no penalty", (g00["cov"] * 100, g00.hard), xytext=(6, 6), textcoords="offset points")
ax.set_xlabel("coverage %"); ax.set_ylabel("hit@10 on hard-to-find likes"); ax.set_title("Where is the sweet spot?")
rep.fig(fig, "trap_sweet_spot", f"Rule: highest hard-to-find accuracy among settings that keep at least 80% of the any-like accuracy. Chosen on validation: popularity penalty {sweet.lp:g}, author penalty {sweet.la:g}, giving hard-to-find {sweet.hard:.3f} (no penalty {g00.hard:.3f}), any-like {sweet.hit:.3f} ({g00.hit:.3f}), coverage {100*sweet['cov']:.0f}% ({100*g00['cov']:.0f}%) and easy slots {100*sweet.easy_slots:.0f}% ({100*g00.easy_slots:.0f}%).", "6. The popularity trap")
SWEET = (float(sweet.lp), float(sweet.la)); rep.result("sweet spot popularity penalty", SWEET[0]); rep.result("sweet spot author penalty", SWEET[1])
rep.result("val hard hit@10 no penalty", float(g00.hard)); rep.result("val hard hit@10 sweet spot", float(sweet.hard)); rep.result("val any hit@10 sweet spot", float(sweet.hit)); rep.result("val coverage % sweet spot", float(100 * sweet["cov"]))

# %% [markdown]
# ## 7. Cold start: readers with little history
# **Why:** 33% of readers have fewer than 5 ratings. I take the tested readers and show each model only k of their training ratings (chosen at random), from none at all up to everything.

# %%
KN = [0, 1, 2, 3, 5, 10, 20, 1000]
cs_models = [base[2], knn, con, base[-1], hy]
rows = []
for k_ in KN:
    Hk = E.reveal(Hs, k_, seed=3)
    for m in cs_models:
        o = E.run(m, Hk, Rs); rows.append((m.name, k_, o["hit10"].mean(), E.boot(o["hit10"], idx=IDXs)[1], E.boot(o["hit10"], idx=IDXs)[2]))
cs = pd.DataFrame(rows, columns=["model", "k", "hit", "lo", "hi"])
fig, ax = plt.subplots(figsize=(8, 4))
xs = [min(k, 30) for k in KN]
for m in cs_models:
    d = cs[cs.model == m.name]; ax.plot(xs, d.hit, "o-", label=m.name); ax.fill_between(xs, d.lo, d.hi, alpha=.12)
ax.set_xticks(xs); ax.set_xticklabels(["0", "1", "2", "3", "5", "10", "20", "all"]); ax.set_xlabel("ratings of the reader that the model may see"); ax.set_ylabel("hit@10"); ax.legend(fontsize=8); ax.set_title("Cold-start curve (shaded = 95% range)")
h1 = cs[(cs.model == "Hybrid") & (cs.k == 1)].hit.iloc[0]; hall = cs[(cs.model == "Hybrid") & (cs.k == 1000)].hit.iloc[0]; h0 = cs[(cs.model == "Hybrid") & (cs.k == 0)].hit.iloc[0]
pg = cs[(cs.model == "Most popular on Goodreads") & (cs.k == 0)].hit.iloc[0]
rep.fig(fig, "cold_user_curve", f"With no history the hybrid scores {h0:.3f} and the popular list {pg:.3f}; with one rating the hybrid already reaches {h1:.3f}, and with the full history {hall:.3f}. A single rating gives {100*(h1-h0)/max(hall-h0,1e-9):.0f}% of the total gain over no history.", "7. Cold start")
rep.result("cold reader hit@10 with 0 ratings (hybrid)", float(h0)); rep.result("cold reader hit@10 with 1 rating (hybrid)", float(h1)); rep.result("reader hit@10 with full history (hybrid)", float(hall))

# %% [markdown]
# ## 8. Cold start: books nobody has rated
# **Why:** new books arrive all the time. For the 500 cold books, a rating-based model has no information, so the question is whether tags and authors can fill in. Every tested reader is asked to rank only the 500 cold books; a hit means a cold book they liked in the validation part.

# %%
cu = np.sort(r[(r.part == "cold_val") & (r.rating >= 4)].u.unique())
cu = cu[np.isin(cu, np.unique(r[r.part.isin(["train", "val", "exam"])].u))]
if len(cu) > 4000: cu = np.sort(np.random.default_rng(2).choice(cu, 4000, replace=False))
Hc = E.hist_matrix(r, ["train", "light"], cu, N); Relc = E.rel_matrix(r, "cold_val", cu, N)
IDXc = E.boot_idx(len(cu), BOOT, 2)
cold_models = [R.Random().fit(ctx), base[2], base[-1], knn, svd, con, hy]
rc = {m.name: E.run(m, Hc, Relc, cold_mask) for m in cold_models}
fig, ax = plt.subplots(figsize=(8.5, 3.6)); bars(ax, [m.name for m in cold_models], [E.boot(rc[m.name]["hit10"], idx=IDXc) for m in cold_models]); ax.set_ylabel("hit@10 among the 500 cold books"); ax.tick_params(axis="x", rotation=20); ax.set_title("Recommending books with no ratings")
cb = max(cold_models, key=lambda m: rc[m.name]["hit10"].mean())
rep.fig(fig, "cold_item_models", f"Among {len(cu):,} readers, picking 10 of the 500 cold books at random hits {rc['Random']['hit10'].mean():.3f}, rating-based models score {rc[knn.name]['hit10'].mean():.3f} (they have no information, so ties are broken at random), the popularity list {rc['Most popular on Goodreads']['hit10'].mean():.3f}, tags {rc['Content (tags)']['hit10'].mean():.3f} and the same-author rule {rc['Same author as liked books']['hit10'].mean():.3f}. Best: '{cb.name}'.", "8. Cold books")
rep.result("cold books hit@10 random", float(rc["Random"]["hit10"].mean())); rep.result("cold books hit@10 tags", float(rc["Content (tags)"]["hit10"].mean())); rep.result("cold books hit@10 same author", float(rc["Same author as liked books"]["hit10"].mean()))

# %%
need_ = np.diff(Hc.indptr)
grp = pd.cut(need_, [0, 3, 9, 29, 1000], labels=["1-3", "4-9", "10-29", "30+"])
rows = []
for g_ in grp.categories:
    m_ = np.asarray(grp == g_)
    if m_.sum() < 20: continue
    for m in (cold_models[0], con, base[-1]): rows.append((str(g_), m.name, rc[m.name]["hit10"][m_].mean(), int(m_.sum())))
cg = pd.DataFrame(rows, columns=["history", "model", "hit", "n"]); pv = cg.pivot(index="history", columns="model", values="hit")
fig, ax = plt.subplots(figsize=(7, 3.6)); pv.plot(kind="bar", ax=ax, rot=0); ax.set_xlabel("ratings in the reader's history"); ax.set_ylabel("hit@10 among cold books"); ax.set_title("Cold books by reader history length")
rep.fig(fig, "cold_item_by_history", f"Tag matching for cold books goes from {pv['Content (tags)'].iloc[0]:.3f} for readers with {pv.index[0]} ratings to {pv['Content (tags)'].iloc[-1]:.3f} for readers with {pv.index[-1]}; random picks stay at {pv['Random'].mean():.3f}. {'A longer history gives the tag profile more to work with.' if pv['Content (tags)'].iloc[-1] > pv['Content (tags)'].iloc[0] else 'A longer history does not raise the tag score here.'}", "8. Cold books")

# %% [markdown]
# ## 9. Predicting the star rating (a different question)
# **Why:** many tutorials judge recommenders by RMSE (root mean squared error: the typical size of the gap between predicted and actual stars). A model can predict stars well and still rank badly, so I measure both.

# %%
vp = r[r.part == "val"]
if len(vp) > 60000: vp = vp.sample(60000, random_state=0)
rm = []
bias = fit(R.BiasModel(), ctx); im = fit(R.ItemMean(), ctx)
kr = fit(R.KnnRating(bias, big.S if False else knn.S), ctx)
class Const:
    name = "Overall mean"
    def predict(self, u, i): return np.full(len(u), ctx.mu)
for m in (Const(), im, bias, kr):
    met, p = E.rating_metrics(m, vp); rm.append((m.name, met["rmse"], met["mae"]))
rm = pd.DataFrame(rm, columns=["model", "rmse", "mae"]); display(rm.round(4))
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.barh(rm.model[::-1], rm.rmse[::-1], color="#4c78a8"); ax.set_xlim(rm.rmse.min() - .1, rm.rmse.max() + .03); ax.set_xlabel("RMSE on validation ratings (stars, lower is better)"); ax.set_title("Predicting star ratings")
rep.fig(fig, "rating_rmse", f"Predicting the overall mean gives RMSE {rm.rmse[0]:.3f}; adding book and reader offsets gives {rm.rmse[2]:.3f} and the neighbour residuals {rm.rmse[3]:.3f}. The best model improves on the plain mean by {100*(rm.rmse[0]-rm.rmse.min())/rm.rmse[0]:.1f}%.", "9. Ratings")
rep.result("val RMSE overall mean", float(rm.rmse[0])); rep.result("val RMSE offsets", float(rm.rmse[2])); rep.result("val RMSE neighbours residual", float(rm.rmse[3]))

# %% [markdown]
# ## 10. Is the ranking stable across different random splits?
# **Why:** my split is random, so a lucky cut could flatter one model. I redo the whole split with three other seeds and compare on 1,500 readers.

# %%
rows = []
for sd in (11, 12, 13):
    r2, cold2 = D.split(r.drop(columns="part"), seed=sd)
    tr2 = r2[r2.part.isin(["train", "light"])]; c2 = R.Ctx(D.csr(tr2, nu, N, "rating"), books, T, cold2)
    u2 = D.pick_eval_users(r2, "val", n=1500 if not D.SMOKE else 400, seed=sd); H2 = E.hist_matrix(r2, ["train", "light"], u2, N); Rl2 = E.rel_matrix(r2, "val", u2, N)
    ks_ = R.ItemKNN(K_BEST, SHRINK, KIND, HIST).fit(c2)
    for nm, m in [("Most popular on Goodreads", R.PopGR().fit(c2)), ("Same author as liked books", R.SameAuthor().fit(c2)), (ks_.name, ks_), ("Content (tags)", R.Content().fit(c2))]:
        rows.append((sd, nm, E.run(m, H2, Rl2)["hit10"].mean()))
st_ = pd.DataFrame(rows, columns=["seed", "model", "hit"]); pv = st_.pivot(index="model", columns="seed", values="hit"); display(pv.round(4))
fig, ax = plt.subplots(figsize=(7.5, 3.6)); pv.plot(kind="bar", ax=ax, rot=15); ax.set_ylabel("hit@10"); ax.legend(title="split seed"); ax.set_title("Same models on three other random splits")
sp_ = pv.max(1) - pv.min(1)
rep.fig(fig, "split_stability", f"Across three new splits the models {'keep the same order every time' if len({tuple(pv[c].sort_values().index) for c in pv}) == 1 else 'do not keep the same order every time'}; the largest spread of one model between seeds is {sp_.max():.3f} ({sp_.idxmax()}), so differences between models bigger than that are not an accident of one split.", "10. Stability")
rep.result("max spread across split seeds", float(sp_.max()))

# %% [markdown]
# ## What goes into the final exam
# The settings below are frozen in `reports/results.json` and read by part 3.

# %%
rep.result("final item-item settings", {"k": K_BEST, "damping": SHRINK, "kind": KIND, "history": HIST}); rep.result("final SVD factors", SVD_K)
display(pd.Series({"neighbours": K_BEST, "damping": SHRINK, "kind": KIND, "history": HIST, "svd factors": SVD_K, **{f"w {k_}": v for k_, v in HW.items()}}))
assert not (train.part == "exam").any()
