# %% [markdown]
# # Amazon Fine Food Reviews, part 2: baselines, honest validation, experiments
#
# Everything here uses the **dev** reviews only: all reviews from before the last 12 months. The last 12 months from users who never wrote earlier stay sealed until part 3.
#
# **What this notebook answers**
# 1. **How much does a careless split inflate the score?** The same model is scored under five ways of cutting data. One review posted under several products and users who write many reviews can leak between train and test.
# 2. **What does the skewed star mix do to accuracy?** A model that always says "positive" is the first rung of a ladder of models.
# 3. **The model ladder on text:** a handful of strong words, tf-idf + logistic regression, naive Bayes, a small model on character n-grams, boosted trees on hand-made features.
# 4. **Tuning and ablations:** which settings matter, and which hand-made features carry the signal?
# 5. **Time drift:** train on early years, test on later years.
# 6. **Task B, helpfulness:** is the helpful share just review length and age?
#
# **Words I use**
# * **tf-idf**: each review becomes a list of word weights. A word that is frequent in this review but rare overall gets a big weight.
# * **Logistic regression**: a simple model that adds up one weight per word and turns the sum into a probability.
# * **Naive Bayes**: a model that multiplies how likely each word is in positive and in negative reviews, and compares the two.
# * **Character n-grams**: the model reads pieces of 2 to 4 letters, so "delicious" and "deliciously" share pieces.
# * **Boosted trees**: many small decision trees, each fixing the mistakes of the last.
# * **Cross-validation grouped by user (3-fold)**: split the users into 3 groups; train on two, test on the third, rotate. No user is ever in train and test at once. "mean +/- std" is the average over the 3 rounds and how much it wobbles.
# * **Balanced accuracy**: the average of the share of positives found and the share of negatives found. It is 50% for a model that always says "positive".
# * **F1 on negatives**: how well we find the negative reviews (a blend of: of the ones we flag, how many are right, and of all negatives, how many we flag).
# * **AUC**: the chance that a random positive review gets a higher score than a random negative one. 50% is a coin flip, 100% is perfect.
# * **R-squared (R2)**: the share of the ups and downs in the target that a model explains. 0 means no better than always guessing the average; below 0 is worse than that.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats, sparse
from IPython.display import display, Markdown
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
import lightgbm as lgb
from reportkit import Report, stage
from data import load_raw, tables, clean, pool, sentiment, make_splits, SMOKE, FRAC, MIN_VOTES, TUNE_N
from features import hand_features, GROUPS, FEATS
from models import (scores, rule_p, pick_words, tfidf, fit_lr, p_lr, fit_nb, fit_gbm, p_gbm, run_ladder, ladder_cv, group_folds, LADDER,
                    reliability, cached, SEED)
from features import POS, NEG
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/amazon_smoke" if SMOKE else PROJ); BLUE, RED, GREY, GREEN, GOLD = "#2f6db5", "#c0504d", "#8c8c8c", "#4f9d69", "#d9a441"
SEC = {"a": "1. Honest validation", "b": "2. The model ladder", "c": "3. Tuning and ablations", "d": "4. Time drift", "e": "5. Task B: helpfulness", "f": "6. Calibration"}
SPLIT_N = 60000; T0 = time.time()
with stage("load", 900): raw = load_raw()
with stage("tables", 900): T = tables(raw)
dev, tune = T.s_dev, T.tune
print(f"dev (sentiment rows, before {T.cut.date()}): {len(dev):,} | tune sample: {len(tune):,} rows, {tune.user.nunique():,} users | positive share {tune.y.mean():.3f}")
print(f"exam rows exist ({len(T.s_exam):,}) and stay sealed until notebook 03")
rep.result("dev rows (sentiment)", len(dev)); rep.result("tune rows", len(tune)); rep.result("exam cutoff date", str(T.cut.date()))
def sd(x): return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0

# %% [markdown]
# ## 1. Does the way I split the data change the score?
# **Guess written first:** a random split scores highest because the same user (and often the same text) lands on both sides. Cutting by user, by product or by time should each lower the score, and the cut that combines time and new users (strict) should be lowest.
#
# All six settings use the same model (tf-idf + logistic regression), the same number of training rows and the same number of test rows, so only the cut differs.
# * **random with copies**: random cut, repeat copies of one review under several products kept in.
# * **random**: random cut after removing repeat copies.
# * **user**: test users never appear in training.  **product**: test products never appear in training.
# * **time**: train on the earliest 80%, test on the latest 20%.  **strict**: the time cut, and test users who also appear in training are dropped.

# %%
frac = min(1.0, SPLIT_N / len(dev)); big = pool(dev, frac).reset_index(drop=True)
sp = make_splits(big); n_tr, n_te = len(next(iter(sp.values()))[0]), len(next(iter(sp.values()))[1])
nd, _ = clean(pool(raw), dedup=False, now=T.now); dev_nd = pool(sentiment(nd[nd.date < T.cut]), frac).reset_index(drop=True)
sp_nd = make_splits(dev_nd, n_train=n_tr, n_test=n_te)
rows, ptr = [], {}
for name, t, (a, b) in [("random with copies", dev_nd, sp_nd["random"])] + [(k, big, v) for k, v in sp.items()]:
    tr, te = t.iloc[a], t.iloc[b]; vm = fit_lr(tr.text, tr.y); p = p_lr(vm, te.text); sc = scores(te.y, p)
    rows.append({"split": name, "train": len(tr), "test": len(te), "accuracy": sc["accuracy"], "auc": sc["auc"], "positive share in test": te.y.mean(),
                 "test texts seen in train": te.text.isin(set(tr.text)).mean(), "test users seen in train": te.user.isin(set(tr.user)).mean(), "test products seen in train": te["item"].isin(set(tr["item"])).mean()})
S = pd.DataFrame(rows).set_index("split"); display(S.round(3))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); cs = [RED] + [BLUE] * (len(S) - 1)
axs[0].bar(S.index, S.accuracy * 100, color=cs); axs[0].scatter(range(len(S)), S["positive share in test"] * 100, color="k", marker="_", s=400, label="always-positive baseline", zorder=3)
axs[0].set_ylim(min(S.accuracy.min(), S['positive share in test'].min()) * 100 - 6, 100); axs[0].set_ylabel("accuracy %"); axs[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -.2)); axs[0].set_title("Accuracy by split")
axs[1].bar(S.index, S.auc * 100, color=cs); axs[1].set_ylim(S.auc.min() * 100 - 8, 100); axs[1].set_ylabel("AUC %"); axs[1].set_title("AUC by split")
for ax in axs:
    ax.set_xticks(range(len(S))); ax.set_xticklabels([n.replace("random with copies", "random,\nwith copies") for n in S.index], rotation=0, fontsize=8)
lo = S.auc.idxmin(); gap = (S.auc["random with copies"] - S.auc[lo]) * 100
gain = (S.accuracy - S["positive share in test"]) * 100; nc = S.drop("random with copies")
rep.fig(fig, "split_gaps", f"With {n_tr:,} training and {n_te:,} test reviews in every setting, AUC is {S.auc['random with copies']*100:.1f}% for a random split that keeps repeat copies and {S.auc[lo]*100:.1f}% for the lowest-scoring cut ('{lo}'), a gap of {gap:.1f} points. The other cuts land between {nc.auc.min()*100:.1f}% and {nc.auc.max()*100:.1f}% AUC. "
        f"Accuracy beats the always-positive line by {gain.min():.1f} to {gain.max():.1f} points across the settings; the line itself moves between {S['positive share in test'].min()*100:.0f}% and {S['positive share in test'].max()*100:.0f}% because each cut has a different test mix.", SEC["a"])
rep.result("AUC random split with copies", round(S.auc["random with copies"], 4)); rep.result("AUC lowest-scoring split", round(S.auc[lo], 4)); rep.result("lowest-scoring split name", lo)
verdict_split = "confirmed" if S.auc["random with copies"] >= S.auc.drop("random with copies").max() else "not confirmed"
display(Markdown(f"**Guess (random with copies scores highest): {verdict_split}.** Highest AUC is '{S.auc.idxmax()}' at {S.auc.max()*100:.1f}%. **Guess (strict scores lowest): {'confirmed' if lo == 'strict' else 'not confirmed'}.** Lowest AUC is '{lo}' at {S.auc.min()*100:.1f}%, strict is {S.auc['strict']*100:.1f}%." if "strict" in S.index else f"**Guess (random with copies scores highest): {verdict_split}.**"))

# %%
L = S[["test texts seen in train", "test users seen in train", "test products seen in train"]] * 100
fig, ax = plt.subplots(figsize=(9, 3.8)); w = .26
for i, (c, col) in enumerate(zip(L.columns, [RED, BLUE, GREEN])): ax.bar(np.arange(len(L)) + (i - 1) * w, L[c], w, label=c.replace("test ", "").replace(" in train", ""), color=col)
ax.set_xticks(range(len(L))); ax.set_xticklabels(L.index, rotation=30); ax.set_ylabel("% of test reviews"); ax.legend(title="seen in train"); ax.set_title("What leaks from train into test?")
rep.fig(fig, "leak_diagnostics", f"In a random split with copies, {L.loc['random with copies','test texts seen in train']:.1f}% of test texts also sit in training and {L.loc['random','test users seen in train']:.1f}% of test users (random cut after dedup) were seen before; "
        f"in the user split only {L.loc['user','test users seen in train']:.1f}% of test users were.", SEC["a"])

# %% [markdown]
# ## 2. The model ladder
# One 3-fold run, grouped by user, on the tuning sample. Each rung must beat the one under it to justify its cost. Metrics are averaged over the 3 rounds.

# %%
key = f"ladder_{SMOKE}_{len(tune)}_{int(tune.id.sum()) % 10**8}"
with stage("ladder", 1800): res, oof, folds = cached(key, lambda: ladder_cv(tune))
M = res.groupby("rung")[["accuracy", "balanced_acc", "f1_neg", "auc", "majority"]].agg(["mean", lambda x: sd(x)]).reindex(LADDER)
M.columns = [f"{a}_{'mean' if b == 'mean' else 'std'}" for a, b in M.columns]; display(M.round(3))
maj = M.majority_mean.iloc[0]
fig, ax = plt.subplots(figsize=(11, 4)); w = .27; x = np.arange(len(LADDER))
for i, (c, col, lab) in enumerate([("accuracy_mean", BLUE, "accuracy"), ("balanced_acc_mean", GOLD, "balanced accuracy"), ("f1_neg_mean", RED, "F1 on negative reviews")]):
    ax.bar(x + (i - 1) * w, M[c] * 100, w, color=col, label=lab)
ax.set_xticks(x); ax.set_xticklabels([r.replace(" (", "\n(") for r in LADDER], fontsize=8); ax.set_ylabel("%"); ax.legend(fontsize=8, ncol=3, loc="upper left"); ax.set_title("What skew hides: three scores for each rung")
a0 = M.loc["Always positive"]; gapm = (M.accuracy_mean - M.balanced_acc_mean); big_gap = gapm.idxmax()
rep.fig(fig, "skew_metrics", f"'Always positive' scores {a0.accuracy_mean*100:.1f}% accuracy but {a0.balanced_acc_mean*100:.0f}% balanced accuracy and {a0.f1_neg_mean*100:.0f}% F1 on negatives; the rung with the widest accuracy-minus-balanced gap is '{big_gap}' ({gapm.max()*100:.1f} points).", SEC["b"])
fig, axs = plt.subplots(1, 2, figsize=(11, 4)); yy = np.arange(len(LADDER))[::-1]
for ax, c, nm in [(axs[0], "accuracy", "Accuracy %"), (axs[1], "auc", "AUC %")]:
    ax.barh(yy, M[f"{c}_mean"] * 100, xerr=np.clip(M[f"{c}_std"] * 100, 0, None), color=BLUE, capsize=3); ax.set_yticks(yy); ax.set_yticklabels(LADDER if c == "accuracy" else [""] * len(LADDER), fontsize=8)
    ax.set_xlim(max(0, M[f"{c}_mean"].min() * 100 - 10), 100); ax.set_xlabel(nm + " (mean +/- std over 3 folds)")
axs[0].axvline(maj * 100, color="k", ls="--", lw=1); axs[0].text(maj * 100, -.9, " baseline", fontsize=8)
best = M.accuracy_mean.drop("Always positive").idxmax(); second = M.accuracy_mean.drop(["Always positive", best]).idxmax(); d12 = (M.accuracy_mean[best] - M.accuracy_mean[second]) * 100
spread = max(M.accuracy_std[best], M.accuracy_std[second]) * 100
rep.fig(fig, "ladder_cv", f"Best rung by accuracy: '{best}' at {M.accuracy_mean[best]*100:.1f}% ({(M.accuracy_mean[best]-maj)*100:+.1f} points over the {maj*100:.1f}% baseline); the next best, '{second}', is {d12:.1f} points behind, "
        f"{'a gap larger than' if d12 > spread else 'a gap inside'} the fold-to-fold wobble of {spread:.1f} points.", SEC["b"])
rep.result("best rung (dev CV accuracy)", best); rep.result("best rung accuracy %", round(M.accuracy_mean[best] * 100, 2)); rep.result("dev CV majority baseline %", round(maj * 100, 2))
M.to_csv(rep.dir / "ladder_cv.csv")

# %% [markdown]
# ### How many strong words does a rule need?
# A rule that counts a few positive words minus a few negative words is the cheapest model. I pick the k most telling words from the training rows of one fold and test them on the held-out users. The red marker is my own hand-written list.

# %%
a, b = folds[0]; tr, te = tune.iloc[a], tune.iloc[b]; ks = [1, 2, 3, 5, 10, 20, 50, 100]; accs = []
for k in ks:
    pos, neg = pick_words(tr.text, tr.y, k, min_count=10 if SMOKE else 30); accs.append(scores(te.y, rule_p(te.text, pos, neg)[0])["accuracy"])
hand = scores(te.y, rule_p(te.text)[0])["accuracy"]; lr_acc = scores(te.y, oof["Logistic regression (tf-idf)"][b])["accuracy"]; base0 = te.y.mean()
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.plot(ks, np.array(accs) * 100, marker="o", color=BLUE, label="words picked from train")
ax.scatter([len(POS)], [hand * 100], color=RED, zorder=3, s=60, label=f"my hand list ({len(POS)} + {len(NEG)} words)"); ax.axhline(base0 * 100, color="k", ls="--", lw=1, label="always positive"); ax.axhline(lr_acc * 100, color=GREEN, ls=":", label="tf-idf + logistic regression")
ax.set_xscale("log"); ax.set_xlabel("k = number of positive words and of negative words in the rule"); ax.set_ylabel("accuracy %"); ax.legend(fontsize=8); ax.set_title("A handful of words versus the full model")
kb = ks[int(np.argmax(accs))]
rep.fig(fig, "word_rule_curve", f"The word rule reaches {max(accs)*100:.1f}% accuracy at k = {kb} per side; the hand list scores {hand*100:.1f}%, the baseline is {base0*100:.1f}% and the full tf-idf model {lr_acc*100:.1f}%, so a short rule closes {(max(accs)-base0)/max(lr_acc-base0,1e-9)*100:.0f}% of the way from baseline to full model.", SEC["b"])

# %% [markdown]
# ## 3. Tuning and ablations
# Every grid below uses the same 3 user-grouped folds. I do not tune on the exam. The tf-idf matrices are built once per fold where the setting allows it.

# %%
def fold_mats(**vkw):
    out = []
    for a, b in folds:
        v = tfidf(**vkw); Xa = v.fit_transform(tune.text.iloc[a]); out.append((Xa, tune.y.iloc[a].to_numpy(), v.transform(tune.text.iloc[b]), tune.y.iloc[b].to_numpy()))
    return out
def cv_lr(mats, C=2.0, cw=None):
    r = []
    for Xa, ya, Xb, yb in mats: r.append(scores(yb, LogisticRegression(C=C, solver="liblinear", class_weight=cw).fit(Xa, ya).predict_proba(Xb)[:, 1]))
    return pd.DataFrame(r)
with stage("grid C", 900):
    mats = fold_mats(); Cs = [.25, .5, 1, 2, 4, 8, 16]; gc = {C: cv_lr(mats, C) for C in Cs}
am = np.array([gc[C].accuracy.mean() for C in Cs]); asd = np.array([sd(gc[C].accuracy) for C in Cs])
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.errorbar(range(len(Cs)), am * 100, yerr=np.clip(asd * 100, 0, None), marker="o", color=BLUE, capsize=3)
ax.set_xticks(range(len(Cs))); ax.set_xticklabels(Cs); ax.set_xlabel("C (higher = trust the training words more, less shrinkage)"); ax.set_ylabel("accuracy %"); ax.set_title("Logistic regression: strength of shrinkage")
bi = int(np.argmax(am)); rep.fig(fig, "tfidf_C_grid", f"Accuracy peaks at C = {Cs[bi]} ({am[bi]*100:.2f}%); the full range across the grid is {(am.max()-am.min())*100:.2f} points against a fold wobble of about {asd.mean()*100:.2f}, so C {'matters' if (am.max()-am.min()) > 2*asd.mean() else 'matters little'}.", SEC["c"])
BEST_C = Cs[bi]; rep.result("best C", BEST_C)
alphas = [.03, .1, .3, 1, 3]; gn = []
for al in alphas:
    from sklearn.naive_bayes import MultinomialNB
    gn.append(pd.DataFrame([scores(yb, MultinomialNB(alpha=al).fit(Xa, ya).predict_proba(Xb)[:, 1]) for Xa, ya, Xb, yb in mats]))
nm_ = np.array([g.accuracy.mean() for g in gn]); fig, ax = plt.subplots(figsize=(7, 3.6)); ax.errorbar(range(len(alphas)), nm_ * 100, yerr=np.clip([sd(g.accuracy) * 100 for g in gn], 0, None), marker="o", color=GREEN, capsize=3)
ax.set_xticks(range(len(alphas))); ax.set_xticklabels(alphas); ax.set_xlabel("alpha (smoothing: how much unseen words are forgiven)"); ax.set_ylabel("accuracy %"); ax.set_title("Naive Bayes smoothing")
rep.fig(fig, "nb_alpha_grid", f"Naive Bayes is best at alpha = {alphas[int(np.argmax(nm_))]} ({nm_.max()*100:.2f}% accuracy) and worst at alpha = {alphas[int(np.argmin(nm_))]} ({nm_.min()*100:.2f}%); logistic regression at its best C is {am.max()*100:.2f}%.", SEC["c"])

# %%
mf = [1000, 3000, 10000, 20000, 50000]; gf = {}
with stage("grid features", 900):
    for m in mf: gf[m] = cv_lr(fold_mats(max_features=m), BEST_C)
fm = np.array([gf[m].accuracy.mean() for m in mf]); fig, ax = plt.subplots(figsize=(7, 3.6)); ax.errorbar(range(len(mf)), fm * 100, yerr=np.clip([sd(gf[m].accuracy) * 100 for m in mf], 0, None), marker="o", color=BLUE, capsize=3)
ax.set_xticks(range(len(mf))); ax.set_xticklabels([f"{m:,}" for m in mf]); ax.set_xlabel("vocabulary size cap (max_features)"); ax.set_ylabel("accuracy %"); ax.set_title("How many words does the model need?")
rep.fig(fig, "tfidf_features_grid", f"Going from {mf[0]:,} to {mf[-1]:,} words changes accuracy from {fm[0]*100:.2f}% to {fm[-1]*100:.2f}%; the best size is {mf[int(np.argmax(fm))]:,}; the step from {mf[2]:,} to {mf[-1]:,} words is {(fm[-1]-fm[2])*100:+.2f} points, so a small cap {'costs accuracy' if fm[2] - fm[-1] > .005 else 'keeps memory low at little cost'}.", SEC["c"])
variants = {"default: words + pairs": {}, "single words only": {"ngram": (1, 1)}, "keep capital letters": {"lowercase": False}, "drop filler words": {"stop_words": "english"},
            "only words in 10+ reviews": {"min_df": 10}, "presence only (no counts)": {"binary": True}}
gv = {}
with stage("text choices", 900):
    for k, kw in variants.items(): gv[k] = cv_lr(fold_mats(**kw), BEST_C)
vm_ = pd.Series({k: g.accuracy.mean() for k, g in gv.items()}); vs_ = pd.Series({k: sd(g.accuracy) for k, g in gv.items()})
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(vm_.index[::-1], vm_.values[::-1] * 100, xerr=np.clip(vs_.values[::-1] * 100, 0, None), color=[GREY if k.startswith("default") else BLUE for k in vm_.index[::-1]], capsize=3)
ax.set_xlim(vm_.min() * 100 - 3, vm_.max() * 100 + 1.5); ax.set_xlabel("accuracy % (mean +/- std)"); ax.set_title("Text choices, one at a time")
dv = (vm_ - vm_["default: words + pairs"]).drop("default: words + pairs") * 100
rep.fig(fig, "text_choices", f"Against the default ({vm_['default: words + pairs']*100:.2f}%), the best change is '{dv.idxmax()}' ({dv.max():+.2f} points) and the worst is '{dv.idxmin()}' ({dv.min():+.2f}); a fold wobble is about {vs_.mean()*100:.2f} points, so changes under that are noise.", SEC["c"])
print(f"elapsed so far: {time.time()-T0:.0f}s")

# %% [markdown]
# ### Skew: weights and threshold
# The model says "positive" when its probability passes a cutoff, by default 0.5. With 8 positives for every 2 negatives that cutoff favours the common class. I try (a) telling the model to weight negatives more (`class_weight`), and (b) moving the cutoff. The cutoff is picked on the out-of-fold probabilities of the dev data, never on the exam.

# %%
p_lr_oof = oof["Logistic regression (tf-idf)"]; y_t = tune.y.to_numpy(); thr = np.arange(.3, .96, .025)
cur = pd.DataFrame([scores(y_t, p_lr_oof, t) for t in thr], index=thr); t_star = float(cur.balanced_acc.idxmax()); rep.result("threshold chosen on dev", round(t_star, 3))
cw = cv_lr(mats, BEST_C, "balanced"); base_row = pd.DataFrame([scores(y_t, p_lr_oof)]).iloc[0]; star_row = cur.loc[t_star]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for c, col, lab in [("accuracy", BLUE, "accuracy"), ("balanced_acc", GOLD, "balanced accuracy"), ("f1_neg", RED, "F1 on negatives")]: axs[0].plot(thr, cur[c] * 100, color=col, label=lab)
axs[0].axvline(t_star, color="k", ls=":"); axs[0].set_xlabel("cutoff for saying 'positive'"); axs[0].set_ylabel("%"); axs[0].legend(fontsize=8); axs[0].set_title("Moving the cutoff")
lab3 = ["default (cutoff .5)", "balanced class weights", f"cutoff {t_star:.2f}"]; vals = [[base_row.accuracy, base_row.balanced_acc, base_row.f1_neg], [cw.accuracy.mean(), cw.balanced_acc.mean(), cw.f1_neg.mean()], [star_row.accuracy, star_row.balanced_acc, star_row.f1_neg]]
for i, (c, col) in enumerate(zip(["accuracy", "balanced acc", "F1 neg"], [BLUE, GOLD, RED])): axs[1].bar(np.arange(3) + (i - 1) * .27, [v[i] * 100 for v in vals], .27, color=col, label=c)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(lab3, fontsize=8); axs[1].set_ylim(40, 100); axs[1].legend(fontsize=8); axs[1].set_title("Three ways to treat the skew")
rep.fig(fig, "threshold_and_class_weight", f"Moving the cutoff from 0.50 to {t_star:.2f} changes accuracy by {(star_row.accuracy-base_row.accuracy)*100:+.1f} points and F1 on negatives by {(star_row.f1_neg-base_row.f1_neg)*100:+.1f}; balanced class weights give F1 on negatives {cw.f1_neg.mean()*100:.1f}% against {base_row.f1_neg*100:.1f}% by default.", SEC["c"])

# %%
a, b = folds[0]; tr_all, te0 = tune.iloc[a], tune.iloc[b]; sizes = [s for s in [500, 1000, 2000, 4000, 8000, 16000] if s < len(tr_all)] + [len(tr_all)]; rr = np.random.default_rng(SEED); lc = {"Logistic regression (tf-idf)": [], "Naive Bayes (tf-idf)": []}
for n in sizes:
    pa, pb = [], []
    for rpt in range(2):
        i = rr.choice(len(tr_all), n, replace=False); t_ = tr_all.iloc[i]
        pa.append(scores(te0.y, p_lr(fit_lr(t_.text, t_.y, C=BEST_C), te0.text))["accuracy"]); v, m = fit_nb(t_.text, t_.y); pb.append(scores(te0.y, m.predict_proba(v.transform(te0.text))[:, 1])["accuracy"])
    lc["Logistic regression (tf-idf)"].append(np.mean(pa)); lc["Naive Bayes (tf-idf)"].append(np.mean(pb))
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for (k, v), c in zip(lc.items(), [BLUE, GREEN]): ax.plot(sizes, np.array(v) * 100, marker="o", label=k, color=c)
ax.axhline(te0.y.mean() * 100, color="k", ls="--", lw=1, label="always positive"); ax.set_xscale("log"); ax.set_xlabel("training reviews"); ax.set_ylabel("accuracy %"); ax.legend(fontsize=8); ax.set_title("Learning curve")
v = np.array(lc["Logistic regression (tf-idf)"]) * 100
rep.fig(fig, "learning_curve", f"Logistic regression goes from {v[0]:.1f}% with {sizes[0]:,} training reviews to {v[-1]:.1f}% with {sizes[-1]:,}; the last step ({sizes[-2]:,} to {sizes[-1]:,}) changes it by {v[-1]-v[-2]:+.2f} points, so more data {'still helps' if v[-1]-v[-2] > .3 else 'is flattening out'}.", SEC["c"])

# %%
F = hand_features(tune.text); cfg = {"all features": FEATS}
for g, cols in GROUPS.items(): cfg[f"without {g}"] = [c for c in FEATS if c not in cols]
cfg["style only (length, punctuation, caps)"] = GROUPS["length"] + GROUPS["punctuation"] + GROUPS["caps"]; cfg["lexicon + negation only"] = GROUPS["lexicon"] + GROUPS["negation and flips"]
ab = {}
with stage("gbm ablation", 900):
    for k, cols in cfg.items(): ab[k] = pd.DataFrame([scores(tune.y.iloc[b], p_gbm(fit_gbm(F.iloc[a], tune.y.iloc[a], cols=cols), F.iloc[b])) for a, b in folds])
abm = pd.Series({k: v.auc.mean() for k, v in ab.items()}); abs_ = pd.Series({k: sd(v.auc) for k, v in ab.items()})
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.barh(abm.index[::-1], abm.values[::-1] * 100, xerr=np.clip(abs_.values[::-1] * 100, 0, None), color=[GREY if k == "all features" else RED if k.startswith("without") else BLUE for k in abm.index[::-1]], capsize=3)
ax.set_xlim(abm.min() * 100 - 3, abm.max() * 100 + 1); ax.set_xlabel("AUC % (mean +/- std)"); ax.set_title("Boosted trees: which hand-made features carry the signal?")
loss = (abm["all features"] - abm.filter(like="without")) * 100
rep.fig(fig, "gbm_group_ablation", f"Removing '{loss.idxmax().replace('without ', '')}' lowers AUC the most ({loss.max():.2f} points); removing '{loss.idxmin().replace('without ', '')}' moves it by {-loss.min():+.2f}; style-only features reach {abm['style only (length, punctuation, caps)']*100:.1f}% AUC and lexicon + negation only reach {abm['lexicon + negation only']*100:.1f}%.", SEC["c"])
rep.result("boosted trees dev CV AUC", round(abm["all features"], 4))

# %% [markdown]
# ## 4. Time drift
# **Guess written first:** a model trained on early years loses accuracy on later years because the language, the products and the star habits move. The further away the test year, the bigger the loss.

# %%
dv_ = pool(dev, min(1.0, 80000 / len(dev))).reset_index(drop=True); yc = dv_.groupby("year").size(); ok = [y for y in yc.index if yc[y] >= (150 if SMOKE else 800)]
cum = yc.cumsum(); y0 = next((y for y in ok if cum[y] >= (800 if SMOKE else 4000)), None)
test_years = [y for y in ok if y > y0] if y0 is not None else []
if len(test_years) >= 2:
    trn = dv_[dv_.year <= y0]; trn = trn.sample(min(len(trn), 15000), random_state=SEED); vm = fit_lr(trn.text, trn.y, C=BEST_C); dr = []
    for y in test_years:
        te_ = dv_[dv_.year == y]; te_ = te_.sample(min(len(te_), 5000), random_state=SEED); sc = scores(te_.y, p_lr(vm, te_.text)); dr.append({"year": y, "gap": y - y0, "accuracy": sc["accuracy"], "auc": sc["auc"], "majority": te_.y.mean(), "n": len(te_)})
    DR = pd.DataFrame(dr); display(DR.round(3)); rho = stats.spearmanr(DR.gap, DR.auc)[0] if len(DR) > 2 else np.nan
    fig, ax = plt.subplots(figsize=(8, 3.8)); ax.plot(DR.year, DR.auc * 100, marker="o", color=BLUE, label="AUC"); ax.plot(DR.year, DR.accuracy * 100, marker="s", color=GREEN, label="accuracy"); ax.plot(DR.year, DR.majority * 100, color="k", ls="--", label="always positive")
    ax.set_xticks(DR.year.astype(int)); ax.set_xlabel(f"test year (model trained on {dv_.year.min()} to {y0})"); ax.set_ylabel("%"); ax.legend(fontsize=8); ax.set_title("Train on the early years, test on each later year")
    gn = (DR.accuracy - DR.majority) * 100
    rep.fig(fig, "drift_by_year", f"AUC is {DR.auc.iloc[0]*100:.1f}% one year after the training period and {DR.auc.iloc[-1]*100:.1f}% in {int(DR.year.iloc[-1])}, so the ranking quality barely moves over these {len(DR)} test years (a rank correlation on {len(DR)} points, {rho:+.2f}, says little). "
            f"Accuracy goes from {DR.accuracy.iloc[0]*100:.1f}% to {DR.accuracy.iloc[-1]*100:.1f}%, but the always-positive line goes from {DR.majority.iloc[0]*100:.1f}% to {DR.majority.iloc[-1]*100:.1f}%, so the lead over it is {gn.iloc[0]:+.1f} then {gn.iloc[-1]:+.1f} points: the guess of a growing loss is {'supported' if DR.auc.iloc[-1] < DR.auc.iloc[0] - .01 else 'not supported on AUC'}.", SEC["d"])
    rep.result("drift AUC first test year", round(DR.auc.iloc[0], 4)); rep.result("drift AUC last test year", round(DR.auc.iloc[-1], 4))
else: print("not enough years with enough reviews for the drift figure on this table")

# %%
Ly = ok[-1] if ok else None
if Ly is not None and len(ok) >= 4:
    te_ = dv_[dv_.year == Ly]; te_ = te_.sample(min(len(te_), 5000), random_state=SEED); before = dv_[dv_.year < Ly]; yb_ = before.groupby("year").size(); MINW = 300 if SMOKE else 3000
    def take(order):
        got, tot = [], 0
        for y_ in order:
            got.append(y_); tot += yb_[y_]
            if tot >= MINW: break
        return got if tot >= MINW else []
    old_y, new_y = take(list(yb_.index)), take(list(yb_.index[::-1]))
    if old_y and new_y and not set(old_y) & set(new_y):
        yr_ = lambda ys: str(min(ys)) if min(ys) == max(ys) else f"{min(ys)}-{max(ys)}"
        lab_o, lab_n = f"oldest years ({yr_(old_y)})", f"latest years before test ({yr_(new_y)})"
        wins = {"all earlier years": before, lab_o: before[before.year.isin(old_y)], lab_n: before[before.year.isin(new_y)]}
        n_eq = min(12000, min(len(v) for v in wins.values())); wr = {}
        for k, v in wins.items():
            r_ = []
            for sd_ in range(3):
                t_ = v.sample(n_eq, random_state=sd_); r_.append(scores(te_.y, p_lr(fit_lr(t_.text, t_.y, C=BEST_C), te_.text)))
            wr[k] = pd.DataFrame(r_)
        wm = pd.Series({k: v.auc.mean() for k, v in wr.items()}); ws = pd.Series({k: sd(v.auc) for k, v in wr.items()})
        fig, ax = plt.subplots(figsize=(8.5, 3.6)); ax.bar(range(3), wm * 100, yerr=np.clip(ws * 100, 0, None), color=[GREY, RED, GREEN], capsize=4); ax.set_xticks(range(3)); ax.set_xticklabels(wm.index, fontsize=8)
        ax.set_ylim(wm.min() * 100 - 4, 100); ax.set_ylabel("AUC % on the test year"); ax.set_title(f"Which past helps most for {Ly}? ({n_eq:,} training reviews each)")
        d_ = wm[lab_n] - wm[lab_o]
        rep.fig(fig, "train_window", f"For test year {Ly}, with {n_eq:,} training reviews in each window, the oldest years give AUC {wm[lab_o]*100:.1f}% and the latest years give {wm[lab_n]*100:.1f}% (draw-to-draw wobble up to {ws.max()*100:.2f}); "
                f"so {'recent data helps' if d_ > 2 * ws.max() else 'older data does about as well' if abs(d_) <= 2 * ws.max() else 'older data does better'} at equal training size.", SEC["d"])
    else: print("no two separate year windows with enough reviews: training-window figure skipped")
else: print("too few years for the training-window figure")

# %% [markdown]
# ## 5. Task B: is helpfulness just length and age?
# Only reviews with at least 5 voters are used (below that, a share like 1 of 1 is a coin toss). All years and all users are used here, minus a fifth of the users kept back for the exam in part 3. The target is the helpful share, a number between 0 and 1.
#
# **Guess written first:** length and age explain most of what the models can explain, and the text adds little. This matters because a product team would not want a "helpfulness model" that only learns "old and long".

# %%
hvd = T.hv_dev.copy(); print(f"Task B dev rows: {len(hvd):,}, mean helpful share {hvd.helpful_share.mean():.3f}")
def pr(x, y, z):
    """Partial Spearman of x and y after removing the rank trend of z from both."""
    rx, ry, rz = [stats.rankdata(v) for v in (x, y, z)]
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz); return float(np.corrcoef(ex, ey)[0, 1])
if len(hvd) >= 100:
    hvd["n_words"] = hvd.text.str.split().str.len().clip(lower=1)
    raw_rho = stats.spearmanr(hvd.n_words, hvd.helpful_share)[0]; part_rho = pr(hvd.n_words, hvd.helpful_share, hvd.age_days); age_rho = stats.spearmanr(hvd.age_days, hvd.helpful_share)[0]
    hvd["age_t"] = pd.qcut(hvd.age_days, 3, labels=["newest third", "middle third", "oldest third"], duplicates="drop"); hvd["len_q"] = pd.qcut(hvd.n_words, 5, duplicates="drop")
    piv = hvd.groupby(["age_t", "len_q"], observed=True).helpful_share.mean().unstack(0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for c, col in zip(piv.columns, [GREEN, GOLD, RED]): axs[0].plot(range(len(piv)), piv[c] * 100, marker="o", label=c, color=col)
    axs[0].set_xticks(range(len(piv))); axs[0].set_xticklabels([f"{int(i.left)}-{int(i.right)}" for i in piv.index], fontsize=8, rotation=20); axs[0].set_xlabel("review length in words"); axs[0].set_ylabel("average helpful share %"); axs[0].legend(fontsize=8); axs[0].set_title("Length effect inside each age group")
    sb = hvd.groupby("score").helpful_share.agg(["mean", "size"]); axs[1].bar(sb.index.astype(str), sb["mean"] * 100, color=BLUE)
    for i, (m, n) in enumerate(zip(sb["mean"], sb["size"])): axs[1].text(i, m * 100, f"n={n:,}", ha="center", va="bottom", fontsize=8)
    axs[1].set_xlabel("stars"); axs[1].set_ylabel("average helpful share %"); axs[1].set_title("Helpful share by stars")
    keeps = abs(part_rho) >= .5 * abs(raw_rho)
    rep.fig(fig, "helpfulness_confound", f"Rank correlation of helpful share with length is {raw_rho:+.2f}; after removing the age trend it is {part_rho:+.2f} ({'age does not explain the length link' if keeps else 'age explains much of the length link'}); with age itself it is {age_rho:+.2f}. The lowest average share is in the {int(sb['mean'].idxmin())}-star group ({sb['mean'].min()*100:.0f}%), the highest in the {int(sb['mean'].idxmax())}-star group ({sb['mean'].max()*100:.0f}%), so stars also line up with helpfulness. Only age was removed here; other causes of the length link are not ruled out.", SEC["e"])
    rep.result("helpful share vs length (rank corr)", round(raw_rho, 3)); rep.result("helpful share vs length after age removed", round(part_rho, 3))

# %%
if len(hvd) >= 100:
    Fh = hand_features(hvd.text); Fh["age_days"] = hvd.age_days.to_numpy(); Fh["stars"] = hvd.score.to_numpy(); yh = hvd.helpful_share.to_numpy(); fh = group_folds(hvd.user.to_numpy(), 3)
    def gbr(cols): return lambda a, b: lgb.LGBMRegressor(n_estimators=150, num_leaves=7, learning_rate=.05, min_child_samples=25, subsample=.8, subsample_freq=1, random_state=SEED, n_jobs=2, verbose=-1).fit(Fh.iloc[a][cols], yh[a]).predict(Fh.iloc[b][cols])
    def ridge_text(extra):
        def f(a, b):
            v = tfidf(max_features=20000, ngram=(1, 2)); Xa, Xb = v.fit_transform(hvd.text.iloc[a]), v.transform(hvd.text.iloc[b])
            if extra:
                Z = np.log1p(Fh[["age_days", "n_words"]].to_numpy()); mu, sg = Z[a].mean(0), Z[a].std(0) + 1e-9; Xa = sparse.hstack([Xa, (Z[a] - mu) / sg]).tocsr(); Xb = sparse.hstack([Xb, (Z[b] - mu) / sg]).tocsr()
            return Ridge(alpha=3.0).fit(Xa, yh[a]).predict(Xb)
        return f
    models_b = {"always the average": lambda a, b: np.full(len(b), yh[a].mean()), "age only": gbr(["age_days"]), "length only": gbr(["n_words"]), "age + length": gbr(["age_days", "n_words"]),
                "age + length + stars": gbr(["age_days", "n_words", "stars"]), "all hand features + age + stars": gbr(FEATS + ["age_days", "stars"]), "text only (tf-idf ridge)": ridge_text(False), "text + age + length": ridge_text(True)}
    rb = {}
    with stage("task B", 900):
        for k, f in models_b.items(): rb[k] = pd.DataFrame([{"r2": r2_score(yh[b], (p := f(a, b))), "rho": stats.spearmanr(yh[b], p)[0] if np.std(p) > 0 else 0.0} for a, b in fh])
    rbm = pd.Series({k: v.r2.mean() for k, v in rb.items()}); rbs = pd.Series({k: sd(v.r2) for k, v in rb.items()})
    fig, ax = plt.subplots(figsize=(8.5, 3.9)); ax.barh(rbm.index[::-1], rbm.values[::-1] * 100, xerr=np.clip(rbs.values[::-1] * 100, 0, None), color=[GREY if k.startswith("always") else BLUE for k in rbm.index[::-1]], capsize=3)
    ax.axvline(0, color="k", lw=.8); ax.set_xlabel("R2 % (share of the ups and downs explained; mean +/- std over 3 folds)"); ax.set_title("Task B: predicting the helpful share")
    bt = rbm.drop("always the average").idxmax(); al = rbm["age + length"]
    rep.fig(fig, "helpfulness_models", f"'age + length' explains {al*100:.1f}% of the spread; the best model, '{bt}', explains {rbm[bt]*100:.1f}% ({(rbm[bt]-al)*100:+.1f} points over age + length, fold wobble {rbs[bt]*100:.1f}); text alone explains {rbm['text only (tf-idf ridge)']*100:.1f}%.", SEC["e"])
    rep.result("Task B best model (dev CV)", bt); rep.result("Task B best R2 %", round(rbm[bt] * 100, 2)); rep.result("Task B age+length R2 %", round(al * 100, 2))
    display(Markdown(f"**Guess (age + length explain most, text adds little): {'confirmed' if rbm['text only (tf-idf ridge)'] < al + 2*rbs['age + length'] and rbm[bt] - al < .02 else 'not confirmed'}.** age+length R2 {al*100:.1f}%, best {rbm[bt]*100:.1f}%."))
else: print("fewer than 100 helpfulness rows on this table: Task B skipped")

# %% [markdown]
# ## 6. Calibration of the positive probability (dev, out-of-fold)
# A model that says "90% positive" should be right about 90% of the time. I check that on the out-of-fold probabilities of tf-idf + logistic regression. Part 3 repeats it on the exam.

# %%
mp_, ra_, n_, ece = reliability(y_t, p_lr_oof, 10)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8)); axs[0].plot([0, 1], [0, 1], color=GREY, ls="--"); axs[0].plot(mp_, ra_, marker="o", color=BLUE); axs[0].set_xlabel("predicted probability of positive"); axs[0].set_ylabel("share actually positive"); axs[0].set_title("Reliability curve (10 equal-size bins)")
axs[1].hist(p_lr_oof, bins=30, color=BLUE); axs[1].set_yscale("log"); axs[1].set_xlabel("predicted probability"); axs[1].set_title("How confident is the model?")
over = (mp_ - ra_ > .03).sum()
rep.fig(fig, "oof_calibration", f"Expected calibration error is {ece*100:.2f} points (average gap between predicted and actual); in {int(over)} of {len(mp_)} bins the model is more than 3 points too confident, and {(p_lr_oof>.9).mean()*100:.0f}% of reviews get a probability above 0.9.", SEC["f"])
rep.result("dev ECE %", round(ece * 100, 2))
print(f"figures so far: {rep.count()} | notebook seconds: {time.time()-T0:.0f}")
