# %% [markdown]
# # Amazon Fine Food Reviews, part 3: the final exam, mistakes, and what the models learned
#
# The exam is the last 12 months of the file, from users who never wrote a review before that. It was sealed in parts 1 and 2. I open it once here: train on all dev reviews with the settings picked in part 2, score the exam, and report ranges.
#
# **Expectation written before opening the exam (from part 2):** the exam will score below the dev cross-validation, because it has later reviews from unseen users. I expect the word models to lose more than the boosted trees on hand-made features, because words drift with the years while writing style drifts less. I will compute whether that held.
#
# **Words I use**
# * **Bootstrap range (95%)**: redraw the exam reviews with replacement 200 times and score each redraw. The middle 95% of those scores is the range. If two models' ranges overlap a lot, I cannot call one better.
# * **Calibration**: when the model says "90% positive", is it right 90% of the time? **ECE** is the average gap between what the model says and what happens.
# * **Isotonic recalibration**: a monotone curve learned on dev predictions that maps raw probabilities to calibrated ones.
# * **Permutation importance**: shuffle one feature's values among the exam reviews and see how much AUC drops. A big drop means the model leans on that feature.
# * **SHAP**: for each review, how many points of the model's score each feature added or took away. Averages over reviews show which features matter and in which direction.
# * **Partial dependence**: set one feature to a value for every review, average the model's probability, and repeat over a range of values. It shows the shape of the effect.

# %%
import sys, pathlib, warnings, time, textwrap
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats, sparse
from IPython.display import display, Markdown
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, confusion_matrix, r2_score, roc_auc_score
import lightgbm as lgb
from reportkit import Report, stage
from data import load_raw, tables, SMOKE, MIN_VOTES
from features import hand_features, FEATS, GROUPS
from models import (scores, rule_p, run_ladder, ladder_cv, fit_lr, p_lr, fit_gbm, p_gbm, tfidf, bootstrap, reliability, pdp, cached, LADDER, SEED)
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/amazon_smoke" if SMOKE else PROJ); BLUE, RED, GREY, GREEN, GOLD = "#2f6db5", "#c0504d", "#8c8c8c", "#4f9d69", "#d9a441"
SEC = {"a": "1. The exam", "b": "2. Calibration", "c": "3. Where it works and where it fails", "d": "4. Reading the mistakes", "e": "5. What the models learned", "f": "6. Task B exam", "g": "7. Summary"}
BOOT = 100 if SMOKE else 200; T0 = time.time()
def sd(x): return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
with stage("load", 900): raw = load_raw()
with stage("tables", 900): T = tables(raw)
dev, ex, tune = T.s_dev, T.s_exam, T.tune
print(f"dev {len(dev):,} rows | EXAM {len(ex):,} rows from {ex.user.nunique():,} users never seen before {T.cut.date()} | exam positive share {ex.y.mean():.3f}")
assert len(ex) > 0 and not set(dev.user) & set(ex.user), "exam must be new users only"
BEST_C = rep.res.get("best C", 2.0); T_STAR = rep.res.get("threshold chosen on dev", .5); print("settings from part 2: C =", BEST_C, "| cutoff =", T_STAR, "| part-2 results found:", bool(rep.res))

# %% [markdown]
# ## 1. Open the exam once
# Every model is trained on all dev reviews and scored on the exam. Nothing is tuned on the exam.

# %%
with stage("final fits", 1800):
    F_dev, F_ex = hand_features(dev.text), hand_features(ex.text)
    P = run_ladder(dev, ex, F_dev, F_ex, rungs=[r for r in LADDER if r not in ("Logistic regression (tf-idf)", "Boosted trees (hand features)")])
    vm_lr = fit_lr(dev.text, dev.y, C=BEST_C); P["Logistic regression (tf-idf)"] = p_lr(vm_lr, ex.text)
    gbm = fit_gbm(F_dev, dev.y); P["Boosted trees (hand features)"] = p_gbm(gbm, F_ex)
P = {r: P[r] for r in LADDER}; y = ex.y.to_numpy(); print(f"fits done in {time.time()-T0:.0f}s")
rows = []
with stage("bootstrap", 1500):
    for r in LADDER:
        row = {"rung": r}
        for m in ["accuracy", "balanced_acc", "f1_neg", "auc"]:
            pt, lo, hi = bootstrap(y, P[r], lambda a, b, m=m: scores(a, b)[m], n=BOOT); row[m] = pt; row[m + "_lo"] = lo; row[m + "_hi"] = hi
        rows.append(row)
E = pd.DataFrame(rows).set_index("rung"); display(E.round(3)); E.to_csv(rep.dir / "exam_scores.csv")
maj = max(y.mean(), 1 - y.mean()); best = E.accuracy.drop("Always positive").idxmax(); second = E.accuracy.drop(["Always positive", best]).idxmax()
fig, ax = plt.subplots(figsize=(11, .8 + .5 * len(E))); ax.axis("off")
cells = [[r] + [f"{E.loc[r, m]*100:.1f} ({E.loc[r, m+'_lo']*100:.1f} to {E.loc[r, m+'_hi']*100:.1f})" for m in ["accuracy", "balanced_acc", "f1_neg", "auc"]] for r in LADDER]
tb = ax.table(cellText=cells, colLabels=["model", "accuracy %", "balanced accuracy %", "F1 on negatives %", "AUC %"], loc="center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.5)
tb.auto_set_column_width(range(5)); ax.set_title(f"Exam scores with 95% bootstrap ranges ({BOOT} redraws, {len(ex):,} reviews)")
rep.fig(fig, "exam_table", f"On the exam, '{best}' scores {E.accuracy[best]*100:.1f}% accuracy (range {E.accuracy_lo[best]*100:.1f} to {E.accuracy_hi[best]*100:.1f}) against {maj*100:.1f}% for always saying positive; its balanced accuracy is {E.balanced_acc[best]*100:.1f}%.", SEC["a"])
fig, axs = plt.subplots(1, 2, figsize=(11, 4)); yy = np.arange(len(LADDER))[::-1]
for ax, m, nm in [(axs[0], "accuracy", "Accuracy %"), (axs[1], "auc", "AUC %")]:
    ax.errorbar(E[m] * 100, yy, xerr=[np.clip((E[m] - E[m + "_lo"]) * 100, 0, None), np.clip((E[m + "_hi"] - E[m]) * 100, 0, None)], fmt="o", color=BLUE, capsize=3)
    ax.set_yticks(yy); ax.set_yticklabels(LADDER if m == "accuracy" else [""] * len(LADDER), fontsize=8); ax.set_xlabel(nm + " with 95% bootstrap range")
axs[0].axvline(maj * 100, color="k", ls="--", lw=1)
ov = E.accuracy_lo[best] <= E.accuracy_hi[second]
rep.fig(fig, "exam_ranges", f"The best model's accuracy range ({E.accuracy_lo[best]*100:.1f} to {E.accuracy_hi[best]*100:.1f}) {'overlaps' if ov else 'does not overlap'} the range of '{second}' ({E.accuracy_lo[second]*100:.1f} to {E.accuracy_hi[second]*100:.1f}), so {'I cannot call one clearly better on accuracy' if ov else 'the best one is clearly ahead on accuracy'}.", SEC["a"])
rep.result("EXAM best model", best); rep.result("EXAM accuracy %", round(E.accuracy[best] * 100, 2)); rep.result("EXAM majority baseline %", round(maj * 100, 2)); rep.result("EXAM AUC best", round(E.auc.drop("Always positive").max(), 4))
rep.result("EXAM LR tf-idf accuracy %", round(E.accuracy["Logistic regression (tf-idf)"] * 100, 2)); rep.result("EXAM LR tf-idf AUC", round(E.auc["Logistic regression (tf-idf)"], 4)); rep.result("EXAM rows", len(ex))

# %%
cvf = rep.dir / "ladder_cv.csv"
if cvf.exists():
    C = pd.read_csv(cvf, index_col=0).reindex(LADDER); fig, ax = plt.subplots(figsize=(9.5, 4)); x = np.arange(len(LADDER)); w = .38
    ax.bar(x - w / 2, C.auc_mean * 100, w, yerr=np.clip(C.auc_std * 100, 0, None), color=GREY, label="dev, 3-fold CV by user", capsize=2); ax.bar(x + w / 2, E.auc * 100, w, color=BLUE, label="exam")
    ax.set_xticks(x); ax.set_xticklabels([r.replace(" (", "\n(").replace("Logistic regression", "Logistic\nregression").replace("Boosted trees", "Boosted\ntrees") for r in LADDER], fontsize=7); ax.set_ylim(40, 100); ax.set_ylabel("AUC %"); ax.legend(); ax.set_title("Dev cross-validation versus the exam")
    dl = (C.auc_mean - E.auc).drop(["Always positive"]) * 100; wd, gd = dl["Logistic regression (tf-idf)"], dl["Boosted trees (hand features)"]
    word_rungs = ["Naive Bayes (tf-idf)", "Logistic regression (tf-idf)", "Logistic regression (characters)"]
    up = lambda v: f"{abs(v):.1f} points {'higher' if v < 0 else 'lower'}"
    rep.fig(fig, "cv_vs_exam", f"Exam AUC compared with dev cross-validation. Dev score minus exam score (positive means the exam scored lower): the three word models average {dl[word_rungs].mean():+.1f} points and boosted trees on hand features {gd:+.1f}, so the exam sits {up(dl[word_rungs].mean())} for the word models and {up(gd)} for the boosted trees. The largest drop from dev to exam is '{dl.idxmax()}' ({dl.max():+.1f} points).", SEC["a"])
    display(Markdown(f"**Expectation (word models lose more than boosted trees on hand features): {'confirmed' if dl[word_rungs].mean() > gd else 'not confirmed'}.** word models lose {dl[word_rungs].mean():.1f} AUC points on average, boosted trees {gd:.1f}."))
    rep.result("AUC drop dev CV to exam, word models (points)", round(float(dl[word_rungs].mean()), 2)); rep.result("AUC drop dev CV to exam, boosted trees (points)", round(float(gd), 2))
else: print("ladder_cv.csv from part 2 not found: skipped the CV-versus-exam figure")

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4)); cols = dict(zip(LADDER[1:], [GREY, GOLD, GREEN, BLUE, RED, "#7b5ea7"]))
for r in LADDER[1:]:
    f_, t_, _ = roc_curve(y, P[r]); axs[0].plot(f_, t_, color=cols[r], label=f"{r} ({E.auc[r]*100:.1f})")
    pr_, rc_, _ = precision_recall_curve(1 - y, 1 - P[r]); axs[1].plot(rc_, pr_, color=cols[r], label=f"{average_precision_score(1 - y, 1 - P[r])*100:.1f}")
axs[0].plot([0, 1], [0, 1], color="k", ls="--", lw=.8); axs[0].set_xlabel("false positive rate"); axs[0].set_ylabel("true positive rate"); axs[0].legend(fontsize=7); axs[0].set_title("ROC curves (AUC in brackets)")
axs[1].axhline(1 - y.mean(), color="k", ls="--", lw=.8); axs[1].set_xlabel("recall on negative reviews"); axs[1].set_ylabel("precision on negative reviews"); axs[1].legend(fontsize=7, title="average precision %"); axs[1].set_title("Finding the negative reviews")
lr_ap = average_precision_score(1 - y, 1 - P["Logistic regression (tf-idf)"])
rep.fig(fig, "roc_pr_curves", f"For negative reviews (only {(1-y.mean())*100:.1f}% of the exam), tf-idf logistic regression has average precision {lr_ap*100:.1f}% against {(1-y.mean())*100:.1f}% for random guessing.", SEC["a"])
p_lr_ex = P["Logistic regression (tf-idf)"]; pred05 = (p_lr_ex >= .5).astype(int); predT = (p_lr_ex >= T_STAR).astype(int)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, pr_, nm in [(axs[0], pred05, "cutoff 0.50"), (axs[1], predT, f"cutoff {T_STAR:.2f} (picked on dev)")]:
    cm = confusion_matrix(y, pr_, labels=[0, 1]); ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i, j]:,}\n{cm[i, j]/cm[i].sum()*100:.0f}%", ha="center", va="center", color="k" if cm[i, j] / cm[i].sum() < .6 else "w")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["said negative", "said positive"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["truly negative", "truly positive"]); ax.set_title(nm); ax.grid(False)
neg_rec05 = ((pred05 == 0) & (y == 0)).sum() / (y == 0).sum(); neg_recT = ((predT == 0) & (y == 0)).sum() / (y == 0).sum()
rep.fig(fig, "confusion_matrix", f"At cutoff 0.50 the model finds {neg_rec05*100:.0f}% of truly negative reviews; at the dev-picked cutoff {T_STAR:.2f} it finds {neg_recT*100:.0f}% but then calls {((predT==0)&(y==1)).sum()/(y==1).sum()*100:.1f}% of truly positive reviews negative (against {((pred05==0)&(y==1)).sum()/(y==1).sum()*100:.1f}% at 0.50).", SEC["a"])
sT = scores(y, p_lr_ex, T_STAR); s5 = scores(y, p_lr_ex, .5); rep.result("EXAM LR F1 negatives at 0.5 %", round(s5["f1_neg"] * 100, 2)); rep.result("EXAM LR F1 negatives at dev cutoff %", round(sT["f1_neg"] * 100, 2))

# %% [markdown]
# ## 2. Calibration of the positive probability
# I fit an isotonic curve on the dev out-of-fold probabilities from part 2 and apply it to the exam. If calibration drifted, the curve will not fix it.

# %%
key = f"ladder_{SMOKE}_{len(tune)}_{int(tune.id.sum()) % 10**8}"
res, oof, folds = cached(key, lambda: ladder_cv(tune))
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof["Logistic regression (tf-idf)"], tune.y.to_numpy()); p_iso = iso.predict(p_lr_ex)
mp0, ra0, n0, ece0 = reliability(y, p_lr_ex); mp1, ra1, n1, ece1 = reliability(y, p_iso)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9)); axs[0].plot([0, 1], [0, 1], color=GREY, ls="--"); axs[0].plot(mp0, ra0, marker="o", color=BLUE, label=f"raw (ECE {ece0*100:.1f})"); axs[0].plot(mp1, ra1, marker="s", color=GREEN, label=f"after isotonic (ECE {ece1*100:.1f})")
axs[0].set_xlabel("predicted probability of positive"); axs[0].set_ylabel("share actually positive"); axs[0].legend(fontsize=8); axs[0].set_title("Exam reliability curve")
axs[1].hist(p_lr_ex[y == 1], bins=30, alpha=.6, color=BLUE, label="truly positive"); axs[1].hist(p_lr_ex[y == 0], bins=30, alpha=.6, color=RED, label="truly negative"); axs[1].set_yscale("log"); axs[1].set_xlabel("predicted probability"); axs[1].legend(); axs[1].set_title("Scores by true class")
dev_ece = rep.res.get("dev ECE %", np.nan)
gp = (mp0 - ra0) * 100; wi = int(np.argmax(np.abs(gp)))
rep.fig(fig, "calibration_exam", f"Calibration error is {ece0*100:.2f} points on the exam (dev out-of-fold: {dev_ece:.2f}); isotonic recalibration {'lowers it to' if ece1 < ece0 else 'does not help:'} {ece1*100:.2f}. The biggest gap is in the bin where the model says {mp0[wi]*100:.0f}% positive and {ra0[wi]*100:.0f}% are ({'too confident' if gp[wi] > 0 else 'too cautious'} by {abs(gp[wi]):.0f} points, {int(n0[wi]):,} reviews); the top bins are off by {abs(gp[-3:].mean()):.1f} points on average.", SEC["b"])
rep.result("EXAM ECE raw %", round(ece0 * 100, 2)); rep.result("EXAM ECE isotonic %", round(ece1 * 100, 2))

# %% [markdown]
# ## 3. Where does it work, where does it fail?

# %%
ex = ex.assign(p=p_lr_ex, ok=(pred05 == y), n_words=ex.text.str.split().str.len().clip(lower=1)); okc = ex.ok.mean()
def rate(g, minn=30):
    t = g.ok.agg(["mean", "size"]); t["se"] = np.sqrt(t["mean"] * (1 - t["mean"]) / t["size"].clip(lower=1)); small = t["size"] < minn
    if small.any(): print(f"skipped {int(small.sum())} group(s) with fewer than {minn} reviews")
    return t[~small]
edges = np.unique(np.quantile(dev.text.str.split().str.len().clip(lower=1), [0, .2, .4, .6, .8, 1])); edges[0], edges[-1] = 0, np.inf
ex["lenb"] = pd.cut(ex.n_words, edges); R = rate(ex.groupby("lenb", observed=True)); posr = ex.groupby("lenb", observed=True).y.mean().reindex(R.index)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(range(len(R)), R["mean"] * 100, yerr=np.clip(1.96 * R.se * 100, 0, None), color=BLUE, capsize=3); ax.scatter(range(len(R)), np.maximum(posr, 1 - posr) * 100, color="k", marker="_", s=400, label="always-majority baseline", zorder=3)
ax.set_xticks(range(len(R))); LBL = [f"{int(i.left)}+" if np.isinf(i.right) else f"{int(i.left)}-{int(i.right)}" for i in R.index]; ax.set_xticklabels(LBL); ax.set_ylim(min(R["mean"].min() * 100 - 10, 60), 100); ax.set_xlabel("review length in words (cut points from dev quintiles)"); ax.set_ylabel("accuracy %"); ax.legend(fontsize=8); ax.set_title("Exam accuracy by review length")
rep.fig(fig, "accuracy_by_length", f"Accuracy is {R['mean'].iloc[0]*100:.1f}% for the shortest reviews and {R['mean'].iloc[-1]*100:.1f}% for the longest (overall {okc*100:.1f}%); the best group is {LBL[int(np.argmax(R['mean'].to_numpy()))]} words at {R['mean'].max()*100:.1f}%.", SEC["c"])
ex["act"] = pd.cut(ex.groupby("user").user.transform("size"), [0, 1, 4, 10**9], labels=["1 review", "2-4", "5+"]); R2 = rate(ex.groupby("act", observed=True))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8)); axs[0].bar(R2.index.astype(str), R2["mean"] * 100, yerr=np.clip(1.96 * R2.se * 100, 0, None), color=GREEN, capsize=3); axs[0].set_ylim(60, 100); axs[0].set_xlabel("reviews this user wrote in the exam year"); axs[0].set_ylabel("accuracy %"); axs[0].set_title("By user activity")
ex["qtr"] = ex.date.dt.to_period("Q").astype(str); R3 = rate(ex.groupby("qtr")); axs[1].plot(R3.index, R3["mean"] * 100, marker="o", color=BLUE); axs[1].tick_params(axis="x", rotation=30); axs[1].set_ylabel("accuracy %"); axs[1].set_title("By quarter of the exam year")
rep.fig(fig, "accuracy_by_user_and_quarter", f"Accuracy ranges from {R2['mean'].min()*100:.1f}% to {R2['mean'].max()*100:.1f}% across user-activity groups and from {R3['mean'].min()*100:.1f}% to {R3['mean'].max()*100:.1f}% across quarters (about {1.96*R3.se.mean()*100:.1f} points of noise per quarter).", SEC["c"])
st = ex.groupby("score").agg(err=("ok", lambda x: 1 - x.mean()), n=("ok", "size")).reindex([1, 2, 4, 5]).fillna(0)
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.bar(st.index.astype(str), st.err * 100, color=[RED, RED, BLUE, BLUE])
for i, (e, n) in enumerate(zip(st.err, st.n)): ax.text(i, e * 100, f"n={n:,}", ha="center", va="bottom", fontsize=8)
ax.set_xlabel("true stars"); ax.set_ylabel("share the model gets wrong %"); ax.set_title("Mistakes by star rating")
rep.fig(fig, "error_by_star", f"Error rate is {st.err.loc[1]*100:.1f}% at 1 star, {st.err.loc[2]*100:.1f}% at 2, {st.err.loc[4]*100:.1f}% at 4 and {st.err.loc[5]*100:.1f}% at 5: the near-neutral ratings (2 and 4) are {'harder' if (st.err.loc[2]+st.err.loc[4]) > (st.err.loc[1]+st.err.loc[5]) else 'no harder'} than the extremes.", SEC["c"])

# %% [markdown]
# ## 4. Reading the mistakes
# Numbers say how often the model is wrong. Reading says why. Below are the most confident wrong calls, with the stars and the model's probability.

# %%
def tags(t):
    low = t.lower(); out = []
    if any(w in low for w in ["but ", "however", "although"]): out.append("mixed")
    if any(p in low for p in ["not buy", "never buy", "do not recommend", "don't recommend", "waste of", "not worth", "never again", "would not", "wouldn't"]): out.append("flip phrase")
    if len(t.split()) < 20: out.append("short")
    if sum(c.isupper() for c in t) / max(sum(c.isalpha() for c in t), 1) > .3: out.append("shouting")
    return ", ".join(out) or "none of my tags"
def snippets(df, name, title, take, note):
    d = df.head(take); fig, ax = plt.subplots(figsize=(12, .55 + .78 * len(d))); ax.axis("off"); yv = 1.0
    for _, r in d.iterrows():
        ax.text(0, yv, f"{int(r.score)} stars | p(positive) {r.p:.2f}", fontsize=8, fontweight="bold", va="top", color=RED if r.score <= 2 else BLUE); ax.text(0, yv - .045, "tags: " + tags(r.text), fontsize=7, va="top", color=GREY)
        ax.text(.2, yv, "\n".join(textwrap.wrap(r.text, 135)[:3]), fontsize=8, va="top"); yv -= 1 / (len(d) + .3)
    ax.set_title(title, loc="left", fontsize=10); ax.set_xlim(0, 1); ax.set_ylim(0, 1.04); return fig
fn = ex[(ex.y == 1) & (ex.p < .5)].sort_values("p"); fp = ex[(ex.y == 0) & (ex.p >= .5)].sort_values("p", ascending=False)
fig = snippets(fn, "fn", "Positive reviews the model called negative (most confident first)", 8, "")
tg_fn = pd.Series([tags(t) for t in fn.text.head(30)]).str.contains("mixed|flip").mean() if len(fn) else np.nan
rep.fig(fig, "error_snippets_false_negative", f"{len(fn):,} positive exam reviews were called negative; of the 30 most confident, {tg_fn*100:.0f}% carry a 'mixed' (but, however) or 'flip phrase' tag. Real snippets are shown with stars and probability.", SEC["d"])
fig = snippets(fp, "fp", "Negative reviews the model called positive (most confident first)", 8, "")
tg_fp = pd.Series([tags(t) for t in fp.text.head(30)]).str.contains("mixed|flip").mean() if len(fp) else np.nan
rep.fig(fig, "error_snippets_false_positive", f"{len(fp):,} negative exam reviews were called positive; of the 30 most confident, {tg_fp*100:.0f}% carry a 'mixed' or 'flip phrase' tag, and {(fp.head(30).score==2).mean()*100:.0f}% are 2-star reviews.", SEC["d"])
low = ex.text.str.lower(); Fx = F_ex.set_index(ex.index)
flags = {"has but/however": Fx.has_but > 0, "has a flip phrase (would not buy...)": Fx.flip_phrases > 0, "short (under 20 words)": ex.n_words < 20, "long (over 150 words)": ex.n_words > 150,
         "shouting (caps over 30%)": Fx.caps_share > .3, "3+ exclamation marks": Fx.exclaim >= 3, "praise word in a 1-2 star review": (Fx.pos_words > 0) & (ex.y == 0), "complaint word in a 4-5 star review": (Fx.neg_words > 0) & (ex.y == 1)}
fr = pd.DataFrame({k: {"n": int(m.sum()), "error": 1 - ex.ok[m].mean() if m.sum() >= 30 else np.nan} for k, m in flags.items()}).T.dropna(); err0 = 1 - okc
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.barh(fr.index[::-1], fr.error[::-1] * 100, color=[RED if e > err0 else GREEN for e in fr.error[::-1]]); ax.axvline(err0 * 100, color="k", ls="--", lw=1)
for i, (e, n) in enumerate(zip(fr.error[::-1], fr.n[::-1])): ax.text(e * 100, i, f"  n={int(n):,}", va="center", fontsize=8)
ax.set_xlabel("error rate %  (dashed = all exam reviews)"); ax.set_title("Which kinds of review fool the model?")
worst = fr.error.idxmax(); rep.fig(fig, "error_rate_by_flag", f"Error rate is {err0*100:.1f}% overall and highest for '{worst}' ({fr.error.max()*100:.1f}%, {int(fr.n[worst]):,} reviews); lowest for '{fr.error.idxmin()}' ({fr.error.min()*100:.1f}%).", SEC["d"])
tri = T.exam[T.exam.score == 3]
if len(tri) >= 30:
    p3 = p_lr(vm_lr, tri.text); allp = pd.DataFrame({"stars": list(ex.score) + [3] * len(tri), "p": list(p_lr_ex) + list(p3)})
    fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.boxplot([allp.p[allp.stars == s] for s in [1, 2, 3, 4, 5]], showfliers=False); ax.set_xticklabels(["1", "2", "3 (never trained on)", "4", "5"]); ax.set_ylabel("predicted probability of positive"); ax.set_xlabel("true stars"); ax.set_title("The middle rating that was left out")
    rep.fig(fig, "three_star_scores", f"The {len(tri):,} three-star exam reviews, never used in training, get a median probability of {np.median(p3):.2f} (1-star median {allp.p[allp.stars==1].median():.2f}, 5-star median {allp.p[allp.stars==5].median():.2f}): the model {'places them between the extremes' if allp.p[allp.stars==1].median() < np.median(p3) < allp.p[allp.stars==5].median() else 'does not place them between the extremes'}.", SEC["d"])
else: print("fewer than 30 three-star reviews in the exam: skipped")

# %% [markdown]
# ## 5. What did the models learn? Two views.
# **View 1, words:** the weights of the logistic regression. **View 2, features:** permutation importance and SHAP on the boosted trees. Where the two views point to the same features, I trust the story more.

# %%
v, m = vm_lr; names = np.array(v.get_feature_names_out()); w = m.coef_.ravel(); o = np.argsort(w); show = np.r_[o[:20], o[-20:]]
fig, ax = plt.subplots(figsize=(7.5, 8)); ax.barh(names[show], w[show], color=[RED] * 20 + [BLUE] * 20); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("weight (right = pushes toward positive)"); ax.set_title("Logistic regression: strongest words and pairs")
neg_pairs = [n for n in names[o[:40]] if " " in n][:3]
rep.fig(fig, "lr_top_weights", f"Strongest negative terms: {', '.join(names[o[:4]])}; strongest positive: {', '.join(names[o[::-1][:4]])}; word pairs such as {', '.join(repr(n) for n in neg_pairs) if neg_pairs else 'none'} appear among the negatives.", SEC["e"])
rr = np.random.default_rng(SEED); si = rr.choice(len(ex), min(2000, len(ex)), replace=False); Xs = F_ex.iloc[si]; ys_ = y[si]
import shap
with stage("shap", 900):
    ex_ = shap.TreeExplainer(gbm[0]); sv = ex_.shap_values(Xs[gbm[1]])
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
msh = pd.Series(np.abs(sv).mean(0), index=gbm[1]).sort_values(ascending=False)
plt.figure(figsize=(8, 6)); shap.summary_plot(sv, Xs[gbm[1]], show=False, max_display=15); fig = plt.gcf(); fig.suptitle("SHAP: which hand-made features move the prediction?", y=1.0)
rep.fig(fig, "shap_summary", f"Top features by average SHAP size: {', '.join(msh.index[:3])}; the first alone averages {msh.iloc[0]:.2f} (log-odds), {msh.iloc[0]/msh.iloc[1]:.1f} times the second.", SEC["e"])
sub = Xs.iloc[:min(len(Xs), 8000)]; yb = ys_[:len(sub)]; base_auc = roc_auc_score(yb, p_gbm(gbm, sub)); pi = {}
for c in gbm[1]:
    d_ = []
    for k in range(3): Z = sub.copy(); Z[c] = rr.permutation(Z[c].to_numpy()); d_.append(base_auc - roc_auc_score(yb, p_gbm(gbm, Z)))
    pi[c] = np.mean(d_)
pi = pd.Series(pi).sort_values(ascending=False); top = pi.head(15)[::-1]
fig, ax = plt.subplots(figsize=(7, 5)); ax.barh(top.index, np.clip(top.values, 0, None) * 100, color=GOLD); ax.set_xlabel("AUC points lost when the feature is shuffled"); ax.set_title("Permutation importance (boosted trees, exam sample)")
rep.fig(fig, "permutation_importance", f"Shuffling '{pi.index[0]}' costs {pi.iloc[0]*100:.1f} AUC points, '{pi.index[1]}' {pi.iloc[1]*100:.1f}; {int((pi<=0.0005).sum())} of {len(pi)} features cost under 0.05 points.", SEC["e"])
rho = stats.spearmanr(msh.reindex(pi.index), pi)[0]
fig, ax = plt.subplots(figsize=(6, 4.6)); ax.scatter(msh.reindex(pi.index), pi * 100, color=BLUE)
for c in list(pi.index[:3]): ax.annotate(c, (msh[c], pi[c] * 100), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("average |SHAP|"); ax.set_ylabel("permutation importance (AUC points)"); ax.set_title("Do the two methods agree?")
same_top = len(set(pi.index[:3]) & set(msh.index[:3]))
rep.fig(fig, "importance_agreement", f"Rank correlation between SHAP size and permutation importance is {rho:+.2f}; {same_top} of the top 3 features are the same in both methods ({', '.join(pi.index[:3])} versus {', '.join(msh.index[:3])}).", SEC["e"])
rep.result("importance rank correlation SHAP vs permutation", round(float(rho), 3)); rep.result("top feature by SHAP", msh.index[0]); rep.result("top feature by permutation", pi.index[0])
f2 = list(msh.index[:2]); fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, c in zip(axs, f2):
    ax.scatter(Xs[c], sv[:, list(gbm[1]).index(c)], s=6, alpha=.35, color=BLUE); ax.axhline(0, color="k", lw=.8); ax.set_xlabel(c); ax.set_ylabel("SHAP value (log-odds)"); ax.set_title(f"SHAP dependence: {c}")
rhos = [stats.spearmanr(Xs[c], sv[:, list(gbm[1]).index(c)])[0] for c in f2]
rep.fig(fig, "shap_dependence", f"For '{f2[0]}' the SHAP value and the feature move together with rank correlation {rhos[0]:+.2f}; for '{f2[1]}' it is {rhos[1]:+.2f}, so {'both effects are mostly one-directional' if min(abs(r) for r in rhos) > .5 else 'at least one effect bends or varies by review'}.", SEC["e"])
top3 = list(msh.index[:3]); fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.6)); Xp = Xs[gbm[1]].iloc[:1000]; amp = []
for ax, c in zip(axs, top3):
    grid = np.unique(np.percentile(Xs[c], np.linspace(5, 95, 15))); curve = pdp(lambda Z: gbm[0].predict_proba(Z)[:, 1], Xp, c, grid); amp.append(curve.max() - curve.min())
    ax.plot(grid, curve, marker="o", color=GREEN); ax.set_xlabel(c); ax.set_ylabel("average P(positive)"); ax.set_title(f"Partial dependence:\n{c}", fontsize=10)
rep.fig(fig, "partial_dependence", f"Moving '{top3[0]}' across its 5th to 95th percentile shifts the average positive probability by {amp[0]*100:.1f} points; for '{top3[1]}' {amp[1]*100:.1f}; for '{top3[2]}' {amp[2]*100:.1f}.", SEC["e"])

# %% [markdown]
# ## 6. Task B exam: does text help predict the helpful share?
# Train on dev reviews with 5 or more voters, score a held-out fifth of the users (picked by a fixed hash of the user id, all years). Reviews from the last 12 months rarely have 5 voters yet, so the last-12-months exam used for Task A would be tiny here. Users in this exam never appear in training.

# %%
hd, he = T.hv_dev.copy(), T.hv_exam.copy(); print(f"Task B: dev {len(hd):,} rows, exam {len(he):,} rows")
if len(hd) >= 100 and len(he) >= 50:
    def prep(h):
        F = hand_features(h.text); F["age_days"] = h.age_days.to_numpy(); F["stars"] = h.score.to_numpy(); return F
    Fd, Fe = prep(hd), prep(he); yd, ye = hd.helpful_share.to_numpy(), he.helpful_share.to_numpy()
    def gb(cols): return lgb.LGBMRegressor(n_estimators=150, num_leaves=7, learning_rate=.05, min_child_samples=25, subsample=.8, subsample_freq=1, random_state=SEED, n_jobs=2, verbose=-1).fit(Fd[cols], yd).predict(Fe[cols])
    def rt():
        v = tfidf(max_features=20000, ngram=(1, 2)); Xa, Xb = v.fit_transform(hd.text), v.transform(he.text); Z = np.log1p(Fd[["age_days", "n_words"]].to_numpy()); Zb = np.log1p(Fe[["age_days", "n_words"]].to_numpy()); mu, sg = Z.mean(0), Z.std(0) + 1e-9
        return Ridge(alpha=3.0).fit(sparse.hstack([Xa, (Z - mu) / sg]).tocsr(), yd).predict(sparse.hstack([Xb, (Zb - mu) / sg]).tocsr())
    PB = {"always the dev average": np.full(len(he), yd.mean()), "age + length": gb(["age_days", "n_words"]), "all hand features + age + stars": gb(FEATS + ["age_days", "stars"]), "text + age + length": rt()}
    rows = []
    for k, p in PB.items():
        pt, lo_, hi_ = bootstrap(ye, p, lambda a, b: r2_score(a, b), n=BOOT) if len(set(ye)) > 1 else (np.nan,) * 3; rows.append({"model": k, "r2": pt, "lo": lo_, "hi": hi_, "rho": stats.spearmanr(ye, p)[0] if np.std(p) > 0 else 0.0})
    B = pd.DataFrame(rows).set_index("model"); display(B.round(3)); yb = np.arange(len(B))[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6)); ax.errorbar(B.r2 * 100, yb, xerr=[np.clip((B.r2 - B.lo) * 100, 0, None), np.clip((B.hi - B.r2) * 100, 0, None)], fmt="o", color=BLUE, capsize=3); ax.axvline(0, color="k", lw=.8)
    ax.set_yticks(yb); ax.set_yticklabels(B.index, fontsize=8); ax.set_xlabel("R2 % on the exam, with 95% bootstrap range"); ax.set_title("Task B exam")
    bt = B.r2.drop("always the dev average").idxmax(); al = B.r2["age + length"]
    rep.fig(fig, "helpfulness_exam", f"On {len(he):,} exam reviews, '{bt}' explains {B.r2[bt]*100:.1f}% of the spread (range {B.lo[bt]*100:.1f} to {B.hi[bt]*100:.1f}); 'age + length' explains {al*100:.1f}%, so text {'adds a measurable amount on top of' if B.lo[bt] > B.hi['age + length'] else 'does not clearly add to'} age and length.", SEC["f"])
    rep.result("Task B EXAM best model", bt); rep.result("Task B EXAM best R2 %", round(B.r2[bt] * 100, 2)); rep.result("Task B EXAM rows", len(he))
    pbest = PB[bt]; q = pd.qcut(pd.Series(pbest).rank(method="first"), 8, labels=False); gq = pd.DataFrame({"p": pbest, "y": ye, "q": q}).groupby("q").mean()
    fig, ax = plt.subplots(figsize=(5.8, 4.2)); ax.plot([gq.p.min(), gq.p.max()], [gq.p.min(), gq.p.max()], color=GREY, ls="--"); ax.plot(gq.p, gq.y, marker="o", color=BLUE); ax.set_xlabel("predicted helpful share (8 equal groups)"); ax.set_ylabel("actual helpful share"); ax.set_title(f"Task B: {bt}")
    rep.fig(fig, "helpfulness_pred_vs_actual", f"Across 8 groups of exam reviews the predicted helpful share runs from {gq.p.min():.2f} to {gq.p.max():.2f} while the actual share runs from {gq.y.min():.2f} to {gq.y.max():.2f}; rank correlation {B.rho[bt]:+.2f}.", SEC["f"])
else: print("Task B exam too small on this table: skipped")

# %% [markdown]
# ## 7. Summary table

# %%
R_ = rep.res; lines = [("Task A exam rows", f"{len(ex):,}"), ("always-positive accuracy", f"{maj*100:.1f}%"), ("best model", best), ("best model exam accuracy", f"{E.accuracy[best]*100:.1f}% ({E.accuracy_lo[best]*100:.1f} to {E.accuracy_hi[best]*100:.1f})"),
         ("best model exam balanced accuracy", f"{E.balanced_acc[best]*100:.1f}%"), ("exam AUC, tf-idf logistic regression", f"{E.auc['Logistic regression (tf-idf)']*100:.1f}%"), ("calibration error (raw / isotonic)", f"{ece0*100:.2f} / {ece1*100:.2f}"),
         ("importance methods agree (rank correlation)", f"{rho:+.2f}"), ("Task B best exam R2", f"{R_.get('Task B EXAM best R2 %', 'n/a')}%"), ("dev AUC: random split with copies vs lowest cut", f"{R_.get('AUC random split with copies', np.nan)*100:.1f}% vs {R_.get('AUC lowest-scoring split', np.nan)*100:.1f}%")]
fig, ax = plt.subplots(figsize=(11, .6 + .42 * len(lines))); ax.axis("off")
for i, (a_, b_) in enumerate(lines): ax.text(0, 1 - i / len(lines), a_, va="top", fontweight="bold"); ax.text(.62, 1 - i / len(lines), b_, va="top")
ax.set_title("What to remember", loc="left")
rep.fig(fig, "final_summary", f"Exam accuracy {E.accuracy[best]*100:.1f}% against a {maj*100:.1f}% baseline, exam AUC {E.auc.drop('Always positive').max()*100:.1f}% at best, and keeping repeat copies in the split overstated dev AUC by {(R_.get('AUC random split with copies', np.nan) - R_.get('AUC lowest-scoring split', np.nan))*100:.1f} points against the lowest-scoring cut.", SEC["g"])
print(f"figures: {rep.count()} | notebook seconds {time.time()-T0:.0f}")
