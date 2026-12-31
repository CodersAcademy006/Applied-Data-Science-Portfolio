# %% [markdown]
# # Census-Income (KDD), part 2: the simplicity ladder, five encodings, and what dropping sex and race really does
#
# Part 1 mapped the data. Now the models. Three questions steer this part:
#
# 1. **How much model do we need?** The ladder starts with "nobody earns above 50k", climbs through one rule, a hand-made points rule, logistic regression, small decision trees, and ends with boosted trees. Every rung is scored on the same folds, so the price of simplicity is a number.
# 2. **How should columns with dozens of answers be encoded?** Seven columns have 20 or more different answers (industry, occupation, previous state, household detail, three birth countries). Five encodings are compared, all fitted inside each fold.
# 3. **Does removing the sex and race columns remove their effect?** Two models are trained, one with and one without `sex`, `race` and `hispanic_origin`. Then a third kind of model tries to guess sex and race from the remaining columns. If it succeeds, the information is still in the data.
#
# **Honest validation.** All numbers here come from the official **training** file only. Folds keep identical-answer twins together (see part 1). The official test file is untouched until part 3.
#
# **Words used here**
# * **AUC**: the chance that a randomly chosen high earner gets a higher score than a randomly chosen other person. 0.5 is a coin flip, 1.0 is perfect.
# * **Average precision (AP)**: how pure the top of the ranked list is, averaged over all depths. With only about 6% high earners, AP is much lower than AUC and more demanding.
# * **Weighted score**: the same score where each person counts as many people as their instance weight, so it describes the US population.
# * **Selection rate**: the share of people a model flags as high earners.
# * **TPR / FPR**: the share of true high earners who are flagged, and the share of everyone else who are flagged by mistake.
# * **Target encoding**: replace each answer by the (smoothed) share of high earners among people who gave it.

# %%
import sys, pathlib, warnings, time, hashlib, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import plot_tree
from reportkit import Report, stage
from data import SMOKE, load_raw, clean, SENSITIVE
from models import make, cv_oof, score, at_thr, best_thr, group_table, ALL, CAT, NUM, HIGH_CARD, ENCODINGS, SEED
from nbutil import paths, say, verdict, wilson, CFG, N_JOBS
pd.set_option("display.width", 170, "display.max_columns", 50)
sns.set_palette("deep")
proj, OUT, CACHE = paths(HERE)
rep = Report(OUT); cfg = rep.res
train = clean(load_raw("train"))
# development set: whole twin groups are sampled together; the same rows are used for every comparison below
gids = train.group.drop_duplicates().sample(frac=min(CFG["cv_frac"], 1.0), random_state=SEED)
dev = train[train.group.isin(gids)].reset_index(drop=True)
tune = dev[dev.group.isin(dev.group.drop_duplicates().sample(frac=min(CFG["tune_frac"] / CFG["cv_frac"], 1.0), random_state=1))].reset_index(drop=True)
EXP_TREES = max(40, CFG["n_trees"] // 3); F = CFG["folds"]
SEC_A, SEC_B, SEC_C, SEC_D = "5. The simplicity ladder", "6. Encoding columns with many answers", "7. Experiments and tuning", "8. Dropping sex and race, and the proxies left behind"
print(f"development rows {len(dev):,} of {len(train):,}; tuning rows {len(tune):,}; trees in experiments {EXP_TREES}; folds {F}")
STAMP = hashlib.md5((open(PROJ / "src" / "models.py").read() + json.dumps(CFG)).encode()).hexdigest()[:8]
RUNS = {}
def run(name, factory, d=None, **kw):
    """cv_oof with a timer and a disk cache (key includes a hash of models.py and the sizes, so stale results cannot be reused)."""
    f = CACHE / f"{name}_{STAMP}.joblib"
    if f.exists() and d is None and not kw.get("feats"):
        RUNS[name] = joblib.load(f); return RUNS[name]
    t = time.perf_counter(); oof, folds = cv_oof(factory, dev if d is None else d, folds=F, **kw)
    RUNS[name] = (oof, folds, time.perf_counter() - t)
    if d is None and not kw.get("feats"): joblib.dump(RUNS[name], f)
    return RUNS[name]
base = dev.y.mean(); w_all = dev.weight.values / dev.weight.mean()
splits = list(StratifiedGroupKFold(F, shuffle=True, random_state=SEED).split(dev[ALL], dev.y, dev.group))    # same folds as cv_oof

def rule_run(name, s):
    """Score a rule that needs no training on the same folds as the models."""
    rows = []
    for k, (a, b) in enumerate(splits):
        rows.append({"fold": k, **score(dev.y.values[b], s[b]), **{f"w_{a_}": v for a_, v in score(dev.y.values[b], s[b], w_all[b]).items()}})
    RUNS[name] = (np.asarray(s, float), pd.DataFrame(rows), 0.0)

# %% [markdown]
# ## 5. The simplicity ladder
# Each rung adds a bit of freedom. The rules at the bottom use no training. **Why climb slowly:** a complicated model only earns its place if it beats a rule that a person could read aloud.

# %%
rule_run("nobody", np.zeros(len(dev)))
rule_run("one rule: worked all 52 weeks", dev.full_year.values.astype(float))
pts = (dev.full_year + (dev.edu_rank >= 12) + ((dev.has_gain + dev.has_div) > 0) + dev.age.between(35, 64) + (dev.major_occupation == "Executive admin and managerial")).values.astype(float)
rule_run("points rule (5 yes/no questions added)", pts)
with stage("ladder", 900):
    run("best single split (stump)", lambda: make("stump"))
    run("logistic regression", lambda: make("logit"))
    run("tree, depth 3", lambda: make("tree", depth=3))
    run("tree, depth 6", lambda: make("tree", depth=6))
    run("boosted trees, small", lambda: make("boosted", "native", n_trees=40, num_leaves=7, n_jobs=N_JOBS))
    run("boosted trees, full", lambda: make("boosted", "native", n_trees=EXP_TREES, n_jobs=N_JOBS))
ladder = ["nobody", "one rule: worked all 52 weeks", "best single split (stump)", "points rule (5 yes/no questions added)", "logistic regression", "tree, depth 3", "tree, depth 6", "boosted trees, small", "boosted trees, full"]
tab = pd.DataFrame({k: {"AUC": RUNS[k][1].auc.mean(), "AUC sd": RUNS[k][1].auc.std(), "AP": RUNS[k][1].ap.mean(), "AP sd": RUNS[k][1].ap.std(),
                        "weighted AUC": RUNS[k][1].w_auc.mean(), "weighted AP": RUNS[k][1].w_ap.mean(), "seconds": RUNS[k][2]} for k in ladder}).T
display(tab.round(4))

# %%
fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(len(ladder))
ax.barh(x - .2, tab.AUC, .4, xerr=tab["AUC sd"], color="#4c78a8", label="one vote each", capsize=2); ax.barh(x + .2, tab["weighted AUC"], .4, color="#f0a03c", label="weighted to the population")
ax.set_yticks(x); ax.set_yticklabels([l[:38] for l in ladder]); ax.invert_yaxis(); ax.set_xlim(.45, 1); ax.set_xlabel("AUC (3 grouped folds)"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2); ax.set_title("The ladder, rung by rung"); fig.tight_layout()      # legend sits under the axis, clear of the bars
gain_rule = tab.loc["points rule (5 yes/no questions added)", "AUC"]; gb_ = tab.loc["boosted trees, full", "AUC"]; lg = tab.loc["logistic regression", "AUC"]
rep.fig(fig, "ladder_auc", f"The coin-flip rung scores {tab.loc['nobody','AUC']:.3f}. One rule reaches {tab.loc['one rule: worked all 52 weeks','AUC']:.3f}, five added questions {gain_rule:.3f}, logistic regression {lg:.3f}, depth-3 tree {tab.loc['tree, depth 3','AUC']:.3f} and boosted trees {gb_:.3f}. The weighted bars sit within {100*(tab['weighted AUC']-tab.AUC).abs().max():.1f} AUC points of the one-vote bars. {'The hand-made points rule scores below the single 52-week rule, so those five extra questions did not help; the big jump comes with logistic regression.' if gain_rule < tab.loc['one rule: worked all 52 weeks','AUC'] else 'The points rule scores above the single 52-week rule.'}", SEC_A)
rep.result("ladder AUC: points rule", float(gain_rule)); rep.result("ladder AUC: logistic", float(lg)); rep.result("ladder AUC: boosted (dev)", float(gb_))

# %%
fig, ax = plt.subplots(figsize=(7.5, 5.2))
for k, c in [("one rule: worked all 52 weeks", "#9aa5b1"), ("points rule (5 yes/no questions added)", "#59a14f"), ("logistic regression", "#4c78a8"), ("tree, depth 3", "#f0a03c"), ("boosted trees, full", "#c0504d")]:
    pr, rc, _ = precision_recall_curve(dev.y, RUNS[k][0]); ax.plot(rc, pr, label=k[:30], color=c)
ax.axhline(base, ls="--", c="k", lw=1); ax.set_xlabel("recall (share of high earners found)"); ax.set_ylabel("precision (share of flagged who are high earners)"); ax.legend(frameon=False, fontsize=8); ax.set_title("Precision and recall along the ladder (out-of-fold)")
pb = at_thr(dev.y, RUNS["boosted trees, full"][0], best_thr(dev.y, RUNS["boosted trees, full"][0])); pl = at_thr(dev.y, RUNS["logistic regression"][0], best_thr(dev.y, RUNS["logistic regression"][0]))
rep.fig(fig, "ladder_precision_recall", f"At each model's best-F1 threshold boosted trees flag {100*pb['selected']:.1f}% of people with precision {100*pb['ppv']:.0f}% and recall {100*pb['tpr']:.0f}%; logistic regression gets precision {100*pl['ppv']:.0f}% and recall {100*pl['tpr']:.0f}%. The dashed line is the {100*base:.1f}% base rate.", SEC_A)

# %% [markdown]
# **An explainable tree.** A depth-3 tree has at most 8 leaves, so its whole logic fits on one page. Each box shows the question, the share of people who reach it, and the share of high earners among them.

# %%
tree_pipe = make("tree", depth=3).fit(dev[ALL], dev.y)
names = [n.split("__", 1)[-1] for n in tree_pipe[:-1].get_feature_names_out()]
tr_ = tree_pipe[-1]
fig, ax = plt.subplots(figsize=(17, 7)); plot_tree(tr_, feature_names=names, class_names=["50k or less", "above 50k"], filled=True, proportion=True, impurity=False, fontsize=8, ax=ax, rounded=True, precision=2)
root = names[tr_.tree_.feature[0]]; thr0 = tr_.tree_.threshold[0]; leaves = tr_.get_n_leaves()
pur = tr_.predict_proba(tree_pipe[:-1].transform(dev[ALL]))[:, 1]; top_leaf = pd.Series(pur).value_counts().index.max()
rep.fig(fig, "explainable_tree", f"The first question is '{root} <= {thr0:.1f}'. With only {leaves} leaves the tree reaches AUC {tab.loc['tree, depth 3','AUC']:.3f}, against {gb_:.3f} for boosted trees. The highest-probability leaf has {100*top_leaf:.0f}% high earners and the base rate is {100*base:.1f}%.", SEC_A)
rep.result("depth-3 tree root question", f"{root} <= {thr0:.1f}")

# %%
from sklearn.tree import DecisionTreeClassifier
depths = [1, 2, 3, 4, 6, 8, 12]; dc = []
Xt = make("tree").named_steps["e"].fit(dev[ALL], dev.y).transform(dev[ALL]).tocsr()    # one-hot encoding reads only the answers, never the label, so it is encoded once for speed
with stage("depth curve", 600):
    for d_ in depths:
        sc, lv = [], []
        for a_, b_ in splits:
            m = DecisionTreeClassifier(max_depth=d_, min_samples_leaf=30, random_state=SEED).fit(Xt[a_], dev.y.values[a_])
            sc.append(roc_auc_score(dev.y.values[b_], m.predict_proba(Xt[b_])[:, 1])); lv.append(m.get_n_leaves())
        dc.append((d_, np.mean(sc), np.std(sc), int(np.mean(lv))))
dc = pd.DataFrame(dc, columns=["depth", "auc", "sd", "leaves"])
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.errorbar(dc.depth, dc.auc, yerr=dc.sd, marker="o", capsize=3); ax.set_xlabel("maximum tree depth"); ax.set_ylabel("AUC (3 grouped folds)"); ax.set_title("How deep should a single tree go?")
bd = dc.loc[dc.auc.idxmax()]
rep.fig(fig, "tree_depth_curve", f"Validation AUC climbs from {dc.auc.iloc[0]:.3f} at depth 1 to a best of {bd.auc:.3f} at depth {int(bd.depth)} ({int(bd.leaves)} leaves) and ends at {dc.auc.iloc[-1]:.3f} at depth {int(dc.depth.iloc[-1])}. Depth 3 already holds {100*(dc.auc[dc.depth==3].iloc[0]-.5)/(bd.auc-.5):.0f}% of the best tree's lift over a coin flip.", SEC_A)

# %%
cx = {"nobody": 1, "one rule: worked all 52 weeks": 2, "best single split (stump)": 2, "points rule (5 yes/no questions added)": 6, "logistic regression": int((make("logit").fit(dev[ALL], dev.y)[-1].coef_ != 0).sum()),
      "tree, depth 3": 8, "tree, depth 6": int(dc.leaves[dc.depth == 6].iloc[0]), "boosted trees, small": 40 * 7, "boosted trees, full": EXP_TREES * 31}
fig, ax = plt.subplots(figsize=(8, 4.6)); ax.scatter([cx[k] for k in ladder], tab.AUC, s=60, color="#4c78a8")
for k in ladder:     # labels that would sit on a neighbouring point go to the left of their own point
    left = k in ("points rule (5 yes/no questions added)", "boosted trees, small")
    up = k in ("logistic regression", "one rule: worked all 52 weeks", "points rule (5 yes/no questions added)", "boosted trees, small")
    ax.annotate(k, (cx[k], tab.AUC[k]), fontsize=7, xytext=(-5 if left else 6, 5 if up else -10), textcoords="offset points", ha="right" if left else "left")
ax.margins(x=.5)
ax.set_xscale("log"); ax.set_xlabel("size of the model (leaves or weights, log scale)"); ax.set_ylabel("AUC"); ax.set_title("Accuracy bought per unit of model size")
step = tab.AUC.diff().dropna(); big = step.idxmax()
rep.fig(fig, "complexity_vs_auc", f"The biggest single step up the ladder is to '{big}' ({step.max():+.3f} AUC). The last rung uses about {cx['boosted trees, full']/cx['tree, depth 3']:.0f} times as many leaves as the depth-3 tree for {gb_ - tab.loc['tree, depth 3','AUC']:+.3f} AUC.", SEC_A)

# %%
oofb = RUNS["boosted trees, full"][0]; thr_grid = np.linspace(0.02, 0.9, 60); cur = pd.DataFrame([at_thr(dev.y, oofb, t) for t in thr_grid]); cur["thr"] = thr_grid
tb = best_thr(dev.y, oofb)
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.plot(cur.thr, cur.ppv, label="precision"); ax.plot(cur.thr, cur.tpr, label="recall"); ax.plot(cur.thr, cur.f1, label="F1", lw=2.2); ax.plot(cur.thr, cur.selected, label="share flagged", ls=":")
ax.axvline(tb, c="k", ls="--", lw=1); ax.set_xlabel("score threshold"); ax.legend(frameon=False); ax.set_title("Choosing a threshold on out-of-fold scores")
rb = at_thr(dev.y, oofb, tb)
rep.fig(fig, "threshold_tradeoff", f"The best F1 ({100*rb['f1']:.0f}%) is at threshold {tb:.2f}, flagging {100*rb['selected']:.1f}% of people with precision {100*rb['ppv']:.0f}% and recall {100*rb['tpr']:.0f}%. A higher threshold gives purer lists and misses more high earners.", SEC_A)
rep.result("threshold (dev, best F1, boosted)", tb)

# %% [markdown]
# ## 6. Encoding columns with many answers
# Boosted trees need numbers. The five encodings differ in what they tell the model about an answer:
# * **native**: LightGBM groups answers itself (it is allowed to say "answers A, C and F go left").
# * **ordinal**: an arbitrary whole number per answer, alphabetical. The model sees an order that means nothing.
# * **one-hot**: one yes/no column per answer (rare answers share a column).
# * **target**: each answer becomes its smoothed share of high earners, computed without peeking at the row's own label.
# * **frequency**: each answer becomes how common it is.
# Everything else (the model settings, the folds, the trees) is identical.

# %%
with stage("encodings", 900):
    for e in ENCODINGS:
        run(f"enc_{e}", lambda e=e: make("boosted", e, n_trees=EXP_TREES, n_jobs=N_JOBS))
    run("enc_drop_highcard", lambda: make("boosted", "native", drop=HIGH_CARD, n_trees=EXP_TREES, n_jobs=N_JOBS))
et = pd.DataFrame({k.replace("enc_", ""): {"AUC": RUNS[k][1].auc.mean(), "sd": RUNS[k][1].auc.std(), "AP": RUNS[k][1].ap.mean(), "seconds": RUNS[k][2]} for k in [f"enc_{e}" for e in ENCODINGS] + ["enc_drop_highcard"]}).T
display(et.round(4))
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); cl = ["#4c78a8"] * 5 + ["#c0504d"]
ax[0].bar(et.index, et.AUC, yerr=et.sd, color=cl, capsize=3); ax[0].set_ylim(et.AUC.min() - .01, et.AUC.max() + .008); ax[0].set_ylabel("AUC"); ax[0].tick_params(axis="x", rotation=30); ax[0].set_title("Score by encoding (red: high-cardinality columns removed)")
ax[1].bar(et.index, et.seconds, color=cl); ax[1].set_ylabel("seconds for 3 folds"); ax[1].tick_params(axis="x", rotation=30); ax[1].set_title("Time by encoding")
bestenc = et.AUC[:5].idxmax(); spread = et.AUC[:5].max() - et.AUC[:5].min()
rep.fig(fig, "encoding_comparison", f"The best encoding is {bestenc} (AUC {et.AUC[bestenc]:.4f}) and the worst is {et.AUC[:5].idxmin()} ({et.AUC[:5].min():.4f}), a spread of {spread:.4f}. Removing the {len(HIGH_CARD)} high-cardinality columns gives {et.AUC['drop_highcard']:.4f}, so those columns add {et.AUC['native']-et.AUC['drop_highcard']:+.4f} AUC with native encoding. The fold-to-fold spread is about {et.sd[:5].mean():.4f}, so the gap between best and worst encoding is {'smaller than' if spread < et.sd[:5].mean() else 'larger than'} the noise and no encoding clearly wins.", SEC_B)
rep.result("best encoding", bestenc); rep.result("encoding spread (AUC)", float(spread))

# %%
fig, ax = plt.subplots(figsize=(8.5, 4)); ap = et.AP; ax.bar(et.index, ap, color=cl); ax.set_ylim(ap.min() - .01, ap.max() + .01); ax.set_ylabel("average precision"); ax.tick_params(axis="x", rotation=30); ax.set_title("Average precision by encoding")
rep.fig(fig, "encoding_average_precision", f"On average precision (the demanding score for rare high earners) the best encoding is {ap[:5].idxmax()} at {ap[:5].max():.3f} and the worst is {ap[:5].idxmin()} at {ap[:5].min():.3f}; with the high-cardinality columns removed it is {ap['drop_highcard']:.3f}.", SEC_B)

# %% [markdown]
# **A pitfall worth showing: target encoding that peeks.** If each answer's high-earner share is computed on all development rows, including the rows used for validation, the encoding carries the validation labels into the model. The next cell compares that leaky version with the proper one on the seven high-cardinality columns alone.

# %%
def te_leaky():
    d = dev.copy()
    for c in HIGH_CARD:
        d[c + "_te"] = d[c].fillna("?").map(d.assign(_c=d[c].fillna("?")).groupby("_c").y.mean())
    return d
dl = te_leaky(); fe = [c + "_te" for c in HIGH_CARD]
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline
leak_oof, leak_f = cv_oof(lambda: Pipeline([("m", LGBMClassifier(n_estimators=EXP_TREES, learning_rate=0.08, n_jobs=N_JOBS, verbose=-1, random_state=SEED))]), dl, folds=F, feats=fe)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder
okf = cv_oof(lambda: Pipeline([("e", ColumnTransformer([("c", TargetEncoder(), HIGH_CARD)])), ("m", LGBMClassifier(n_estimators=EXP_TREES, learning_rate=0.08, n_jobs=N_JOBS, verbose=-1, random_state=SEED))]), dev, folds=F, feats=HIGH_CARD)[1]
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.bar(["peeking (leaky)", "inside each fold (proper)"], [leak_f.auc.mean(), okf.auc.mean()], yerr=[leak_f.auc.std(), okf.auc.std()], color=["#c0504d", "#4c78a8"], capsize=3)
ax.set_ylim(min(leak_f.auc.mean(), okf.auc.mean()) - .02, max(leak_f.auc.mean(), okf.auc.mean()) + .02); ax.set_ylabel("AUC on the 7 high-cardinality columns alone"); ax.set_title("Target encoding with and without peeking")
dl_ = leak_f.auc.mean() - okf.auc.mean()
rep.fig(fig, "target_encoding_leak", f"Computing the encoding on all rows gives AUC {leak_f.auc.mean():.4f} against {okf.auc.mean():.4f} when it is computed inside each fold, an inflation of {dl_:+.4f}. The number is {'visible' if dl_ > 0.003 else 'small'} here because the seven columns have {int(dev[HIGH_CARD].nunique().min())} to {int(dev[HIGH_CARD].nunique().max())} answers each, so each answer has many people behind it; with columns that have thousands of answers the same mistake grows.", SEC_B)
rep.result("target-encoding leak inflation (AUC)", float(dl_))

# %% [markdown]
# ## 7. Experiments and tuning
# Each experiment changes one thing and keeps the folds fixed. The small ones use the development sample; tuning uses a smaller sample still.

# %%
def fold_fit(factory, d, tr_filter=None, fit_weight=False, spw=None):
    """Like cv_oof but lets the training part of each fold be altered (deduplicated, sub-sampled). Validation rows are never altered."""
    X, y = d[ALL], d.y.values; w = d.weight.values / d.weight.mean(); oof = np.zeros(len(d)); rows = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(F, shuffle=True, random_state=SEED).split(X, y, d.group)):
        if tr_filter is not None: a = tr_filter(a, d)
        m = factory(); m.fit(X.iloc[a], y[a], **({"m__sample_weight": w[a]} if fit_weight else {})); oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        rows.append({"fold": k, **score(y[b], oof[b]), **{f"w_{a_}": v for a_, v in score(y[b], oof[b], w[b]).items()}})
    return oof, pd.DataFrame(rows)

mk = lambda **kw: (lambda: make("boosted", "native", n_trees=EXP_TREES, n_jobs=N_JOBS, **kw))
with stage("experiments", 900):
    o_plain, f_plain = RUNS["enc_native"][0], RUNS["enc_native"][1]
    o_w, f_w = fold_fit(mk(), dev, fit_weight=True)
    o_cw, f_cw = fold_fit(mk(scale_pos_weight=8), dev)
    o_dd, f_dd = fold_fit(mk(), dev, tr_filter=lambda a, d: a[~d.group.iloc[a].duplicated().values])
# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); labs = ["plain", "fit with weights", "dedupe training"]
fs = [f_plain, f_w, f_dd]; x = np.arange(3)
ax[0].bar(x - .2, [f.auc.mean() for f in fs], .4, label="one vote each", color="#4c78a8"); ax[0].bar(x + .2, [f.w_auc.mean() for f in fs], .4, label="weighted", color="#f0a03c")
ax[0].set_xticks(x); ax[0].set_xticklabels(labs); ax[0].set_ylim(min(min(f.auc.mean(), f.w_auc.mean()) for f in fs) - .01, max(max(f.auc.mean(), f.w_auc.mean()) for f in fs) + .008); ax[0].set_ylabel("AUC"); ax[0].legend(frameon=False); ax[0].set_title("Score on validation folds")
ax[1].bar(x - .2, [f.ap.mean() for f in fs], .4, color="#4c78a8"); ax[1].bar(x + .2, [f.w_ap.mean() for f in fs], .4, color="#f0a03c"); ax[1].set_xticks(x); ax[1].set_xticklabels(labs); ax[1].set_ylabel("average precision"); ax[1].set_title("Average precision")
rep.fig(fig, "weights_and_dedupe_experiment", f"Fitting with the instance weights changes one-vote AUC by {f_w.auc.mean()-f_plain.auc.mean():+.4f} and weighted AUC by {f_w.w_auc.mean()-f_plain.w_auc.mean():+.4f}. Training on one row per twin group changes AUC by {f_dd.auc.mean()-f_plain.auc.mean():+.4f} (validation rows are never altered).", SEC_C)
rep.result("fit-with-weights effect on weighted AUC", float(f_w.w_auc.mean() - f_plain.w_auc.mean())); rep.result("dedupe-training effect on AUC", float(f_dd.auc.mean() - f_plain.auc.mean()))

# %%
from sklearn.calibration import calibration_curve
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for o, l, c in [(o_plain, "plain", "#4c78a8"), (o_cw, "positives weighted x8", "#c0504d")]:
    a, b = calibration_curve(dev.y, o, n_bins=10, strategy="quantile"); ax[0].plot(b, a, "o-", color=c, label=l)
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_xlabel("predicted probability"); ax[0].set_ylabel("share who really earn above 50k"); ax[0].legend(frameon=False); ax[0].set_title("Does shouting at the rare class help?")
sc_ = pd.DataFrame({"plain": score(dev.y, o_plain), "positives x8": score(dev.y, o_cw)}).T
ax[1].bar(sc_.index, sc_.brier, color=["#4c78a8", "#c0504d"]); ax[1].set_ylabel("Brier score (lower is better)"); ax[1].set_title("Probability error")
rep.fig(fig, "class_weight_experiment", f"Up-weighting the {100*base:.1f}% of high earners by 8 moves AUC from {sc_.auc['plain']:.4f} to {sc_.auc['positives x8']:.4f} but the Brier score from {sc_.brier['plain']:.4f} to {sc_.brier['positives x8']:.4f}, and the probabilities no longer match real rates (left).", SEC_C)

# %%
groups_ = {"work and job": ["class_of_worker", "industry_code", "occupation_code", "major_industry", "major_occupation", "employment_status", "union_member", "unemployment_reason", "own_business", "weeks_worked", "num_employer", "wage_per_hour", "full_year"],
           "capital income": ["capital_gains", "capital_losses", "dividends", "has_gain", "has_loss", "has_div", "tax_filer_status"],
           "education": ["education", "edu_rank", "enrolled_in_school"],
           "household and family": ["marital_status", "household_detail", "household_summary", "family_under_18"],
           "birth and citizenship": ["father_birth_country", "mother_birth_country", "own_birth_country", "citizenship"],
           "migration": ["migration_msa", "migration_region", "migration_within_region", "same_house_1y", "migration_sunbelt", "prev_region", "prev_state"],
           "veterans and survey year": ["veterans_questionnaire", "veterans_benefits", "year"],
           "age": ["age"]}
with stage("ablation", 900):
    for g, cols_ in groups_.items(): run(f"abl_{g}", lambda cols_=cols_: make("boosted", "native", drop=cols_, n_trees=EXP_TREES, n_jobs=N_JOBS))
ab = pd.Series({g: RUNS["enc_native"][1].auc.mean() - RUNS[f"abl_{g}"][1].auc.mean() for g in groups_}).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh(ab.index, ab.values, color="#4c78a8"); ax.set_xlabel("AUC lost when the group of columns is removed"); ax.set_title("Which families of columns the model needs")
rep.fig(fig, "feature_group_ablation", f"Removing '{ab.index[-1]}' costs {ab.iloc[-1]:.4f} AUC, the most of any family; removing '{ab.index[0]}' costs {ab.iloc[0]:.4f}. Because the families overlap (job, education and capital income all tell about income) the losses do not add up to the full score.", SEC_C)

# %%
space = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mc, reg_lambda=rl) for nl, lr, mc, rl in
         [(15, .1, 40, 0), (31, .08, 40, 0), (63, .05, 40, 1), (15, .05, 100, 1), (7, .1, 20, 0), (31, .05, 100, 5), (63, .08, 20, 5), (15, .15, 60, 0)]]
srows = []
with stage("tuning", 1200):
    for p in space:
        t0 = time.perf_counter(); _, f_ = cv_oof(lambda p=p: make("boosted", "native", n_trees=EXP_TREES, n_jobs=N_JOBS, **p), tune, folds=F)
        srows.append({**p, "auc": f_.auc.mean(), "sd": f_.auc.std(), "ap": f_.ap.mean(), "seconds": time.perf_counter() - t0})
sr = pd.DataFrame(srows).sort_values("auc", ascending=False).reset_index(drop=True); display(sr.round(4))
fig, ax = plt.subplots(figsize=(9, 4)); ax.errorbar(range(len(sr)), sr.auc, yerr=sr.sd, fmt="o", capsize=3); ax.set_xticks(range(len(sr)))
ax.set_xticklabels([f"leaves {int(r.num_leaves)}\nlr {r.learning_rate}\nmin {int(r.min_child_samples)}" for r in sr.itertuples()], fontsize=7); ax.set_ylabel("AUC (3 folds, tuning sample)"); ax.set_title("Eight settings, best to worst")
best = sr.iloc[0]; rep.fig(fig, "tuning_search", f"The best of eight settings has {int(best.num_leaves)} leaves, learning rate {best.learning_rate} and minimum leaf size {int(best.min_child_samples)}, with AUC {best.auc:.4f}. The worst scores {sr.auc.iloc[-1]:.4f}, so the whole grid spans {sr.auc.iloc[0]-sr.auc.iloc[-1]:.4f}, which is {(sr.auc.iloc[0]-sr.auc.iloc[-1])/sr.sd.mean():.1f} times the typical fold-to-fold spread ({sr.sd.mean():.4f}).", SEC_C)
BEST = {k: (int(best[k]) if k in ("num_leaves", "min_child_samples") else float(best[k])) for k in ("num_leaves", "learning_rate", "min_child_samples", "reg_lambda")}
cfg["tuned boosted params"] = BEST; rep.result("tuned boosted params", BEST)

# %%
fr = [0.1, 0.25, 0.5, 1.0]; lc = []
with stage("learning curve", 600):
    for f_ in fr:
        sc = []
        for a, b in splits:
            keep = a[np.random.RandomState(0).rand(len(a)) < f_]; m = make("boosted", "native", n_trees=EXP_TREES, n_jobs=N_JOBS, **BEST).fit(dev[ALL].iloc[keep], dev.y.values[keep])
            sc.append(roc_auc_score(dev.y.values[b], m.predict_proba(dev[ALL].iloc[b])[:, 1]))
        lc.append((f_, len(keep), np.mean(sc), np.std(sc)))
lc = pd.DataFrame(lc, columns=["frac", "n", "auc", "sd"])
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.errorbar(lc.n, lc.auc, yerr=lc.sd, marker="o", capsize=3); ax.set_xscale("log"); ax.set_xlabel("training rows (log scale)"); ax.set_ylabel("validation AUC"); ax.set_title("Would more people help?")
rep.fig(fig, "learning_curve", f"Using {int(lc.n.iloc[0]):,} training rows gives AUC {lc.auc.iloc[0]:.4f}; with {int(lc.n.iloc[-1]):,} rows it is {lc.auc.iloc[-1]:.4f}. The last step (from {int(lc.n.iloc[-2]):,} rows) adds {lc.auc.iloc[-1]-lc.auc.iloc[-2]:+.4f}, so the curve is {'still rising' if lc.auc.iloc[-1]-lc.auc.iloc[-2] > .002 else 'close to flat'}. The full 199,523-row file is larger than this development sample.", SEC_C)

# %% [markdown]
# ## 8. Dropping sex and race, and the proxies left behind
# Removing `sex`, `race` and `hispanic_origin` from the inputs is the most common first reaction to a fairness worry. This section measures what it changes. Both models below use the tuned settings; the threshold of each is the best-F1 threshold on its own out-of-fold scores.

# %%
with stage("fairness models", 900):
    run("with_sensitive", lambda: make("boosted", "native", n_trees=EXP_TREES, n_jobs=N_JOBS, **BEST))
    run("without_sensitive", lambda: make("boosted", "native", drop=SENSITIVE, n_trees=EXP_TREES, n_jobs=N_JOBS, **BEST))
W_, N_ = RUNS["with_sensitive"], RUNS["without_sensitive"]
thr_w, thr_n = best_thr(dev.y, W_[0]), best_thr(dev.y, N_[0])
gt = {(nm, col): group_table(dev, o, t, col, min_n=30) for nm, o, t in [("with", W_[0], thr_w), ("without", N_[0], thr_n)] for col in ("sex", "race")}
fig, ax = plt.subplots(figsize=(7.5, 4)); mt = pd.DataFrame({"with sex/race": [W_[1].auc.mean(), W_[1].ap.mean()], "without": [N_[1].auc.mean(), N_[1].ap.mean()]}, index=["AUC", "AP"]).T
sd = pd.DataFrame({"with sex/race": [W_[1].auc.std(), W_[1].ap.std()], "without": [N_[1].auc.std(), N_[1].ap.std()]}, index=["AUC", "AP"]).T
x = np.arange(2); ax.bar(x - .2, mt.loc["with sex/race"], .4, yerr=sd.loc["with sex/race"], label="with sex/race", color="#4c78a8", capsize=3); ax.bar(x + .2, mt.loc["without"], .4, yerr=sd.loc["without"], label="without", color="#f0a03c", capsize=3)
ax.set_xticks(x); ax.set_xticklabels(["AUC", "AP"]); ax.set_ylim(.4, 1); ax.legend(frameon=False); ax.set_title("Price of dropping sex, race and Hispanic origin")
d_auc = W_[1].auc.mean() - N_[1].auc.mean()
rep.fig(fig, "price_of_dropping_sensitive", f"Dropping the three columns changes AUC from {W_[1].auc.mean():.4f} to {N_[1].auc.mean():.4f} ({-d_auc:+.4f}) and average precision from {W_[1].ap.mean():.4f} to {N_[1].ap.mean():.4f}. Fold-to-fold spread is about {W_[1].auc.std():.4f}.", SEC_D)
rep.result("AUC lost by dropping sensitive columns", float(d_auc))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, col in zip(ax, ["sex", "race"]):
    tw, tn = gt[("with", col)], gt[("without", col)]; idx = tw.index; x = np.arange(len(idx))
    a.bar(x - .27, 100 * tw.w_base_rate, .27, color="#9aa5b1", label="true rate (weighted)"); a.bar(x, 100 * tw.w_selected, .27, color="#4c78a8", label="flagged, with"); a.bar(x + .27, 100 * tn.reindex(idx).w_selected, .27, color="#f0a03c", label="flagged, without")
    a.set_xticks(x); a.set_xticklabels([str(i)[:14] for i in idx], rotation=30); a.set_ylabel("% of the group (weighted)"); a.set_title(f"Selection rate by {col}")
ax[0].legend(frameon=False, fontsize=8)
sw_, sn_ = gt[("with", "sex")], gt[("without", "sex")]; gap_w = 100 * (sw_.w_selected["Male"] - sw_.w_selected["Female"]); gap_n = 100 * (sn_.w_selected["Male"] - sn_.w_selected["Female"]); gap_true = 100 * (sw_.w_base_rate["Male"] - sw_.w_base_rate["Female"])
rep.fig(fig, "selection_rate_by_group", f"Weighted, men are flagged {gap_w:.1f} points more often than women with the sex column and {gap_n:.1f} points more often without it; the real high-earner rate gap is {gap_true:.1f} points. Dropping the column moves the flagged-rate gap by {gap_n-gap_w:+.1f} points.", SEC_D)
rep.result("sex selection gap with sex column (points)", float(gap_w)); rep.result("sex selection gap without (points)", float(gap_n))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, col in zip(ax, ["sex", "race"]):
    tw, tn = gt[("with", col)], gt[("without", col)]; idx = tw.index; x = np.arange(len(idx))
    a.bar(x - .2, 100 * tw.tpr, .2, color="#4c78a8", label="TPR with"); a.bar(x, 100 * tn.reindex(idx).tpr, .2, color="#f0a03c", label="TPR without")
    a.bar(x + .2, 100 * tw.fpr * 10, .2, color="#c0504d", alpha=.7, label="FPR with (x10)"); a.bar(x + .4, 100 * tn.reindex(idx).fpr * 10, .2, color="#e8b4b0", label="FPR without (x10)")
    a.set_xticks(x + .1); a.set_xticklabels([str(i)[:14] for i in idx], rotation=30); a.set_ylabel("%"); a.set_title(f"Error rates by {col} (out-of-fold)")
ax[0].legend(frameon=False, fontsize=7)
tpr_gap = 100 * (gt[("with", "sex")].tpr["Male"] - gt[("with", "sex")].tpr["Female"]); fpr_gap = 100 * (gt[("with", "sex")].fpr["Male"] - gt[("with", "sex")].fpr["Female"])
rep.fig(fig, "error_rates_by_group_dev", f"With the sex column the model finds {100*gt[('with','sex')].tpr['Male']:.0f}% of high-earning men and {100*gt[('with','sex')].tpr['Female']:.0f}% of high-earning women (TPR gap {tpr_gap:.1f} points); false alarms hit {100*gt[('with','sex')].fpr['Male']:.2f}% of other men and {100*gt[('with','sex')].fpr['Female']:.2f}% of other women (FPR gap {fpr_gap:.2f} points). The false-alarm bars are drawn 10 times taller.", SEC_D)

# %% [markdown]
# **Can the dropped columns be reconstructed?** A separate boosted model gets only the non-sensitive columns and tries to guess sex, and to guess whether the person is Black or Asian/Pacific Islander. An AUC well above 0.5 means those columns still carry the group information.

# %%
proxy = {}
with stage("proxy models", 900):
    for nm, tgt in [("sex = Male", (dev.sex == "Male")), ("race = Black", (dev.race == "Black")), ("race = Asian or Pacific Islander", (dev.race == "Asian or Pacific Islander"))]:
        d2 = dev.assign(y=tgt.astype(int).values); o, f_ = cv_oof(lambda: make("boosted", "native", drop=SENSITIVE, n_trees=EXP_TREES, n_jobs=N_JOBS, **BEST), d2, folds=F)
        proxy[nm] = (f_.auc.mean(), f_.auc.std(), d2.y.mean())
pxd = pd.DataFrame(proxy, index=["auc", "sd", "base"]).T
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(pxd.index, pxd.auc, xerr=pxd.sd, color="#c0504d", capsize=3); ax.axvline(.5, c="k", ls="--", lw=1); ax.set_xlim(.4, 1); ax.set_xlabel("AUC of guessing the group from the other columns (0.5 = no information)"); ax.invert_yaxis(); ax.set_title("Proxies: the removed columns can be rebuilt")
rep.fig(fig, "proxy_reconstruction", f"From the remaining columns alone a model guesses sex with AUC {pxd.auc['sex = Male']:.3f}, Black versus others with {pxd.auc['race = Black']:.3f} and Asian or Pacific Islander versus others with {pxd.auc['race = Asian or Pacific Islander']:.3f}. All three are above the 0.5 coin-flip line.", SEC_D)
for k, v in pxd.auc.items(): rep.result(f"proxy AUC {k}", float(v))

# %%
d2 = dev.assign(y=(dev.sex == "Male").astype(int)); mdl = make("boosted", "native", drop=SENSITIVE, n_trees=EXP_TREES, n_jobs=N_JOBS, **BEST).fit(d2[ALL], d2.y)
imp = pd.Series(mdl[-1].booster_.feature_importance("gain"), index=mdl[-1].feature_name_); imp = (imp / imp.sum()).sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(7.5, 4.2)); ax.barh([c.replace("_", " ") for c in imp.index], 100 * imp.values, color="#c0504d"); ax.invert_yaxis(); ax.set_xlabel("% of the model's total split gain"); ax.set_title("What lets a model guess sex")
rep.fig(fig, "proxy_drivers_sex", f"The columns that give sex away are {', '.join(c.replace('_', ' ') for c in imp.index[:3])}, together {100*imp.iloc[:3].sum():.0f}% of the split gain. These are the first places to look when asking where group information enters the income model.", SEC_D)
rep.result("top sex-proxy columns", imp.index[:3].tolist())

# %%
fig, ax = plt.subplots(figsize=(7.5, 4)); ms = pd.DataFrame({"true rate": dev.groupby("sex").y.mean(), "mean score, with": pd.Series(W_[0], index=dev.index).groupby(dev.sex).mean(), "mean score, without": pd.Series(N_[0], index=dev.index).groupby(dev.sex).mean()})
ms.plot.bar(ax=ax, color=["#9aa5b1", "#4c78a8", "#f0a03c"]); ax.set_ylabel("share / average predicted probability"); ax.tick_params(axis="x", rotation=0); ax.set_title("Average score by sex"); ax.legend(frameon=False, fontsize=8)
rep.fig(fig, "mean_score_by_sex", f"The average predicted probability is {ms.loc['Male','mean score, with']:.3f} for men and {ms.loc['Female','mean score, with']:.3f} for women with the sex column, and {ms.loc['Male','mean score, without']:.3f} versus {ms.loc['Female','mean score, without']:.3f} without it. The real rates are {ms.loc['Male','true rate']:.3f} and {ms.loc['Female','true rate']:.3f}.", SEC_D)

# %% [markdown]
# ## Decisions that go to the final exam
# Everything below is computed from the numbers above, then frozen before the test file is opened.

# %%
drop_final = bool(d_auc < 0.003)
enc_final = "native" if et.AUC["native"] >= et.AUC[:5].max() - 0.001 else bestenc
FINAL = {"encoding": enc_final, "drop_sensitive": drop_final, "params": BEST, "threshold_with": thr_w, "threshold_without": thr_n}
rep.result("final settings", FINAL)
say(f"* **Encoding:** `{enc_final}` ({'native is within 0.001 AUC of the best, and it is the simplest' if enc_final == 'native' and bestenc != 'native' else 'the best AUC'}).\n"
    f"* **Sex, race and Hispanic origin:** {'dropped from the final model, since dropping costs only ' + format(d_auc, '.4f') + ' AUC' if drop_final else 'kept, since dropping costs ' + format(d_auc, '.4f') + ' AUC'}. Both variants are scored on the exam in part 3 so the choice can be checked.\n"
    f"* **Settings:** {BEST}. **Thresholds** (best F1 on out-of-fold scores): {thr_w:.3f} with the columns, {thr_n:.3f} without.")
# fit the final model(s) on ALL development rows (the full training file) and keep them for part 3
with stage("final fit", 900):
    for nm, dropc in [("with", ()), ("without", tuple(SENSITIVE))]:
        mdl = make("boosted", enc_final, drop=dropc, n_trees=CFG["n_trees"], n_jobs=N_JOBS, **BEST).fit(train[ALL], train.y)
        joblib.dump(mdl, CACHE / f"final_{nm}.joblib")
        print("fitted", nm, "on", len(train), "rows")
print("figures so far:", rep.count())
