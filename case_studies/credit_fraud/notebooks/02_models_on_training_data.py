# %% [markdown]
# # Credit card fraud, part 2: building and comparing models (training rows only)
#
# Part 1 decided the split: the first 80% of rows in time order are for learning and the last 20% are sealed until part 3. **Nothing in this notebook touches that sealed part.** Every score here comes from forward-chaining folds inside the training rows: learn on the past, check on the next block.
#
# ### What I will answer
# 1. Is a model needed at all? Where does a one-column rule or a plain logistic regression land?
# 2. Which of logistic regression, random forest and gradient boosting ranks fraud best?
# 3. Does an unlabelled anomaly detector (isolation forest) get anywhere without ever seeing a label?
# 4. Do the two extra Amount flags and the hour of day help?
# 5. **Does oversampling (copying or synthesising fraud rows, inside the training part of each fold only) beat class weights?**
# 6. Does tuning help, and does more history help?
# 7. How much would a careless random split have flattered the numbers (the duplicate decision from part 1)?
#
# ### Words used here
# * **Class weight**: tell the model that one fraud row counts as many normal rows when it learns. Nothing is copied.
# * **Oversampling**: add extra fraud rows to the training part. *Random* oversampling copies existing frauds. **SMOTE** invents new ones on the line between two real frauds. Doing it before the split would leak copies into the checking part, so it is done inside each fold only.
# * **Isolation forest**: a model that never sees labels. It scores rows by how easy they are to cut off from the rest with random splits. Odd rows score high.
# * **PR-AUC**: the main score (see part 1). **Recall at precision 0.9**: share of frauds found when at least 90% of the alerts must be real frauds.
# * **Fold sd**: how much the score moves from fold to fold. Differences smaller than this are not worth believing.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, time
from IPython.display import display, Markdown
from sklearn.metrics import average_precision_score, precision_recall_curve
from reportkit import Report, stage
from data import load_raw, clean, time_split, V
from features import add_features, BASE, NO_TIME, ENG
from models import zoo, iso, cv, fchain, metrics, score, oversampler, SEED
pd.set_option("display.width", 200, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
rep = Report(PROJ)
RED, BLUE, GREY, GREEN = "#e45756", "#4c78a8", "#999999", "#54a24b"
df, _ = clean(load_raw()); f = add_features(df); tr, te = time_split(f)
del te                       # the sealed test rows are not used anywhere in this notebook
y = tr.Class; X = tr[BASE]
rate = y.mean()
print(f"training rows {len(tr):,}, frauds {int(y.sum())}, rate {rate:.4%}")

def md(s): display(Markdown(s))
def summarise(t):
    return pd.Series({"pr_mean": t.pr_auc.mean(), "pr_sd": t.pr_auc.std(), "p90_mean": t.recall_at_p90.mean(), "p90_sd": t.recall_at_p90.std(), "roc_mean": t.roc_auc.mean()})

# %% [markdown]
# ## A. Baselines: how low is the floor?
# **Guess H1:** a rule that uses one column (the best single V column from part 1) already beats random guessing by a huge margin, and a plain logistic regression beats the rule.
# **Why start here:** a fancy model only earns its place if it beats the cheapest thing that works.

# %%
folds = list(fchain(len(tr), 5))
def fold_scores(fn):
    return pd.DataFrame([{**metrics(y.iloc[va], fn(va)), "n_fraud": int(y.iloc[va].sum())} for _, va in folds])
one = {c: max(average_precision_score(y, tr[c]), average_precision_score(y, -tr[c])) for c in V}
best_col = max(one, key=one.get); sign = 1 if average_precision_score(y, tr[best_col]) >= average_precision_score(y, -tr[best_col]) else -1
base = {}
base["Random guess"] = fold_scores(lambda va: np.random.default_rng(0).random(len(va)))
base[f"One column ({best_col})"] = fold_scores(lambda va: sign * tr[best_col].iloc[va].values)
t_lr, oof_lr = cv(lambda: zoo()["Logistic regression"], X, y)
base["Logistic regression"] = t_lr
bt = pd.DataFrame({k: summarise(v) for k, v in base.items()}).T; print(bt.round(4).to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
ax[0].barh(bt.index[::-1], bt.pr_mean[::-1], xerr=bt.pr_sd[::-1], color=[BLUE, BLUE, GREY][::-1], capsize=4); ax[0].set_xlabel("PR-AUC (mean over 5 folds, bar = fold sd)"); ax[0].set_title("The floor: random, one column, logistic")
ax[1].barh(bt.index[::-1], bt.p90_mean[::-1], xerr=bt.p90_sd[::-1], color=[BLUE, BLUE, GREY][::-1], capsize=4); ax[1].set_xlabel("recall at precision 0.9"); ax[1].set_title("Frauds found while keeping alerts 90% right")
rep.fig(fig, "baseline_floor", f"Random guessing scores PR-AUC {bt.pr_mean.iloc[0]:.4f} (about the fraud rate {rate:.4f}); the best single column ({best_col}) reaches {bt.pr_mean.iloc[1]:.3f}; logistic regression reaches {bt.pr_mean.iloc[2]:.3f} with fold sd {bt.pr_sd.iloc[2]:.3f}.", "2. Models on training data")
h1 = bt.pr_mean.iloc[1] > 10 * bt.pr_mean.iloc[0] and bt.pr_mean.iloc[2] > bt.pr_mean.iloc[1]
md(f"**Verdict H1: {'right' if h1 else 'wrong or only partly right'}.** The one-column rule scores {bt.pr_mean.iloc[1]:.3f}, which is {bt.pr_mean.iloc[1]/max(bt.pr_mean.iloc[0],1e-9):.0f} times the random floor. Logistic regression scores {bt.pr_mean.iloc[2]:.3f}. Fold sd is about {bt.pr_sd.iloc[2]:.3f}, so {'the gap between the rule and logistic is bigger than the spread' if abs(bt.pr_mean.iloc[2]-bt.pr_mean.iloc[1]) > bt.pr_sd.iloc[2] else 'the gap between the rule and logistic is inside the spread'}.")

# %% [markdown]
# ## B. The three supervised models
# **Guess H2:** gradient boosting ranks best, then random forest, then logistic regression, because trees can use odd interactions between V columns and logistic regression cannot.
# All three use class weights here. Part D tests oversampling as the alternative.

# %%
res = {"Logistic regression": t_lr}; oof = {"Logistic regression": oof_lr}
for name in ["Random forest", "Gradient boosting (LightGBM)"]:
    with stage(name, 900):
        res[name], oof[name] = cv(lambda n=name: zoo()[n], X, y)
zt = pd.DataFrame({k: summarise(v) for k, v in res.items()}).T; print(zt.round(4).to_string())
for k, v in res.items(): print(k, "per fold PR-AUC", v.pr_auc.round(3).tolist(), "frauds per fold", v.n_fraud.tolist())

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
cols = [BLUE, GREEN, RED]
for (k, v), c in zip(res.items(), cols):
    ax[0].plot(range(1, 6), v.pr_auc, "o-", color=c, label=k); ax[1].plot(range(1, 6), v.recall_at_p90, "o-", color=c, label=k)
for a_, t_ in zip(ax, ["PR-AUC by fold", "Recall at precision 0.9 by fold"]):
    a_.set_xlabel("fold (later folds are later in time)"); a_.set_title(t_); a_.set_xticks(range(1, 6))
ax[0].set_ylabel("score"); ax[0].legend(fontsize=8)
rank_first = {k: 0 for k in res}
for i in range(5):
    rank_first[max(res, key=lambda k: res[k].pr_auc.iloc[i])] += 1
top_ = max(res, key=lambda k: res[k].pr_auc.mean())
rep.fig(fig, "model_scores_by_fold", f"Best model by fold: {', '.join(f'{k} {n}x' for k, n in rank_first.items() if n)}; per-fold PR-AUC runs from {min(v.pr_auc.min() for v in res.values()):.2f} to {max(v.pr_auc.max() for v in res.values()):.2f} across the three models, and from {res[top_].pr_auc.min():.2f} to {res[top_].pr_auc.max():.2f} for {top_}, which has the best mean (checking blocks hold {min(v.n_fraud.min() for v in res.values())} to {max(v.n_fraud.max() for v in res.values())} frauds).", "2. Models on training data")

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.8)); names = list(zt.index)
xx = np.arange(len(names)); w = .38
ax.bar(xx - w/2, zt.pr_mean, w, yerr=zt.pr_sd, color=BLUE, capsize=4, label="PR-AUC"); ax.bar(xx + w/2, zt.p90_mean, w, yerr=zt.p90_sd, color=RED, capsize=4, label="recall at precision 0.9")
ax.set_xticks(xx); ax.set_xticklabels([n.replace(" (", "\n(") for n in names]); ax.legend(); ax.set_ylabel("mean over 5 folds (bar = sd)"); ax.set_title("Three supervised models, class-weighted, training folds")
top = zt.pr_mean.idxmax(); second = zt.pr_mean.drop(top).idxmax()
rep.fig(fig, "model_comparison", f"{top} leads with PR-AUC {zt.pr_mean[top]:.3f} (sd {zt.pr_sd[top]:.3f}); next is {second} at {zt.pr_mean[second]:.3f} (sd {zt.pr_sd[second]:.3f}); the lead is {zt.pr_mean[top]-zt.pr_mean[second]:.3f}, which is {(zt.pr_mean[top]-zt.pr_mean[second])/zt.pr_sd[top]:.1f} fold sd.", "2. Models on training data")
order = list(zt.pr_mean.sort_values(ascending=False).index)
md(f"**Verdict H2: {'right' if order[0].startswith('Gradient') and order[1].startswith('Random') else 'not as guessed'}.** Order by mean PR-AUC: {' > '.join(f'{k} ({zt.pr_mean[k]:.3f})' for k in order)}. The lead of {order[0]} over {order[1]} is {zt.pr_mean[order[0]]-zt.pr_mean[order[1]]:.3f}; fold sd is {zt.pr_sd[order[0]]:.3f}. {'That gap is within the spread, so I call the top two a tie on this evidence and let part 3 look at them with more care.' if zt.pr_mean[order[0]]-zt.pr_mean[order[1]] < zt.pr_sd[order[0]] else 'That gap is larger than the spread.'}")
rep.result("cv_pr_auc", {k: float(zt.pr_mean[k]) for k in zt.index})

# %% [markdown]
# ## C. An unlabelled anomaly detector
# **Guess H3:** an isolation forest, which never sees a single label, will beat random guessing clearly but land far below the supervised models, because rare rows and fraudulent rows overlap but are different groups.
# **Why include it:** in real life labels arrive late (a card owner has to report the fraud). An unlabelled detector shows what is possible on day one with no history.

# %%
with stage("isolation forest", 600):
    t_iso, oof_iso = cv(lambda: iso(), X, y)
res["Isolation forest (no labels)"] = t_iso; oof["Isolation forest (no labels)"] = oof_iso
si = summarise(t_iso); print(si.round(4).to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
m = ~np.isnan(oof_iso); yy = y[m]; ss = pd.Series(oof_iso[m]); q = ss.rank(pct=True)
ax[0].hist(q[yy.values == 0], bins=40, density=True, alpha=.6, color=BLUE, label="normal"); ax[0].hist(q[yy.values == 1], bins=40, density=True, alpha=.6, color=RED, label="fraud")
ax[0].set_xlabel("how odd the row looks (0 = most normal, 1 = most odd)"); ax[0].set_title("Isolation forest score by class"); ax[0].legend()
alln = ["Random guess", "Isolation forest (no labels)"] + list(zt.index)
vals = [bt.pr_mean.iloc[0], si.pr_mean] + [zt.pr_mean[k] for k in zt.index]
ax[1].barh(alln[::-1], vals[::-1], color=[BLUE] * 3 + [RED, GREY]); ax[1].set_xlabel("PR-AUC (training folds)"); ax[1].set_title("Unlabelled vs labelled")
top_q = (q[yy.values == 1] > .95).mean()
rep.fig(fig, "isolation_forest", f"Isolation forest gets PR-AUC {si.pr_mean:.3f} (random {bt.pr_mean.iloc[0]:.4f}, best supervised {zt.pr_mean.max():.3f}); {top_q:.0%} of frauds land in the oddest 5% of rows and its recall at precision 0.9 is {si.p90_mean:.3f}.", "2. Models on training data")
md(f"**Verdict H3: {'right' if si.pr_mean > 5 * bt.pr_mean.iloc[0] and si.pr_mean < zt.pr_mean.min() else 'partly right'}.** It beats random by a large factor ({si.pr_mean/bt.pr_mean.iloc[0]:.0f}x) and finds {top_q:.0%} of frauds in the oddest 5% of rows, so fraud really is unusual. Its PR-AUC of {si.pr_mean:.3f} is {'below' if si.pr_mean < zt.pr_mean.min() else 'not below'} the weakest supervised model ({zt.pr_mean.min():.3f}). It is a useful day-one screen. Once labels exist the supervised models take over.")

# %% [markdown]
# ## D. Do the extra features help?
# Part 1 suggested the hour of day and two flags for tiny and whole-number amounts. **Guess H4:** hour helps a bit (fraud rate changes by hour), the two Amount flags add nothing the model cannot already work out from log Amount.
# Gradient boosting is used for this test and the one after, since it was the quickest strong model. Three feature sets: no time information at all, base (adds hour), engineered (adds the two flags).

# %%
fs = {"V + log Amount": NO_TIME, "+ hour (base)": BASE, "+ hour + 2 flags": ENG}
ft = {}
for k, cols_ in fs.items():
    with stage(k, 600):
        ft[k], _ = cv(lambda: zoo()["Gradient boosting (LightGBM)"], tr[cols_], y)
fz = pd.DataFrame({k: summarise(v) for k, v in ft.items()}).T; print(fz.round(4).to_string())
fig, ax = plt.subplots(figsize=(9, 3.8))
for (k, v), c in zip(ft.items(), [GREY, BLUE, RED]): ax.plot(range(1, 6), v.pr_auc, "o-", color=c, label=k)
ax.set_xlabel("fold"); ax.set_ylabel("PR-AUC"); ax.set_xticks(range(1, 6)); ax.legend(); ax.set_title("Same model, three feature sets, five folds")
d_hour = (ft["+ hour (base)"].pr_auc - ft["V + log Amount"].pr_auc); d_flag = (ft["+ hour + 2 flags"].pr_auc - ft["+ hour (base)"].pr_auc)
rep.fig(fig, "feature_sets", f"Adding hour changes PR-AUC by {d_hour.mean():+.3f} on average (better in {(d_hour>0).sum()} of 5 folds); adding the two flags on top changes it by {d_flag.mean():+.3f} (better in {(d_flag>0).sum()} of 5 folds); fold sd is {ft['+ hour (base)'].pr_auc.std():.3f}.", "2. Models on training data")
md(f"**Verdict H4.** Hour: {d_hour.mean():+.3f} on average, better in {(d_hour>0).sum()} of 5 folds, against a fold sd of {ft['+ hour (base)'].pr_auc.std():.3f}, so I call it {'a real but small help' if d_hour.mean() > ft['+ hour (base)'].pr_auc.std() / 2 and (d_hour > 0).sum() >= 4 else 'unproven: inside the noise'}. Flags: {d_flag.mean():+.3f}, better in {(d_flag>0).sum()} of 5 folds, so {'they can stay' if d_flag.mean() > ft['+ hour (base)'].pr_auc.std() / 2 and (d_flag > 0).sum() >= 4 else 'I leave them out to keep the model simple'}. **Decision:** the feature set used from here on is `BASE` (V1..V28, log Amount, hour){' plus the flags' if d_flag.mean() > ft['+ hour (base)'].pr_auc.std() / 2 and (d_flag > 0).sum() >= 4 else ''}.")
USE_FLAGS = bool(d_flag.mean() > ft['+ hour (base)'].pr_auc.std() / 2 and (d_flag > 0).sum() >= 4)
FEATS = ENG if USE_FLAGS else BASE; X = tr[FEATS]; rep.result("features_used", ", ".join(["V1..V28"] + [c for c in FEATS if c not in V]))

# %% [markdown]
# ## E. Oversampling against class weights
# **Guess H5:** SMOTE and random oversampling do not beat class weights, because the frauds sit in a few tight clusters and copies or in-between points add little new information. *Why this deserves a test:* oversampling is the first thing most tutorials try, so I want my own evidence either way.
# **How it is kept honest:** the oversampling runs on the learning part of each fold only. The checking part is never touched. Fraud rows are brought up to 10% of the normal-row count (the `ratio` below).

# %%
OS = {"no fix": ("none", False), "class weights": ("none", True), "random oversample": ("random", False), "SMOTE": ("smote", False)}
osr = {}
for mname in ["Logistic regression", "Gradient boosting (LightGBM)"]:
    for k, (kind, wt) in OS.items():
        with stage(f"{mname} {k}", 900):
            t, _ = cv(lambda mn=mname, w=wt: zoo(weight=w)[mn], X, y, fit=oversampler(kind))
        osr[(mname, k)] = t; print(mname, "|", k, "| PR-AUC folds", t.pr_auc.round(3).tolist())

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), sharey=False)
for a_, mname in zip(ax, ["Logistic regression", "Gradient boosting (LightGBM)"]):
    m_ = [osr[(mname, k)].pr_auc.mean() for k in OS]; s_ = [osr[(mname, k)].pr_auc.std() for k in OS]
    a_.bar(list(OS), m_, yerr=s_, capsize=4, color=[GREY, BLUE, GREEN, RED]); a_.set_title(mname); a_.set_ylabel("PR-AUC (5-fold mean, bar = sd)"); a_.tick_params(axis="x", rotation=20)
    for i, v in enumerate(m_): a_.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=8)
lr_gap = osr[("Logistic regression", "SMOTE")].pr_auc.mean() - osr[("Logistic regression", "class weights")].pr_auc.mean()
gb = "Gradient boosting (LightGBM)"; gb_gap = osr[(gb, "SMOTE")].pr_auc.mean() - osr[(gb, "class weights")].pr_auc.mean(); gb_gap_r = osr[(gb, "random oversample")].pr_auc.mean() - osr[(gb, "class weights")].pr_auc.mean()
rep.fig(fig, "oversampling_vs_weights", f"For gradient boosting, SMOTE minus class weights is {gb_gap:+.3f} PR-AUC and random oversampling minus class weights is {gb_gap_r:+.3f}; for logistic regression SMOTE minus class weights is {lr_gap:+.3f}.", "2. Models on training data")

# %% [markdown]
# **A check I added after the first full run.** The first full run put gradient boosting with class weights far below the other methods (PR-AUC about 0.12), which looked wrong for a model that is usually strong here. A weight of 100 can push the predicted probability of many rows to exactly 1.0, and tied scores cannot be ranked. The cell below compares the ranking made from probabilities with the ranking made from the raw margin (the log-odds before squashing) on the same model and fold. All gradient boosting scores in this notebook use the margin.

# %%
a_, b_ = folds[-1]; mw = zoo(weight=True)[gb].fit(X.iloc[a_], y.iloc[a_]); pp = mw.predict_proba(X.iloc[b_])[:, 1]; mg = mw.predict(X.iloc[b_], raw_score=True)
ap_p, ap_m = average_precision_score(y.iloc[b_], pp), average_precision_score(y.iloc[b_], mg)
n_one = int((pp >= 1 - 1e-12).sum()); print(f"rows with probability exactly 1.0: {n_one} of {len(pp):,} | distinct probabilities {len(np.unique(pp)):,} vs distinct margins {len(np.unique(mg)):,}")
md(f"**Tie check.** On the last fold, PR-AUC from probabilities is {ap_p:.3f} and from the margin is {ap_m:.3f}; {n_one:,} of {len(pp):,} rows have a probability of exactly 1.0. {'The ties explain the gap, so the margin is the fair ranking score.' if ap_m > ap_p + .02 else 'The two agree, so ties are not the cause.'}")
rep.result("gb_weights_prob_vs_margin_pr_auc", [float(ap_p), float(ap_m)])

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a_, mname in zip(ax, ["Logistic regression", gb]):
    w_ = osr[(mname, "class weights")].pr_auc.values
    for k, c in [("no fix", GREY), ("random oversample", GREEN), ("SMOTE", RED)]:
        a_.plot(range(1, 6), osr[(mname, k)].pr_auc.values - w_, "o-", color=c, label=k)
    a_.axhline(0, color="k", lw=1); a_.set_xticks(range(1, 6)); a_.set_xlabel("fold"); a_.set_title(f"{mname}: difference to class weights"); a_.set_ylabel("PR-AUC minus PR-AUC of class weights")
ax[0].legend(fontsize=8)
wins = {k: int((osr[(gb, k)].pr_auc.values > osr[(gb, 'class weights')].pr_auc.values).sum()) for k in ["no fix", "random oversample", "SMOTE"]}
rep.fig(fig, "oversampling_paired", f"Fold by fold for gradient boosting, versus class weights: no fix wins {wins['no fix']} of 5 folds, random oversample {wins['random oversample']} of 5, SMOTE {wins['SMOTE']} of 5.", "2. Models on training data")
best_fix = max(OS, key=lambda k: osr[(gb, k)].pr_auc.mean())
md(f"**Verdict H5: {'right' if best_fix in ('class weights','no fix') or abs(gb_gap) < osr[(gb,'class weights')].pr_auc.std() else 'wrong'}.** For gradient boosting the best method by mean is **{best_fix}** ({osr[(gb, best_fix)].pr_auc.mean():.3f}); class weights score {osr[(gb,'class weights')].pr_auc.mean():.3f} and SMOTE {osr[(gb,'SMOTE')].pr_auc.mean():.3f}. Fold sd is about {osr[(gb,'class weights')].pr_auc.std():.3f}, so {'oversampling is no better than weights within the noise' if abs(gb_gap) < osr[(gb,'class weights')].pr_auc.std() else 'the difference is larger than the noise'}. For logistic regression, SMOTE minus weights is {lr_gap:+.3f}. **Decision:** keep {'class weights' if best_fix in ('class weights','no fix') else best_fix} for the final models, and let part 3 compare the winner with SMOTE once on the sealed test.")
rep.result("oversampling_gb_pr_auc", {k: float(osr[(gb, k)].pr_auc.mean()) for k in OS}); rep.result("oversampling_lr_pr_auc", {k: float(osr[("Logistic regression", k)].pr_auc.mean()) for k in OS})
FINAL_FIX = "class weights" if best_fix in ("class weights", "no fix") else best_fix
rep.result("final_imbalance_fix", FINAL_FIX); rep.result("cv_pr_auc_champion", float(osr[(gb, FINAL_FIX)].pr_auc.mean()))

# %% [markdown]
# ## F. Tuning gradient boosting
# **Guess H6:** a small search over tree size and learning rate helps a little but less than the choice of model did. *Why a small search:* with about 400 training frauds a big search would mostly fit noise in the folds. Eight settings drawn at random.

# %%
import lightgbm as lgb
rng = np.random.default_rng(SEED); grid = []
for _ in range(8):
    grid.append({"num_leaves": int(rng.choice([8, 15, 31, 63])), "learning_rate": float(rng.choice([.02, .05, .1])), "n_estimators": int(rng.choice([150, 300, 500])),
                 "min_child_samples": int(rng.choice([10, 20, 50])), "colsample_bytree": float(rng.choice([.5, .8, 1.0]))})
def mk(p): return lgb.LGBMClassifier(subsample=.8, subsample_freq=1, scale_pos_weight=100, random_state=SEED, n_jobs=2, verbose=-1, **p)
tun = []
for p in grid:
    with stage("tune", 900):
        t, _ = cv(lambda p=p: mk(p), X, y)
    tun.append({**p, "pr_mean": t.pr_auc.mean(), "pr_sd": t.pr_auc.std(), "p90_mean": t.recall_at_p90.mean()}); print(tun[-1])
tun = pd.DataFrame(tun).sort_values("pr_mean", ascending=False).reset_index(drop=True); default_pr = zt.pr_mean[gb]
print(tun.round(4).to_string())

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].errorbar(range(len(tun)), tun.pr_mean, yerr=tun.pr_sd, fmt="o", color=BLUE, capsize=3); ax[0].axhline(default_pr, color=RED, ls="--", label=f"default settings {default_pr:.3f}"); ax[0].legend()
ax[0].set_xticks(range(len(tun))); ax[0].set_xticklabels([f"{r.num_leaves}/{r.learning_rate}/{r.n_estimators}" for r in tun.itertuples()], rotation=45, ha="right", fontsize=7); ax[0].set_ylabel("PR-AUC (mean, bar = sd)"); ax[0].set_title("Eight settings (leaves/rate/trees), best first")
sc = ax[1].scatter(tun.num_leaves, tun.pr_mean, c=np.log(tun.learning_rate * tun.n_estimators), cmap="viridis", s=70); plt.colorbar(sc, ax=ax[1], label="log(rate x trees): how much learning")
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("leaves per tree"); ax[1].set_ylabel("PR-AUC"); ax[1].set_title("Tree size and total learning")
gain = tun.pr_mean.iloc[0] - default_pr
rep.fig(fig, "tuning", f"Best of 8 settings reaches {tun.pr_mean.iloc[0]:.3f} against {default_pr:.3f} for the defaults ({gain:+.3f}); the spread across all 8 settings is {tun.pr_mean.max()-tun.pr_mean.min():.3f}, with fold sd about {tun.pr_sd.mean():.3f}.", "2. Models on training data")
best = {k: (int(v) if k in ("num_leaves", "n_estimators", "min_child_samples") else float(v)) for k, v in tun.iloc[0][["num_leaves", "learning_rate", "n_estimators", "min_child_samples", "colsample_bytree"]].items()}
USE_TUNED = bool(gain > tun.pr_sd.iloc[0])
md(f"**Verdict H6: {'right' if 0 < gain < zt.pr_mean[gb] - zt.pr_mean['Logistic regression'] else 'not as guessed'}.** Tuning moves PR-AUC by {gain:+.3f}; the model choice (logistic to boosting) moved it by {zt.pr_mean[gb]-zt.pr_mean['Logistic regression']:+.3f}. The gain is {'larger' if USE_TUNED else 'not larger'} than one fold sd ({tun.pr_sd.iloc[0]:.3f}). **Decision:** {'use the best setting ' + str(best) if USE_TUNED else 'keep the defaults, since the tuned gain sits inside the noise'}. Caveat: picking the best of 8 by the same folds that score it is slightly optimistic; part 3 uses the sealed test to check.")
FINAL_GB = best if USE_TUNED else None; rep.result("lgbm_tuned", bool(USE_TUNED)); rep.result("lgbm_params", best if USE_TUNED else "defaults in src/models.py")

# %% [markdown]
# ## G. Does more history help?
# **Guess H7:** more training rows help, but the curve flattens, because the frauds look alike from day to day. *Why:* if the curve is still climbing, the bank should keep more history; if flat, older data is not worth the storage. I train on the first 20% to 100% of the first four blocks and check on the last fold block.

# %%
Xl, yl = tr[FEATS], y; a_last, b_last = folds[-1]; pts = []
for frac in [.1, .2, .4, .6, .8, 1.0]:
    n = int(len(a_last) * frac); m = (mk(best) if USE_TUNED else zoo()[gb]).fit(Xl.iloc[:n], yl.iloc[:n]); s = score(m, Xl.iloc[b_last])
    pts.append({"frac": frac, "rows": n, "frauds": int(yl.iloc[:n].sum()), **metrics(yl.iloc[b_last], s)})
lc = pd.DataFrame(pts); print(lc.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.plot(lc.frauds, lc.pr_auc, "o-", color=BLUE); ax.set_xlabel("frauds in the learning part"); ax.set_ylabel("PR-AUC on the last check block"); ax.set_title("Learning curve, gradient boosting"); ax.margins(x=.08, y=.15)
for r in lc.itertuples(): ax.text(r.frauds, r.pr_auc + .01, f"{r.rows//1000}k rows", ha="center", fontsize=8)
rep.fig(fig, "learning_curve", f"With {int(lc.frauds.iloc[0])} frauds to learn from PR-AUC is {lc.pr_auc.iloc[0]:.2f}; with {int(lc.frauds.iloc[-1])} it is {lc.pr_auc.iloc[-1]:.2f}; the last step (from {int(lc.frauds.iloc[-2])} frauds) changes it by {lc.pr_auc.iloc[-1]-lc.pr_auc.iloc[-2]:+.3f} on a block with only {int(yl.iloc[b_last].sum())} frauds.", "2. Models on training data")
md(f"**Verdict H7: {'right' if lc.pr_auc.iloc[-1] > lc.pr_auc.iloc[0] and abs(lc.pr_auc.iloc[-1]-lc.pr_auc.iloc[-2]) < .5 * (lc.pr_auc.iloc[-1]-lc.pr_auc.iloc[0]) else 'unclear'}.** The score goes from {lc.pr_auc.iloc[0]:.2f} to {lc.pr_auc.iloc[-1]:.2f}. This is one check block with {int(yl.iloc[b_last].sum())} frauds, so a wiggle of a few hundredths is noise. The honest reading is the overall direction only.")

# %% [markdown]
# ## H. What a careless split would have claimed (the duplicate and shuffle decisions from part 1)
# **Guess H8:** a random shuffle split gives higher scores than the time split for the same model (because rows from the same moment sit on both sides), and keeping duplicates pushes the score up further. *Why this matters:* if someone shows a fraud model with a random split, I want to know how much to discount it.
# Same gradient boosting model, same number of check rows, three set-ups. Random splits use 5 stratified folds.

# %%
from sklearn.model_selection import StratifiedKFold
def rand_cv(frame, cols_):
    out = []
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(frame, frame.Class):
        m = zoo()[gb].fit(frame[cols_].iloc[a_], frame.Class.iloc[a_]); out.append(average_precision_score(frame.Class.iloc[b_], score(m, frame[cols_].iloc[b_])))
    return np.array(out)
raw_f = add_features(load_raw().sort_values("Time", kind="stable").reset_index(drop=True)); raw_tr, _ = time_split(raw_f)
with stage("careless", 900):
    careless = {"time split, duplicates removed (what I use)": ft["+ hour (base)"].pr_auc.values if not USE_FLAGS else ft["+ hour + 2 flags"].pr_auc.values,
                "random shuffle, duplicates removed": rand_cv(tr, FEATS), "random shuffle, duplicates kept": rand_cv(raw_tr, FEATS)}
fig, ax = plt.subplots(figsize=(9, 3.6)); kk = list(careless)
ax.barh(kk[::-1], [careless[k].mean() for k in kk][::-1], xerr=[careless[k].std() for k in kk][::-1], color=[RED, BLUE, GREEN][::-1], capsize=4); ax.set_xlabel("PR-AUC (5-fold mean, bar = sd)"); ax.set_title("Same model, three ways of checking it")
dup_extra = len(raw_tr) - len(tr)
rep.fig(fig, "careless_split", f"Random shuffle reads {careless[kk[1]].mean():.3f} against {careless[kk[0]].mean():.3f} for the time split ({careless[kk[1]].mean()-careless[kk[0]].mean():+.3f}); keeping the {dup_extra:,} duplicate training rows reads {careless[kk[2]].mean():.3f} ({careless[kk[2]].mean()-careless[kk[1]].mean():+.3f} more).", "2. Models on training data")
md(f"**Verdict H8: {'right' if careless[kk[1]].mean() > careless[kk[0]].mean() else 'wrong'}.** Shuffling changes the reading by {careless[kk[1]].mean()-careless[kk[0]].mean():+.3f}; duplicates change it by a further {careless[kk[2]].mean()-careless[kk[1]].mean():+.3f}. The fold sd of the time split is {careless[kk[0]].std():.3f}, so the shuffle gap is {'bigger' if abs(careless[kk[1]].mean()-careless[kk[0]].mean()) > careless[kk[0]].std() else 'smaller'} than that noise. This backs the part 1 decisions to split by time and drop copies.")
rep.result("shuffle_vs_time_gap", float(careless[kk[1]].mean() - careless[kk[0]].mean())); rep.result("duplicates_kept_gap", float(careless[kk[2]].mean() - careless[kk[1]].mean()))

# %% [markdown]
# ## I. Where each model finds its frauds: precision-recall curves on the pooled check blocks
# Each fold's check block is scored by a model trained on earlier rows. Pooling those predictions gives one curve per model over all rows that were ever checked (every row from the 40% mark onwards).

# %%
fig, ax = plt.subplots(figsize=(8, 5.2)); m = ~np.isnan(oof["Logistic regression"]); yy = y[m]
for (k, o), c in zip(oof.items(), [BLUE, GREEN, RED, GREY]):
    p_, r_, _ = precision_recall_curve(yy, o[m]); ax.plot(r_, p_, color=c, label=f"{k} (AP {average_precision_score(yy, o[m]):.2f})")
ax.axhline(yy.mean(), color="k", ls=":", lw=1); ax.set_xlabel("recall (share of frauds found)"); ax.set_ylabel("precision (share of alerts that are fraud)"); ax.set_title("Pooled out-of-fold precision-recall curves"); ax.legend(fontsize=8)
pooled = {k: average_precision_score(yy, o[m]) for k, o in oof.items()}
rep.fig(fig, "pooled_pr_curves", f"On {int(yy.sum())} pooled frauds the best curve is {max(pooled, key=pooled.get)} (AP {max(pooled.values()):.3f}); at recall 0.8 its precision is {np.interp(.8, precision_recall_curve(yy, oof[max(pooled, key=pooled.get)][m])[1][::-1], precision_recall_curve(yy, oof[max(pooled, key=pooled.get)][m])[0][::-1]):.2f}.", "2. Models on training data")

# %%
fig, ax = plt.subplots(figsize=(7, 5)); names_ = list(oof); M = np.array([[pd.Series(oof[a][m]).corr(pd.Series(oof[b][m]), method="spearman") for b in names_] for a in names_])
sns.heatmap(M, annot=True, fmt=".2f", cmap="Blues", xticklabels=[n.split(" (")[0] for n in names_], yticklabels=[n.split(" (")[0] for n in names_], ax=ax, vmin=0, vmax=1, cbar_kws={"label": "rank correlation of scores"})
ax.set_title("Do the models rank rows alike?"); plt.xticks(rotation=25, ha="right")
rep.fig(fig, "model_agreement", f"The models' row rankings agree at rank correlation {M[0,1]:.2f} (logistic vs forest), {M[1,2]:.2f} (forest vs boosting) and {M[0,2]:.2f} (logistic vs boosting); the isolation forest agrees least with {names_[int(np.argmin(M[3, :3]))].split(' (')[0].lower()} ({M[3, :3].min():.2f}).", "2. Models on training data")

# %%
rep.result("train_frauds_used", int(y.sum())); print("figures so far:", rep.count()); print(rep.res.get("features_used"), rep.res.get("final_imbalance_fix"), rep.res.get("lgbm_params"))

# %% [markdown]
# ## J. What part 2 decided
# * Models are compared on forward-chaining folds, reported as mean and fold sd, because a single fold holds only a few dozen frauds.
# * The decisions that came out of this notebook are printed above as verdicts and stored in `reports/results.json` so part 3 reads the same choices: the feature set, the imbalance fix and the tuned or default boosting settings.
# * The three supervised models and the isolation forest all go to the sealed test in part 3, together with SMOTE as the challenger to the chosen fix.
