# %% [markdown]
# # 2015 US flights, part 2: simple rules first, then models, on a validation that matches real use
#
# Part 1 asked the data questions. Now I build the predictors, always starting with the dumbest thing that could work, and I only keep a model feature if it earns its place.
#
# **Three questions, three targets**
# 1. **Late 15+ minutes** (yes or no): classification.
# 2. **Minutes late** with a range: quantile regression. I predict the 10th, 50th and 90th percentile, so the 10th-to-90th range should hold the true value about 80% of the time. "Interval coverage" is how often it really does.
# 3. **Cancelled** (yes or no): a rare event, with its own metrics.
#
# **How the validation matches real use**
# * **Train: January to September. Tune: October. Exam: November and December (not opened here).** An airline would train on the past and predict the coming weeks. So all my choices are made on October, with models trained on earlier months only.
# * **During experiments** I use 3 time-ordered folds inside the training months: train on months up to April, test May; up to June, test July; up to August, test September. Later months never train earlier ones.
# * **Scores are weighted** so the sample stands for all US flights (part 0).
#
# **Words I use**
# * **Pinball loss**: the error measure for a quantile prediction. Under-predicting the 90th percentile costs 9 times more than over-predicting it, so the number is minimised by the true percentile.
# * **Interval coverage**: the share of true values inside the predicted range. I aim for 80%.
# * **Conformal calibration**: take a held-out set, see how far real values fall outside the predicted ranges, and widen every range by that much. It fixes coverage without retraining.
# * **PR-AUC (average precision)**: for rare events. It is the area under the curve of precision against recall. A useless model scores the event rate.
# * **Recall at the top 1%**: flag the 1% of flights the model thinks riskiest. What share of all true cancellations is among them?

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from IPython.display import display, Markdown
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from scipy import stats
from reportkit import Report, stage
from data import SMOKE, SAMPLE, MODELS, HUBS
from features import prepare, FEATS, SCHEDULE, AIRPORT, CASCADE, GROUPS, CATS, rule_fit, rule_apply, rule_quantiles, rule_quantiles_apply, rule_scores
from models import (BASE, CV_CAP, FINAL_CAP, clf, quant, take, wauc, score, pinball, interval_stats, recall_at_top, month_folds, fit_clf, cv_clf, day_bootstrap, SEED)
pd.set_option("display.width", 170, "display.max_columns", 40)
sns.set_palette("deep")
rep = Report("/tmp/flights_smoke" if SMOKE else PROJ)
BLUE, RED, ORANGE, GREY, GREEN = "#4c78a8", "#c0504d", "#f58518", "#b0b0b0", "#59a14f"
MODELS.mkdir(exist_ok=True, parents=True)
CFG = {}
with stage("load", 900): df = prepare(pd.read_parquet(SAMPLE))
tr_all, tu_all = df[df.split == "train"], df[df.split == "tune"]
trv, tuv = tr_all[tr_all.valid], tu_all[tu_all.valid]
print(f"train {len(trv):,} landed flights, tune (October) {len(tuv):,}; fit cap per experiment {CV_CAP:,} rows, final cap {FINAL_CAP:,}")
assert df.loc[df.split == "exam", "MONTH"].min() >= 11 and trv.MONTH.max() <= 9 and tuv.MONTH.min() == 10     # the exam months are not touched in this notebook
W = lambda d: d.w

# %% [markdown]
# ## 1. The dumbest predictors first
# **Why:** a model that cannot beat a lookup table is not worth building. Each rule looks up the average late rate of a group in the training months and predicts it. A fancier rule has more groups. I smooth small groups toward the overall average, as if each group had 30 extra flights at that average.
#
# * R0 everybody gets the overall rate
# * R1 by scheduled hour; R2 by airline; R3 by departure airport; R4 by airline and hour; R5 by route (airport pair)
# * R6 airline and hour, plus a bump when the aircraft's previous leg is known to have left 30+ minutes late

# %%
rows = []
for k, (a, b) in enumerate(month_folds(df)):
    tr_, va_ = df[a & df.valid], df[b & df.valid]
    for n, p in rule_scores(tr_, va_).items(): rows.append({"rule": n, "fold": f"fold {k+1} (month {int(va_.MONTH.iloc[0])})", **score(va_.y15, p, va_.w)})
for n, p in rule_scores(trv, tuv).items(): rows.append({"rule": n, "fold": "October", **score(tuv.y15, p, tuv.w)})
rt_ = pd.DataFrame(rows)
tab = rt_.pivot(index="rule", columns="fold", values="auc"); tab["CV mean"] = tab.drop(columns="October").mean(axis=1); tab["CV std"] = tab.drop(columns=["October", "CV mean"]).std(axis=1)
tab.round(3)

# %%
order = tab.sort_values("October").index
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.barh(order, tab.loc[order, "October"], color=BLUE, label="October (tune)"); ax.errorbar(tab.loc[order, "CV mean"], range(len(order)), xerr=tab.loc[order, "CV std"], fmt="o", color=ORANGE, label="3-fold CV mean and spread", capsize=3)
ax.axvline(.5, color="k", lw=.8); ax.set_xlim(.45, tab.October.max() + .05); ax.set_xlabel("AUC for 'lands 15+ late' (weighted)"); ax.legend(fontsize=8); ax.set_title("Simple rules, ranked")
bestR = tab.October.idxmax(); best_rule_auc = float(tab.October.max())
for i, v in enumerate(tab.loc[order, "October"]): ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
rep.fig(fig, "rule_baselines", f"The best simple rule is '{bestR}' with AUC {best_rule_auc:.3f} on October (CV mean {tab.loc[bestR, 'CV mean']:.3f}). The overall-rate rule sits at {tab.loc['R0 overall rate', 'October']:.2f} as expected. Hour alone gives {tab.loc['R1 hour', 'October']:.3f}, airline alone {tab.loc['R2 airline', 'October']:.3f}, airport alone {tab.loc['R3 departure airport', 'October']:.3f}. This is the number a model has to beat.", "10. Baselines")
rep.result("best simple rule", bestR); rep.result("best simple rule AUC on tune month", round(best_rule_auc, 4))
CFG["best_rule"] = bestR

# %% [markdown]
# ## 2. Why not a random split? A direct measurement
# **Why:** a random split puts flights from the same day on both sides. They share storms and congestion. I train the same model twice with the same number of rows: once on random flights from January to September and tested on other random flights from those months, once on January to September and tested on October. The difference is optimism that would never show up in real use.

# %%
tvv = trv.copy(); idx = np.random.default_rng(SEED).permutation(len(tvv)); cut = int(.8 * len(tvv))
a_tr, a_te = tvv.iloc[idx[:cut]], tvv.iloc[idx[cut:]]
with stage("random split", 300):
    m_rand = fit_clf(a_tr, FEATS, cap=CV_CAP); p_rand = m_rand.predict_proba(a_te[FEATS])[:, 1]
    m_time = fit_clf(trv, FEATS, cap=CV_CAP); p_time = m_time.predict_proba(tuv[FEATS])[:, 1]
auc_rand, auc_time = wauc(a_te.y15, p_rand, a_te.w), wauc(tuv.y15, p_time, tuv.w)
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(["random 80/20\nsplit", "train Jan-Sep,\ntest October"], [auc_rand, auc_time], color=[ORANGE, BLUE])
for i, v in enumerate([auc_rand, auc_time]): ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
ax.set_ylim(.5, max(auc_rand, auc_time) + .04); ax.set_ylabel("AUC (weighted)"); ax.set_title("Same model, two ways to test it")
opt = auc_rand - auc_time
rep.fig(fig, "random_vs_time", f"The same model scores AUC {auc_rand:.3f} on random held-out flights and {auc_time:.3f} on October, a gap of {opt:+.3f}. {'The random split is the more generous test' if opt > 0 else 'On this run the random split is not more generous'}, and October is the question an airline actually asks.", "11. Validation")
rep.result("AUC random split minus time split", round(float(opt), 4))

# %% [markdown]
# ## 3. Which groups of features earn their place?
# **Three groups.** *Schedule*: time, route, airline, distance, holiday. *Airport state*: what departure delays and cancellations the same airport and airline showed in the two full hours before T-2h. *Aircraft chain*: the same plane's previous leg (only what was known at T-2h).
# **The ladder:** start with schedule alone, add one group at a time, and watch the 3-fold score. **The drop-one test:** from the full model remove one group at a time. **The cheat:** add `DEPARTURE_DELAY`, a leak, to show what leaking looks like next to honest scores.

# %%
def cvs(feats, **kw):
    with stage(f"cv {len(feats)} feats", 600): r = cv_clf(df, feats, **kw)
    return r
lad = {"schedule only": SCHEDULE, "+ airport state": SCHEDULE + AIRPORT, "+ aircraft chain": SCHEDULE + CASCADE, "all three groups": FEATS}
lres = {k: cvs(v) for k, v in lad.items()}
ladder = pd.DataFrame({k: v.auc for k, v in lres.items()}).T; ladder.columns = [f"month {int(m)}" for m in lres["all three groups"].val_month]
ladder["mean"] = ladder.mean(axis=1); ladder["std"] = ladder.drop(columns="mean").std(axis=1)
ladder.round(3)

# %%
fig, ax = plt.subplots(figsize=(9, 3.9)); x = np.arange(len(ladder))
ax.bar(x, ladder["mean"], yerr=ladder["std"], color=[GREY, ORANGE, RED, BLUE], capsize=4)
for i, k in enumerate(ladder.index):
    ax.plot([i] * 3, ladder.drop(columns=["mean", "std"]).loc[k], "k.", ms=5)
    top = max(ladder["mean"].iloc[i] + ladder["std"].iloc[i], ladder.drop(columns=["mean", "std"]).loc[k].max())      # label sits above the error bar and the fold dots
    ax.text(i, top + .003, f"{ladder['mean'].iloc[i]:.3f}", ha="center", va="bottom", fontsize=9)
ax.axhline(tab.loc[bestR, "CV mean"], color="k", ls="--", lw=1); ax.text(len(ladder) - .45, tab.loc[bestR, "CV mean"], f"best rule\n{tab.loc[bestR, 'CV mean']:.3f}", va="center", ha="left", fontsize=8); ax.set_xlim(-.6, len(ladder) + .4)      # the rule label sits in the right margin, clear of the bars
ax.set_xticks(x); ax.set_xticklabels(ladder.index); ax.set_ylim(.5, (ladder["mean"] + ladder["std"]).max() + .05); ax.set_ylabel("AUC, 3-fold time CV (dots: folds)"); ax.set_title("Adding feature groups one at a time")
gain_state = ladder.loc["+ airport state", "mean"] - ladder.loc["schedule only", "mean"]; gain_chain = ladder.loc["+ aircraft chain", "mean"] - ladder.loc["schedule only", "mean"]
gain_all = ladder.loc["all three groups", "mean"] - ladder.loc["schedule only", "mean"]
rep.fig(fig, "ladder", f"Schedule alone gives AUC {ladder.loc['schedule only','mean']:.3f}. Adding the airport state changes it by {gain_state:+.3f}, adding the aircraft chain by {gain_chain:+.3f}, and all three groups by {gain_all:+.3f}. The best simple rule scores {tab.loc[bestR,'CV mean']:.3f} on the same folds. Dots are the three folds; bars show the average with its spread.", "12. Feature groups")
rep.result("AUC schedule only (CV)", round(float(ladder.loc["schedule only", "mean"]), 4)); rep.result("AUC all groups (CV)", round(float(ladder.loc["all three groups", "mean"]), 4))
rep.result("gain from airport state (CV AUC)", round(float(gain_state), 4)); rep.result("gain from aircraft chain (CV AUC)", round(float(gain_chain), 4))

# %%
drop = {f"without {g}": [f for f in FEATS if f not in fs] for g, fs in GROUPS.items()}
dres = {k: cvs(v) for k, v in drop.items()}
dt = pd.DataFrame({k: v.auc for k, v in dres.items()}).T; dt["mean"] = dt.mean(axis=1)
full_m = ladder.loc["all three groups", "mean"]
fig, ax = plt.subplots(figsize=(8, 3.6)); loss = full_m - dt["mean"]
ax.barh(dt.index[::-1], loss[::-1], color=[BLUE if v >= 0 else RED for v in loss[::-1]]); ax.axvline(0, color="k", lw=.8)
for i, v in enumerate(loss[::-1]): ax.text(v, i, f" {v:+.4f}", va="center", fontsize=9)
ax.set_xlabel("AUC lost when the group is removed from the full model"); ax.set_title("Drop-one test")
big_g = loss.idxmax()
rep.fig(fig, "drop_one", f"Removing a group costs the full model: {', '.join(f'{k} {v:+.4f}' for k, v in loss.items())} AUC. The group the model misses most is '{big_g}'. Compare with the gains in the ladder above (airport state {gain_state:+.4f}, aircraft chain {gain_chain:+.4f}): where the drop-one cost is smaller than the ladder gain, another group carries part of the same information.", "12. Feature groups")

# %%
trv_c = trv.copy(); tuv_c = tuv.copy()
cheat = FEATS + ["DEPARTURE_DELAY"]
rc = []
for name, fs in {"honest, all 3 groups": FEATS, "cheat: + DEPARTURE_DELAY": cheat}.items():
    m = fit_clf(trv_c, fs, cap=CV_CAP); rc.append((name, wauc(tuv_c.y15, m.predict_proba(tuv_c[fs])[:, 1], tuv_c.w)))
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar([r[0] for r in rc], [r[1] for r in rc], color=[BLUE, RED])
for i, r in enumerate(rc): ax.text(i, r[1], f"{r[1]:.3f}", ha="center", va="bottom")
ax.set_ylim(.5, 1.02); ax.set_ylabel("AUC on October"); ax.set_title("What leaking looks like")
rep.fig(fig, "cheat_run", f"Adding the departure delay, a column that only exists after pushback, lifts October AUC from {rc[0][1]:.3f} to {rc[1][1]:.3f}. That jump is what a leak looks like in a report; nothing built on it would work at T-2h. All later results use only the honest feature set.", "12. Feature groups")
rep.result("AUC on tune month with a leaked column", round(float(rc[1][1]), 4)); rep.result("AUC on tune month, honest", round(float(rc[0][1]), 4))

# %% [markdown]
# ## 4. Models: a simple linear one and gradient boosting
# **Logistic regression** adds up weighted evidence on a straight scale. It gets the same features, empty cells filled with the median plus a marker column ("was it empty?"), hour as 24 separate switches (the hour curve is not a straight line), and the airline as switches.
# **Gradient boosting (LightGBM)** builds many small decision trees one after another, each fixing the mistakes of the last. It copes with empty cells, interactions and curves.

# %%
NUMF = [f for f in FEATS if f not in CATS]
def logit():
    num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    ct = ColumnTransformer([("num", num, NUMF), ("cat", OneHotEncoder(handle_unknown="ignore"), ["airline", "hour"])])
    return make_pipeline(ct, LogisticRegression(max_iter=300, C=0.5))
t = take(trv, CV_CAP)
with stage("logit", 600):
    lg = logit().fit(t[NUMF + ["airline", "hour"]].assign(airline=t.airline.astype(str)), t.y15)
    p_lg = lg.predict_proba(tuv[NUMF + ["airline", "hour"]].assign(airline=tuv.airline.astype(str)))[:, 1]
auc_lg = wauc(tuv.y15, p_lg, tuv.w)
m_gb = fit_clf(trv, FEATS, cap=CV_CAP); p_gb = m_gb.predict_proba(tuv[FEATS])[:, 1]; auc_gb = wauc(tuv.y15, p_gb, tuv.w)
cmp_ = pd.DataFrame({"model": [bestR, "Logistic regression", "Gradient boosting (LightGBM)"], "auc": [best_rule_auc, auc_lg, auc_gb],
                     "avg_precision": [tab.loc[bestR, "October"] * np.nan, score(tuv.y15, p_lg, tuv.w)["ap"], score(tuv.y15, p_gb, tuv.w)["ap"]],
                     "brier": [np.nan, score(tuv.y15, p_lg, tuv.w)["brier"], score(tuv.y15, p_gb, tuv.w)["brier"]]})
rr = rt_[(rt_.rule == bestR) & (rt_.fold == "October")].iloc[0]; cmp_.loc[0, ["avg_precision", "brier"]] = [rr.ap, rr.brier]
cmp_.round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); cl = [GREY, ORANGE, BLUE]
for a, c, lab in zip(ax, ["auc", "brier"], ["AUC (higher is better)", "Brier score (lower is better)"]):
    a.bar(range(3), cmp_[c], color=cl); a.set_xticks(range(3)); a.set_xticklabels(["best rule", "logistic", "boosting"]); a.set_title(lab)
    for i, v in enumerate(cmp_[c]): a.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
ax[0].set_ylim(.5, cmp_.auc.max() + .04)
rep.fig(fig, "model_compare", f"On October: best simple rule AUC {best_rule_auc:.3f}, logistic regression {auc_lg:.3f}, gradient boosting {auc_gb:.3f}. Brier score (the average squared error of the predicted chance; lower is better) is {cmp_.brier.iloc[0]:.3f}, {cmp_.brier.iloc[1]:.3f} and {cmp_.brier.iloc[2]:.3f}. Boosting beats the best rule by {auc_gb-best_rule_auc:+.3f} AUC.", "13. Models")
rep.result("tune AUC logistic regression", round(float(auc_lg), 4)); rep.result("tune AUC boosting", round(float(auc_gb), 4))

# %% [markdown]
# ## 5. Tuning on October, small grid
# **How many trees?** I train with a validation set and watch the score per tree. Too few trees under-fit, too many start to memorise. **Which tree size?** A small grid of two settings: `num_leaves` (how detailed a tree may get) and `min_child_samples` (the fewest flights allowed in a leaf, which stops trees chasing noise).

# %%
Xt, yt = take(trv, CV_CAP)[FEATS], take(trv, CV_CAP).y15
m_es = clf(n_estimators=BASE["n_estimators"] * 2); m_es.fit(Xt, yt, eval_set=[(tuv[FEATS], tuv.y15)], eval_metric=["auc", "binary_logloss"], eval_sample_weight=[tuv.w.to_numpy()])
ev_ = m_es.evals_result_["valid_0"]; ll = np.array(ev_["binary_logloss"]); au = np.array(ev_["auc"]); best_it = int(ll.argmin()) + 1
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7)); ax[0].plot(ll, color=BLUE); ax[0].axvline(best_it - 1, color=RED, ls="--"); ax[0].set_xlabel("number of trees"); ax[0].set_ylabel("weighted log loss on October"); ax[0].set_title("Prediction error as trees are added")
ax[1].plot(au, color=ORANGE); ax[1].axvline(best_it - 1, color=RED, ls="--"); ax[1].set_xlabel("number of trees"); ax[1].set_ylabel("weighted AUC on October"); ax[1].set_title("AUC as trees are added")
rep.fig(fig, "trees_curve", f"Log loss on October is lowest at {best_it} trees ({ll.min():.4f}), against {ll[-1]:.4f} after all {len(ll)} trees. AUC at the best point is {au[best_it-1]:.4f} and at the end {au[-1]:.4f}. I use {best_it} trees from here on.", "14. Tuning")
CFG["n_estimators"] = best_it

# %%
grid = [(nl, mc) for nl in (15, 63) for mc in (40, 200)] if SMOKE else [(nl, mc) for nl in (15, 31, 63) for mc in (40, 100, 300)]
gres = []
for nl, mc in grid:
    with stage(f"grid {nl} {mc}", 600):
        m = fit_clf(trv, FEATS, cap=CV_CAP, num_leaves=nl, min_child_samples=mc, n_estimators=best_it); gres.append((nl, mc, wauc(tuv.y15, m.predict_proba(tuv[FEATS])[:, 1], tuv.w)))
g_ = pd.DataFrame(gres, columns=["num_leaves", "min_child_samples", "auc"]); gp = g_.pivot(index="num_leaves", columns="min_child_samples", values="auc")
bi = g_.auc.idxmax(); CFG["num_leaves"], CFG["min_child_samples"] = int(g_.num_leaves[bi]), int(g_.min_child_samples[bi])
fig, ax = plt.subplots(figsize=(6.5, 3.6)); sns.heatmap(gp, annot=True, fmt=".4f", cmap="Blues", ax=ax, cbar=False); ax.set_title("October AUC for each setting")
spread = g_.auc.max() - g_.auc.min()
rep.fig(fig, "tuning_grid", f"Best setting: {CFG['num_leaves']} leaves, at least {CFG['min_child_samples']} flights per leaf, AUC {g_.auc.max():.4f}. The worst setting scores {g_.auc.min():.4f}, so tuning moves AUC by {spread:.4f} in total. {'A gap this small means the model is not very sensitive to these settings.' if spread < 0.005 else 'The settings matter.'}", "14. Tuning")
rep.result("tuned num_leaves", CFG["num_leaves"]); rep.result("tuned min_child_samples", CFG["min_child_samples"]); rep.result("tuned number of trees", best_it)
BEST = dict(num_leaves=CFG["num_leaves"], min_child_samples=CFG["min_child_samples"], n_estimators=best_it)

# %%
sizes = [int(CV_CAP * f) for f in (.05, .15, .4, 1.0)] if not SMOKE else [300, 900, 1800, 3000]
big = take(trv, FINAL_CAP * 2)
lc = []
for n in sizes + ([FINAL_CAP] if FINAL_CAP > sizes[-1] else []):
    n_ = min(n, len(big)); s_ = big.sample(n_, random_state=SEED)
    m = clf(**BEST).fit(s_[FEATS], s_.y15); lc.append((n_, wauc(tuv.y15, m.predict_proba(tuv[FEATS])[:, 1], tuv.w)))
lc = pd.DataFrame(lc, columns=["n", "auc"])
fig, ax = plt.subplots(figsize=(7, 3.7)); ax.plot(lc.n, lc.auc, "o-", color=BLUE); ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("October AUC"); ax.set_title("Does more data help?")
last_gain = lc.auc.iloc[-1] - lc.auc.iloc[-2]
rep.fig(fig, "learning_curve", f"With {lc.n.iloc[0]:,} training rows the October AUC is {lc.auc.iloc[0]:.4f}; with {lc.n.iloc[-1]:,} rows it is {lc.auc.iloc[-1]:.4f}. The last step ({lc.n.iloc[-2]:,} to {lc.n.iloc[-1]:,} rows) changes AUC by {last_gain:+.4f}, which says {'more rows would still help a little' if last_gain > 0.002 else 'more rows would add very little'}.", "14. Tuning")
rep.result("AUC gain from the last doubling of training rows", round(float(last_gain), 4))

# %% [markdown]
# ## 6. Sample weights: fit with them or only score with them?
# The weights make hub flights count once and other flights 20 times. **Fit weighted** means the model also cares 20 times more about getting the many small-airport flights right. **Fit unweighted** treats every sample row equally, so the model is better informed about hubs (more rows per real flight). Both are scored with weights, because that is what stands for all US flights. I also score on the hub rows and the non-hub rows separately.

# %%
mu = fit_clf(trv, FEATS, cap=CV_CAP, **BEST); mw = fit_clf(trv, FEATS, w="w", cap=CV_CAP, **BEST)
hubm = tuv.origin.astype(str).isin(HUBS).to_numpy()
wres = {}
for name, m in {"fit unweighted": mu, "fit weighted": mw}.items():
    p = m.predict_proba(tuv[FEATS])[:, 1]
    wres[name] = {"all flights": wauc(tuv.y15, p, tuv.w), "hub departures": wauc(tuv.y15[hubm], p[hubm], tuv.w[hubm]), "other departures": wauc(tuv.y15[~hubm], p[~hubm], tuv.w[~hubm])}
wr_ = pd.DataFrame(wres)
fig, ax = plt.subplots(figsize=(8, 3.8)); wr_.plot.bar(ax=ax, rot=0, color=[BLUE, ORANGE]); ax.set_ylim(.5, wr_.values.max() + .04); ax.set_ylabel("AUC on October"); ax.set_title("Fitting with and without the sample weights")
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8)
use_w = bool(wr_.loc["all flights", "fit weighted"] > wr_.loc["all flights", "fit unweighted"]); CFG["fit_weighted"] = use_w
rep.fig(fig, "weights_fit", f"Scored over all US flights the weighted fit gives AUC {wr_.loc['all flights','fit weighted']:.4f} and the unweighted fit {wr_.loc['all flights','fit unweighted']:.4f}. On hub departures: {wr_.loc['hub departures','fit weighted']:.4f} against {wr_.loc['hub departures','fit unweighted']:.4f}. On other departures: {wr_.loc['other departures','fit weighted']:.4f} against {wr_.loc['other departures','fit unweighted']:.4f}. I use the {'weighted' if use_w else 'unweighted'} fit from here on.", "15. Sample weights")
rep.result("final fit uses sample weights", use_w)
FITW = "w" if use_w else None

# %% [markdown]
# ## 7. Where does the cascade information help?
# The aircraft's previous leg is only visible for part of the flights at T-2h (part 1). I split October flights by what was visible and compare the model with the best rule inside each slice.

# %%
mfin = fit_clf(trv, FEATS, w=FITW, cap=CV_CAP, **BEST); pfin = mfin.predict_proba(tuv[FEATS])[:, 1]
rs_ = rule_scores(trv, tuv)[bestR]
slice_ = np.where(tuv.prev_arr_delay.notna(), "previous leg landed", np.where(tuv.prev_dep_delay.notna(), "previous leg airborne", np.where(tuv.slack.notna(), "previous leg not yet flown", "no previous leg known")))
sl = pd.DataFrame([{"slice": s, "n": int((slice_ == s).sum()), "model": wauc(tuv.y15[slice_ == s], pfin[slice_ == s], tuv.w[slice_ == s]), "rule": wauc(tuv.y15[slice_ == s], rs_[slice_ == s], tuv.w[slice_ == s])} for s in pd.unique(slice_)])
sl = sl[sl.n > (30 if not SMOKE else 5)].sort_values("n", ascending=False)
fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(sl)); ax.bar(x - .2, sl.rule, .4, color=GREY, label="best simple rule"); ax.bar(x + .2, sl.model, .4, color=BLUE, label="boosting model")
ax.set_xticks(x); ax.set_xticklabels([f"{s}\n({n:,} rows)" for s, n in zip(sl.slice, sl.n)], fontsize=8); ax.set_ylim(.5, max(sl.model.max(), sl.rule.max()) + .04); ax.set_ylabel("AUC on October"); ax.legend(); ax.set_title("What was known about the aircraft at T-2h")
sl["gain"] = sl.model - sl.rule; bs = sl.loc[sl.gain.idxmax()]
rep.fig(fig, "chain_slices", f"The model's edge over the rule is largest when '{bs.slice}' ({bs.gain:+.3f} AUC) and smallest when '{sl.loc[sl.gain.idxmin(), 'slice']}' ({sl.gain.min():+.3f}). The cascade only helps where the previous leg's state is visible by T-2h.", "16. Where the model helps")

# %% [markdown]
# ## 8. Minutes late, with a range
# I predict the 10th, 50th and 90th percentile of arrival delay. **Baseline:** the same airline-by-hour table, now holding those three percentiles. **Model:** one boosting model per percentile. **Test:** pinball loss (lower is better) and coverage of the 10th-to-90th range. October is split by date: **1 to 15 October (called tune-A)** judges the models, **16 to 31 October (tune-B)** calibrates the range widths.

# %%
QS = (0.1, 0.5, 0.9)
tuA, tuB = tuv[tuv.DAY <= 15], tuv[tuv.DAY > 15]
qt = rule_quantiles(trv, ["airline", "hour"]); q_rule = rule_quantiles_apply(tuA, qt, ["airline", "hour"])
qm = {}
for q in QS:
    with stage(f"quantile {q}", 900):
        qm[q] = quant(q, num_leaves=BEST["num_leaves"], min_child_samples=BEST["min_child_samples"], n_estimators=BEST["n_estimators"]).fit(take(trv, CV_CAP)[FEATS], take(trv, CV_CAP).late_min, sample_weight=None if FITW is None else take(trv, CV_CAP)[FITW])
q_mod = np.column_stack([qm[q].predict(tuA[FEATS]) for q in QS])
pin = pd.DataFrame({"rule table": [pinball(tuA.late_min, q_rule[:, i], q, tuA.w) for i, q in enumerate(QS)], "boosting": [pinball(tuA.late_min, np.sort(q_mod, axis=1)[:, i], q, tuA.w) for i, q in enumerate(QS)]}, index=[f"q{int(q*100)}" for q in QS])
cov_rule = interval_stats(tuA.late_min, q_rule[:, 0], q_rule[:, 2], tuA.w); q_mod = np.sort(q_mod, axis=1); cov_mod = interval_stats(tuA.late_min, q_mod[:, 0], q_mod[:, 2], tuA.w)
pin.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7)); pin.plot.bar(ax=ax[0], rot=0, color=[GREY, BLUE]); ax[0].set_ylabel("pinball loss (lower is better)"); ax[0].set_title("Error of each percentile prediction")
ax[1].bar(["rule table", "boosting"], [100 * cov_rule["coverage"], 100 * cov_mod["coverage"]], color=[GREY, BLUE]); ax[1].axhline(80, color=RED, ls="--"); ax[1].set_ylabel("% of flights inside the 10th-90th range"); ax[1].set_title("Coverage (target: dashed line, 80%)")
for i, (c, w_) in enumerate([(cov_rule["coverage"], cov_rule["width"]), (cov_mod["coverage"], cov_mod["width"])]): ax[1].text(i, 100 * c - 4, f"{100*c:.1f}%\nwidth {w_:.0f} min", ha="center", va="top", fontsize=8, color="white", fontweight="bold")
ax[1].set_ylim(0, 105)
better = (pin["boosting"] < pin["rule table"]).sum()
rep.fig(fig, "quantile_scores", f"On 1-15 October the boosting percentiles have lower pinball loss than the rule table in {better} of 3 cases (median: {pin.loc['q50','boosting']:.2f} against {pin.loc['q50','rule table']:.2f}). The 10th-90th range covers {100*cov_mod['coverage']:.1f}% of flights for boosting (average width {cov_mod['width']:.0f} minutes) and {100*cov_rule['coverage']:.1f}% for the rule table ({cov_rule['width']:.0f} minutes); the target is 80%.", "17. Minutes late")
rep.result("tune-A coverage of 10-90 range, boosting %", round(100 * cov_mod["coverage"], 2)); rep.result("tune-A width of 10-90 range, boosting (min)", round(cov_mod["width"], 1))

# %%
qB = np.sort(np.column_stack([qm[q].predict(tuB[FEATS]) for q in QS]), axis=1)
E = np.maximum(qB[:, 0] - tuB.late_min.to_numpy(), tuB.late_min.to_numpy() - qB[:, 2]); n_ = len(E)
alpha = 0.2; lvl = min(1.0, np.ceil((n_ + 1) * (1 - alpha)) / n_); qhat = float(np.quantile(E, lvl))
lo_c, hi_c = q_mod[:, 0] - qhat, q_mod[:, 2] + qhat; cov_c = interval_stats(tuA.late_min, lo_c, hi_c, tuA.w)
CFG["cqr_offset"] = qhat
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); ax[0].hist(np.clip(E, -60, 120), bins=60, color=BLUE); ax[0].axvline(qhat, color=RED, ls="--"); ax[0].set_xlabel("minutes outside the range (negative = inside), 16-31 Oct"); ax[0].set_ylabel("flights"); ax[0].set_title("Calibration scores")
ax[1].bar(["before", "after"], [100 * cov_mod["coverage"], 100 * cov_c["coverage"]], color=[GREY, BLUE]); ax[1].axhline(80, color=RED, ls="--"); ax[1].set_ylabel("coverage on 1-15 October (%)"); ax[1].set_ylim(0, 105); ax[1].set_title("Calibration on 16-31 October, test on 1-15")
for i, (c, w_) in enumerate([(cov_mod["coverage"], cov_mod["width"]), (cov_c["coverage"], cov_c["width"])]): ax[1].text(i, 100 * c - 4, f"{100*c:.1f}%\nwidth {w_:.0f} min", ha="center", va="top", fontsize=8, color="white", fontweight="bold")
rep.fig(fig, "conformal", f"The calibration set says the ranges need to move by {qhat:+.1f} minutes on each side to reach 80% coverage ({'widen' if qhat > 0 else 'tighten'}). On the other half of October, coverage goes from {100*cov_mod['coverage']:.1f}% to {100*cov_c['coverage']:.1f}% and the average width from {cov_mod['width']:.0f} to {cov_c['width']:.0f} minutes. The model is fit on January-September only; the offset uses 16-31 October, which the evaluation half never sees.", "17. Minutes late")
rep.result("conformal offset (minutes per side)", round(qhat, 2)); rep.result("tune-A coverage after calibration %", round(100 * cov_c["coverage"], 2))

# %%
hr = tuA.assign(inside=((tuA.late_min >= lo_c) & (tuA.late_min <= hi_c)).astype(float), wid=hi_c - lo_c)
bh = hr[hr.hour >= 5].groupby("hour").apply(lambda g: pd.Series({"coverage": np.average(g.inside, weights=g.w), "width": np.average(g.wid, weights=g.w), "n": len(g)})); bh = bh[bh.n >= (10 if not SMOKE else 3)]
fig, ax = plt.subplots(figsize=(10, 3.8)); ax2 = ax.twinx(); ax2.bar(bh.index, bh.width, color=GREY, alpha=.35); ax2.set_ylabel("average range width (minutes, bars)"); ax2.grid(False)
ax.plot(bh.index, 100 * bh.coverage, "o-", color=BLUE); ax.axhline(80, color=RED, ls="--"); ax.set_zorder(2); ax.patch.set_visible(False); ax.set_xlabel("scheduled departure hour"); ax.set_ylabel("coverage on 1-15 October (%)"); ax.set_title("Coverage and width through the day")
rep.fig(fig, "coverage_by_hour", f"After calibration, coverage by hour of day runs from {100*bh.coverage.min():.0f}% to {100*bh.coverage.max():.0f}% (target 80%). Ranges average {bh.width.min():.0f} minutes wide at their narrowest hour and {bh.width.max():.0f} at their widest.", "17. Minutes late")

# %%
sm = tuA.assign(lo=lo_c, hi=hi_c, med=q_mod[:, 1]).sample(min(70, len(tuA)), random_state=SEED).sort_values("med")
fig, ax = plt.subplots(figsize=(11, 4)); x = np.arange(len(sm))
inside = (sm.late_min >= sm.lo) & (sm.late_min <= sm.hi)
ax.vlines(x, sm.lo.clip(-60, 300), sm.hi.clip(-60, 300), color=GREY, lw=3); ax.plot(x, sm.med, "_", color=BLUE, ms=8); ax.scatter(x, sm.late_min.clip(-60, 300), c=np.where(inside, GREEN, RED), s=16, zorder=3)
ax.set_xlabel("70 random flights from 1-15 October, sorted by predicted median"); ax.set_ylabel("minutes late (clipped -60 to 300)"); ax.set_title("Predicted range (grey bar), predicted median (blue), actual (green inside, red outside)")
rep.fig(fig, "fan_chart", f"In this random draw of {len(sm)} flights, {int(inside.sum())} ({100*inside.mean():.0f}%) landed inside their predicted range. Rank correlation of predicted median and range width in this draw is {stats.spearmanr(sm.med, sm.hi - sm.lo)[0]:+.2f}.", "17. Minutes late")

# %% [markdown]
# ## 9. Cancellations: a rare event with its own scoreboard
# **Why separate:** only about 1 in 100 flights is cancelled, and winter storms produce most of them (part 1). A model that says "nothing is cancelled" is right 99% of the time and useless. So I score with PR-AUC and with the number an operations team feels: **of all real cancellations, how many sit among the 1% (or 5%) of flights we watch most closely?**
# **Validation for this question only:** storms are few and in winter, so a forward-only scheme would never test on one. I use month-blocked folds: hold out February, then July, then September, train on the other January-September months. The exam in part 3 is still forward in time (November-December).
# **A stated assumption:** the airport's cancellations of earlier-scheduled flights count as known at T-2h (airlines announce cancellations before the scheduled departure).

# %%
tc = df[df.split == "train"].copy()
cfolds = [(tc.MONTH != m, tc.MONTH == m) for m in (2, 7, 9)]
def canc_rules(train, test):
    o, _ = rule_fit(train, ["origin"], target="canc"); a, g0 = o, train.canc.mean()
    return {"overall rate": np.full(len(test), g0), "departure airport rate": rule_apply(test, o, g0, ["origin"]),
            "cancelled share of today's earlier flights": test.origin_cancel_today.fillna(0).to_numpy() + 1e-6 * rule_apply(test, o, g0, ["origin"]),
            "cancelled share, last 2 hours": test.origin_cancel_2h.fillna(0).to_numpy() + 1e-6 * rule_apply(test, o, g0, ["origin"])}
crow, preds = [], {}
for k, (a, b) in enumerate(cfolds):
    tr_, va_ = tc[a], tc[b]
    sc = canc_rules(tr_, va_)
    with stage("cancel fold", 600):
        mm = clf(**{**BEST, "n_estimators": BEST["n_estimators"]}).fit(take(tr_, CV_CAP)[FEATS], take(tr_, CV_CAP).canc)
        sc["boosting (all features)"] = mm.predict_proba(va_[FEATS])[:, 1]
        m2 = clf(**BEST).fit(take(tr_, CV_CAP)[[f for f in FEATS if f not in AIRPORT]], take(tr_, CV_CAP).canc)
        sc["boosting (no airport state)"] = m2.predict_proba(va_[[f for f in FEATS if f not in AIRPORT]])[:, 1]
    for n, p in sc.items():
        s_ = score(va_.canc, p, va_.w); crow.append({"model": n, "fold": f"held out month {int(va_.MONTH.iloc[0])}", **s_, "rec1": recall_at_top(va_.canc.to_numpy(), p, .01), "rec5": recall_at_top(va_.canc.to_numpy(), p, .05)})
        preds.setdefault(n, []).append((va_.canc.to_numpy(), p, va_.w.to_numpy()))
ct = pd.DataFrame(crow); cs = ct.groupby("model")[["auc", "ap", "rec1", "rec5", "base"]].mean().sort_values("ap")
cs.round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); cols = [GREY if "boosting" not in m else (BLUE if "all" in m else ORANGE) for m in cs.index]
ax[0].barh(cs.index, cs.ap, color=cols); ax[0].axvline(cs.base.mean(), color=RED, ls="--"); ax[0].set_xlabel("PR-AUC (average over 3 held-out months; dashed: event rate)"); ax[0].set_title("Cancellation: how well does it rank?")
w_ = .4; x = np.arange(len(cs)); ax[1].barh(x - w_ / 2, 100 * cs.rec1, w_, color=BLUE, label="watch the riskiest 1%"); ax[1].barh(x + w_ / 2, 100 * cs.rec5, w_, color=ORANGE, label="watch the riskiest 5%")
ax[1].set_yticks(x); ax[1].set_yticklabels([]); ax[1].set_xlabel("% of all cancellations caught"); ax[1].legend(fontsize=8); ax[1].set_title("What an operations team catches")
mb = cs.ap.idxmax()
rep.fig(fig, "cancel_scores", f"Event rate in the held-out months: {100*cs.base.mean():.2f}%. The best method by PR-AUC is '{mb}' ({cs.loc[mb,'ap']:.3f}); watching its riskiest 1% of flights catches {100*cs.loc[mb,'rec1']:.0f}% of cancellations, and the riskiest 5% catches {100*cs.loc[mb,'rec5']:.0f}%. A random pick of 1% would catch about 1%. Model without airport state: PR-AUC {cs.loc['boosting (no airport state)','ap']:.3f}.", "18. Cancellations")
rep.result("cancellation PR-AUC best method (blocked CV)", round(float(cs.ap.max()), 4)); rep.result("cancellation recall at riskiest 1% (blocked CV)", round(float(cs.loc[mb, "rec1"]), 4)); rep.result("cancellation best method", mb)
CFG["cancel_best"] = mb

# %%
yy = np.concatenate([p[0] for p in preds["boosting (all features)"]]); pp = np.concatenate([p[1] for p in preds["boosting (all features)"]]); ww = np.concatenate([p[2] for p in preds["boosting (all features)"]])
pr, rc_, _ = precision_recall_curve(yy, pp, sample_weight=ww)
rule_best = "cancelled share of today's earlier flights"; y2 = np.concatenate([p[0] for p in preds[rule_best]]); p2 = np.concatenate([p[1] for p in preds[rule_best]]); w2 = np.concatenate([p[2] for p in preds[rule_best]])
pr2, rc2, _ = precision_recall_curve(y2, p2, sample_weight=w2)
dec = pd.qcut(pd.Series(pp).rank(method="first"), 10, labels=False)
dd = pd.DataFrame({"d": dec, "y": yy, "w": ww}).groupby("d").apply(lambda g: np.average(g.y, weights=g.w))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); ax[0].plot(rc_, pr, color=BLUE, label="boosting"); ax[0].plot(rc2, pr2, color=GREY, label="today's share rule"); ax[0].axhline(np.average(yy, weights=ww), color=RED, ls="--", lw=1); ax[0].set_xlabel("recall (share of cancellations found)"); ax[0].set_ylabel("precision"); ax[0].legend(); ax[0].set_title("Precision against recall (pooled held-out months)")
ax[1].bar(range(1, 11), 100 * dd.values, color=BLUE); ax[1].set_yscale("symlog", linthresh=.1); ax[1].set_xlabel("risk decile (10 = riskiest tenth of flights)"); ax[1].set_ylabel("% actually cancelled"); ax[1].set_title("Actual cancellation rate by predicted risk")
rep.fig(fig, "cancel_pr_deciles", f"In the riskiest tenth of flights {100*dd.iloc[-1]:.2f}% were cancelled, against {100*dd.iloc[0]:.3f}% in the safest tenth. The riskiest decile holds {100*(dd.iloc[-1]*1)/dd.sum():.0f}% of the sum of decile rates, so the ranking concentrates cancellations strongly.", "18. Cancellations")

# %%
mimp = clf(**BEST).fit(take(tc, CV_CAP)[FEATS], take(tc, CV_CAP).canc)
imp = pd.Series(mimp.booster_.feature_importance(importance_type="gain"), index=FEATS).sort_values(); imp = imp / imp.sum()
gcol = {f: c for c, fs in zip([BLUE, ORANGE, RED], GROUPS.values()) for f in fs}
fig, ax = plt.subplots(figsize=(8, 5.2)); ax.barh(imp.index, 100 * imp.values, color=[gcol[f] for f in imp.index]); ax.set_xlabel("% of total gain in the cancellation model (blue schedule, orange airport state, red chain)"); ax.set_title("What the cancellation model uses")
rep.fig(fig, "cancel_importance", f"The seven airport-state features take {100*imp[[f for f in AIRPORT]].sum():.0f}% of the gain; schedule features {100*imp[[f for f in SCHEDULE]].sum():.0f}%; chain features {100*imp[[f for f in CASCADE]].sum():.0f}%. The single largest is {imp.idxmax()} ({100*imp.max():.0f}%).", "18. Cancellations")

# %% [markdown]
# ## 10. Save what part 3 needs
# Settings go to `data/models/config.json`, the three quantile models and the cancellation model to `data/models/`. Part 3 refits the classifier on January-October with these settings, then opens the exam once.

# %%
joblib.dump({q: qm[q] for q in QS}, MODELS / "quantile_models.joblib")
CFG.update({"best_params": BEST, "fit_weighted": use_w, "cap_cv": CV_CAP, "cap_final": FINAL_CAP})
(MODELS / "config.json").write_text(json.dumps(CFG, indent=1, default=float))
print(json.dumps(CFG, indent=1, default=float)); print("figures so far:", rep.count())
