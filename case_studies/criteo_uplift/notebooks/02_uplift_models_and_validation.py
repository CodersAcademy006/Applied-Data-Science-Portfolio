# %% [markdown]
# # Criteo uplift, part 2: building uplift models by hand and checking them honestly
#
# **The problem with the usual yardsticks.** A user is either shown the ad or not. We never see the same person in both worlds, so no row carries the true uplift. There is no "correct answer" column to compare a prediction with, which means accuracy, AUC and RMSE of an uplift number cannot be computed. What can be measured is a *group* effect: take the users a model ranks highest, and compare treated and control users inside that group.
#
# **How models are judged here: the Qini curve.** Rank users from highest to lowest predicted uplift. For each share k of users (top k), the Qini curve shows how many extra outcomes per user in the whole population we get if only that top k is shown the ad, measured by treated-versus-control inside the top k. A diagonal line is what random targeting gives. The area between the curve and the diagonal is the **AUUC** (area under the uplift curve, here as extra visits per 1,000 users averaged over every possible budget). Bigger is better, zero is no better than random.
#
# **Models built by hand (no uplift library)**
# * **T-learner**: one model for treated users, one for control users; uplift = difference of their predicted chances.
# * **S-learner**: one model that gets the treatment flag as an extra input; uplift = prediction with the flag on minus off. A second version is a logistic model with every flag-times-feature interaction written out.
# * **Class transformation**: relabel each user as 1 if (treated and outcome) or (control and no outcome), weight to undo the 85/15 split; one model on that label gives uplift directly.
# * **X-learner**: T-learner first, then turn each user's observed outcome into an estimated individual effect, fit models on those, blend with the treated share as weight.
# * **Baselines**: random, the best single raw feature, and the tempting mistake of ranking by "who visits anyway".
#
# **Validation that matches real use.** Out-of-fold scores: every user is scored by a model that never saw them (3 folds, stratified by treatment and outcome). All of this uses the development half only. The exam half is sealed until notebook 3.
#
# **Honest limit.** The tuning grid below was chosen on development folds, so the fold scores after it are slightly optimistic. The exam in notebook 3 removes that bias.

# %%
import sys, os, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from reportkit import Report, stage
from data import SMOKE, OUT, FEATS, dev
from uplift import *
from viz import qini_plot, forest, decile_bars, COL
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT); SEC = "2. Uplift models and validation"
with stage("load", 600): df = dev()
TUNE_N = min(int(os.environ.get("CRITEO_TUNE_N", 300_000)), len(df)); SMALL_N = min(150_000, TUNE_N)
rng = np.random.default_rng(SEED)
tn = rng.choice(len(df), TUNE_N, replace=False)
X = df.loc[tn, FEATS].to_numpy(np.float32); y = df.visit.to_numpy()[tn]; t = df.treatment.to_numpy()[tn]; yc = df.conversion.to_numpy()[tn]
X_all, y_all, t_all = df[FEATS].to_numpy(np.float32), df.visit.to_numpy(), df.treatment.to_numpy()
fl = folds(t, y, 3)
ate = effect(y, t)["diff"]
print(f"{len(df):,} development rows; tuning and comparison on a fixed random {TUNE_N:,} of them; plain visit effect there {ate:+.3%}")
K = 1000  # AUUC is shown as extra visits per 1,000 users

# %% [markdown]
# ## 1. Baselines, and why accuracy is the wrong yardstick

# %%
with stage("baselines", 900):
    OOF = {}
    OOF["Random"] = oof_scores(lambda: RandomScore(1), X, y, t, fl)
    OOF["Best single feature"] = oof_scores(lambda: SingleFeature(FEATS), X, y, t, fl)
    OOF["Response model"] = oof_scores(lambda: ResponseModel(), X, y, t, fl)
pick = [SingleFeature(FEATS).fit(X[tr], y[tr], t[tr]) for tr, _ in fl]
print("single feature picked in each fold:", [(m.f, m.s) for m in pick])
resp_p = OOF["Response model"][0]
acc_never = 1 - y.mean(); acc_resp = ((resp_p >= .5) == (y == 1)).mean(); auc_resp = roc_auc_score(y, resp_p)
a_resp = auuc_of(y, t, resp_p) * K; a_rand = auuc_of(y, t, OOF["Random"][0]) * K; sd_resp = OOF["Response model"][1].std() * K
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].bar(["predict nobody\nvisits", "response model\n(at 0.5)"], [acc_never * 100, acc_resp * 100], color=["#bab0ac", "#4c78a8"]); ax[0].set_ylim(80, 100.5); ax[0].set_ylabel("accuracy (%)"); ax[0].set_title("Accuracy")
ax[1].bar(["response model\nAUC"], [auc_resp], color="#4c78a8"); ax[1].axhline(.5, color="k", ls="--"); ax[1].set_ylim(.4, 1); ax[1].set_title("Predicting visits")
ax[2].bar(["random", "response model"], [a_rand, a_resp], color=["#bab0ac", "#e45756"]); ax[2].axhline(0, color="k", lw=1); ax[2].set_ylabel("AUUC (extra visits per 1,000 users)"); ax[2].set_title("Finding users the ad changes")
rep.fig(fig, "accuracy_is_meaningless", f"Saying 'nobody visits' is {acc_never:.1%} accurate and the response model at 0.5 reaches {acc_resp:.1%}, so accuracy cannot tell models apart. The response model predicts who visits well (AUC {auc_resp:.3f}) and scores AUUC {a_resp:.2f} per 1,000 users against {a_rand:.2f} for random (fold spread {sd_resp:.2f}). {'Predicting who visits does not carry over to finding who the ad changes.' if a_resp - a_rand < 2 * sd_resp else 'Its ranking happens to carry some uplift signal here, but the accuracy and AUC numbers say nothing about that, only the Qini curve does.'}", SEC)

# %%
curves = {k: qini(y, t, rank_order(v[0])) for k, v in OOF.items()}
fig, ax = plt.subplots(figsize=(7, 4.6)); qini_plot(ax, {k: v for k, v in curves.items() if k != "Random"}, "Baselines: three ways to rank users")
sf = OOF["Best single feature"][1].mean() * K
rep.fig(fig, "qini_baselines", f"Out-of-fold Qini curves. The response model ends at the same total as everything else (the plain effect) but its curve sits at AUUC {a_resp:.2f}; the best single raw feature scores {sf:.2f} per 1,000 users. Random is {a_rand:.2f}, as it must be.", SEC)
rep.result("AUUC per 1000 random", a_rand); rep.result("AUUC per 1000 response model", a_resp)

# %% [markdown]
# ## 2. Tuning (small grid, 3-fold, T-learner)
# Outcomes are rare, so models that are too flexible fit noise. I try three values of minimum users per leaf (bigger = calmer) and three tree sizes, on a smaller random part of the tuning rows, and keep the best average AUUC. The winner is then used for every boosted learner below.

# %%
sm = rng.choice(TUNE_N, SMALL_N, replace=False); Xs_, ys_, ts_ = X[sm], y[sm], t[sm]; fls = folds(ts_, ys_, 3)
leafs, nodes = [50, 200, 800], [7, 15, 31]; grid = np.zeros((3, 3)); gsd = np.zeros((3, 3))
with stage("tuning", 1200):
    for i, lf in enumerate(leafs):
        for j, nd in enumerate(nodes):
            _, per = oof_scores(lambda: TLearner(min_samples_leaf=lf, max_leaf_nodes=nd), Xs_, ys_, ts_, fls); grid[i, j], gsd[i, j] = per.mean() * K, per.std() * K
bi, bj = np.unravel_index(grid.argmax(), grid.shape); BEST = dict(min_samples_leaf=leafs[bi], max_leaf_nodes=nodes[bj])
fig, ax = plt.subplots(figsize=(5.6, 4)); im = ax.imshow(grid, cmap="viridis"); ax.grid(False); plt.colorbar(im, label="AUUC (extra visits per 1,000 users)")
ax.set_xticks(range(3)); ax.set_xticklabels(nodes); ax.set_yticks(range(3)); ax.set_yticklabels(leafs); ax.set_xlabel("max leaves per tree"); ax.set_ylabel("min users per leaf")
for i in range(3):
    for j in range(3): ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="w" if grid[i, j] < grid.mean() else "k", fontsize=9)
rep.fig(fig, "tuning_grid", f"Best setting: {BEST['min_samples_leaf']} users per leaf and {BEST['max_leaf_nodes']} leaves, AUUC {grid.max():.2f} per 1,000 users. The whole grid spans {grid.min():.2f} to {grid.max():.2f}, against a fold-to-fold spread of about {gsd.mean():.2f}, so {'the choice matters more than fold noise' if grid.max() - grid.min() > gsd.mean() else 'most settings are within fold noise of each other'}.", SEC)
rep.result("tuned gb params", json.dumps(BEST))

# %% [markdown]
# ## 3. The five learners, out of fold

# %%
MAKE = {"T-learner": lambda: TLearner(**BEST), "S-learner": lambda: SLearner(**BEST), "S-logistic": lambda: SLogit(),
        "Class transform": lambda: ClassTransform(**BEST), "X-learner": lambda: XLearner(**BEST)}
P1, P0 = np.zeros(len(y)), np.zeros(len(y)); per_T = []
with stage("learners", 3000):
    for tr, va in fl:   # T-learner by hand so p1 and p0 are kept for later figures
        m = MAKE["T-learner"]().fit(X[tr], y[tr], t[tr]); P1[va], P0[va] = m.parts(X[va]); per_T.append(auuc_of(y[va], t[va], P1[va] - P0[va]))
    OOF["T-learner"] = (P1 - P0, np.array(per_T))
    for k in ("S-learner", "S-logistic", "Class transform", "X-learner"): OOF[k] = oof_scores(MAKE[k], X, y, t, fl)
names = ["Random", "Best single feature", "Response model", "T-learner", "S-learner", "S-logistic", "Class transform", "X-learner"]
cv = pd.DataFrame({k: {"AUUC mean": OOF[k][1].mean() * K, "AUUC std": OOF[k][1].std() * K, "AUUC pooled": auuc_of(y, t, OOF[k][0]) * K} for k in names}).T
display(cv.round(3))
LEARN = ["T-learner", "S-learner", "S-logistic", "Class transform", "X-learner"]
winner = cv.loc[LEARN, "AUUC mean"].idxmax(); runner = cv.loc[LEARN, "AUUC mean"].drop(winner).idxmax()
gap = cv.loc[winner, "AUUC mean"] - cv.loc[runner, "AUUC mean"]

# %%
fig, ax = plt.subplots(figsize=(7.4, 4.7)); qini_plot(ax, {k: curves[k] if k in curves else qini(y, t, rank_order(OOF[k][0])) for k in ["Best single feature", "Response model"] + LEARN}, "Out-of-fold Qini curves")
rep.fig(fig, "qini_learners", f"All five uplift learners against the baselines. Highest mean AUUC: {winner} with {cv.loc[winner, 'AUUC mean']:.2f} per 1,000 users, runner-up {runner} with {cv.loc[runner, 'AUUC mean']:.2f}; the gap of {gap:.2f} compares with a fold spread of {cv.loc[winner, 'AUUC std']:.2f}.", SEC)

# %%
fig, ax = plt.subplots(figsize=(8.5, 4)); xs = np.arange(len(names))
ax.bar(xs, cv["AUUC mean"], yerr=cv["AUUC std"], capsize=4, color=["#bab0ac", "#bab0ac", "#e45756"] + [COL[0]] * 5)
for i, k in enumerate(names): ax.scatter([i] * 3, OOF[k][1] * K, color="k", s=10, zorder=3)
ax.axhline(0, color="k", lw=1); ax.set_xticks(xs); ax.set_xticklabels(names, rotation=30, ha="right"); ax.set_ylabel("AUUC (extra visits per 1,000 users)")
better = [k for k in LEARN if cv.loc[k, "AUUC mean"] > cv.loc["Best single feature", "AUUC mean"]]
rep.fig(fig, "auuc_cv", f"Mean AUUC with its spread over 3 folds (dots = single folds). {len(better)} of 5 learners beat the best single raw feature ({cv.loc['Best single feature', 'AUUC mean']:.2f}); the response model sits at {cv.loc['Response model', 'AUUC mean']:.2f}. {winner} is best at {cv.loc[winner, 'AUUC mean']:.2f}.", SEC)
for k in names: rep.result(f"CV AUUC per 1000 {k}", cv.loc[k, "AUUC mean"])
rep.result("chosen learner (visit)", winner)

# %%
dt = {k: decile_table(y, t, OOF[k][0]) for k in LEARN}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for i, k in enumerate(LEARN): ax[0].plot(dt[k].bin, dt[k]["diff"] * 100, marker="o", color=COL[i], label=k)
ax[0].axhline(ate * 100, color="k", ls="--", lw=1, label="plain average effect"); ax[0].axhline(0, color="k", lw=.5); ax[0].set_xlabel("score decile (1 = highest predicted uplift)"); ax[0].set_ylabel("measured visit effect (points)"); ax[0].legend(fontsize=8); ax[0].set_xticks(range(1, 11))
decile_bars(ax[1], dt[winner], f"{winner}: measured uplift per decile with 95% range", ylabel="measured visit effect"); ax[1].set_yticklabels([f"{v * 100:.1f}" for v in ax[1].get_yticks()]); ax[1].set_ylabel("points")
top, bot = dt[winner].iloc[0], dt[winner].iloc[-1]
rep.fig(fig, "uplift_by_decile", f"For {winner}, the top decile has a measured effect of {top['diff'] * 100:+.2f} points (range {top['lo'] * 100:+.2f} to {top['hi'] * 100:+.2f}) and the bottom decile {bot['diff'] * 100:+.2f} (range {bot['lo'] * 100:+.2f} to {bot['hi'] * 100:+.2f}), against the plain average {ate * 100:+.2f}. {'The ranking separates users' if top['lo'] > bot['hi'] else 'The top and bottom ranges overlap, so the ranking separates users only weakly'}.", SEC)

# %%
fig, ax = plt.subplots(figsize=(6, 5)); mx = 0
for i, k in enumerate(LEARN):
    d = dt[k]; ax.scatter(d.score * 100, d["diff"] * 100, color=COL[i], label=k, s=28); mx = max(mx, np.abs(d.score * 100).max(), np.abs(d["diff"] * 100).max())
ax.plot([-mx, mx], [-mx, mx], "k--", lw=1); ax.set_xlabel("average predicted uplift in the decile (points)"); ax.set_ylabel("measured uplift in the decile (points)"); ax.legend(fontsize=8)
slopes = {k: np.polyfit(dt[k].score, dt[k]["diff"], 1)[0] for k in LEARN}
rep.fig(fig, "uplift_calibration", f"Points on the dashed line mean predicted uplift equals measured uplift. A fitted line through each learner's 10 points has slope {', '.join(f'{k} {v:.2f}' for k, v in slopes.items())}; slopes above 1 mean the model under-states differences between users and slopes below 1 mean it over-states them.", SEC)

# %%
Z = pd.DataFrame({k: OOF[k][0] for k in LEARN}).corr(method="spearman")
fig, ax = plt.subplots(figsize=(5.8, 4.8)); im = ax.imshow(Z, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False); ax.set_xticks(range(5)); ax.set_xticklabels(LEARN, rotation=40, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels(LEARN); plt.colorbar(im)
for i in range(5):
    for j in range(5): ax.text(j, i, f"{Z.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
off = Z.where(~np.eye(5, dtype=bool)); lo_pair = off.stack().idxmin()
rep.fig(fig, "learner_agreement", f"Rank correlation between the learners' scores runs from {off.min().min():.2f} (lowest pair: {lo_pair[0]} and {lo_pair[1]}) to {off.max().max():.2f}. Where it is low the learners would send ads to different people.", SEC)

# %%
fig, axs = plt.subplots(1, 5, figsize=(16, 3.2), sharey=False)
for ax, k, c in zip(axs, LEARN, COL):
    ax.hist(OOF[k][0] * 100, bins=60, color=c); ax.axvline(0, color="k", lw=1); ax.set_title(k, fontsize=9); ax.set_xlabel("predicted uplift (points)")
zero_s = float((np.abs(OOF["S-learner"][0]) < 1e-9).mean()); neg = {k: float((OOF[k][0] < 0).mean()) for k in LEARN}
rep.fig(fig, "tau_distributions", f"Spread of predicted uplift per learner. Share of users with a negative predicted uplift: {', '.join(f'{k} {v:.0%}' for k, v in neg.items())}. The S-learner gives exactly zero for {zero_s:.1%} of users: trees can ignore the treatment flag when its effect is small next to the rest.", SEC)

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
h = ax[0].hexbin(P0 * 100, P1 * 100, gridsize=45, bins="log", cmap="viridis", mincnt=1); mm = max(P0.max(), P1.max()) * 100; ax[0].plot([0, mm], [0, mm], "r--", lw=1); ax[0].set_xlabel("predicted visit chance if NOT shown the ad (%)"); ax[0].set_ylabel("if shown the ad (%)"); ax[0].set_title("T-learner: the two worlds")
ax[1].hexbin(resp_p * 100, OOF["T-learner"][0] * 100, gridsize=45, bins="log", cmap="viridis", mincnt=1); ax[1].axhline(0, color="r", lw=1); ax[1].set_xlabel("response model: chance of visiting (%)"); ax[1].set_ylabel("T-learner uplift (points)"); ax[1].set_title("Visiting anyway versus uplift")
dp0 = decile_table(y, t, P0)
decile_bars(ax[2], dp0, "Measured uplift by decile of baseline chance P0", color="#9d755d"); ax[2].set_xlabel("decile of predicted baseline visit chance (1 = highest)"); ax[2].set_yticklabels([f"{v * 100:.1f}" for v in ax[2].get_yticks()]); ax[2].set_ylabel("points")
rr = stats.spearmanr(resp_p, OOF["T-learner"][0])[0]; r_sure = stats.spearmanr(dp0.bin, dp0["diff"])[0]
rep.fig(fig, "sure_things_view", f"Rank correlation between 'who visits anyway' and T-learner uplift is {rr:+.2f}. Across baseline-chance deciles the measured uplift moves from {dp0['diff'].iloc[0] * 100:+.2f} points (users most likely to visit anyway) to {dp0['diff'].iloc[-1] * 100:+.2f} (least likely), rank trend {r_sure:+.2f}.", SEC)

# %% [markdown]
# ## 4. Conversions: the same machinery on a rare outcome
# Conversions happen to about 3 users in 1,000, so a 200,000 user training set holds only hundreds of events per group. I use three learners and expect the curves to be far noisier than for visits.

# %%
ate_c = effect(yc, t)["diff"]; flc = folds(t, yc, 3); OOFc = {}
with stage("conversion", 1500):
    OOFc["Random"] = oof_scores(lambda: RandomScore(1), X, yc, t, flc)
    for k in ("T-learner", "S-logistic", "Class transform"): OOFc[k] = oof_scores(MAKE[k], X, yc, t, flc)
cc = pd.DataFrame({k: {"mean": v[1].mean() * K, "std": v[1].std() * K} for k, v in OOFc.items()}).T
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4)); qini_plot(ax[0], {k: qini(yc, t, rank_order(v[0])) for k, v in OOFc.items() if k != "Random"}, "Conversion: out-of-fold Qini curves", ylabel="extra conversions per user")
ax[1].bar(cc.index, cc["mean"], yerr=cc["std"], capsize=4, color=["#bab0ac"] + [COL[0]] * 3); ax[1].axhline(0, color="k", lw=1); ax[1].set_ylabel("AUUC (extra conversions per 1,000 users)"); ax[1].tick_params(axis="x", rotation=25)
bestc = cc.drop("Random")["mean"].idxmax(); ev_c = int(((yc == 1) & (t == 1)).sum()), int(((yc == 1) & (t == 0)).sum())
rep.fig(fig, "conversion_models", f"With {ev_c[0]:,} treated and {ev_c[1]:,} control conversion events in the tuning rows, the best learner is {bestc} at {cc.loc[bestc, 'mean']:.3f} per 1,000 users with a fold spread of {cc.loc[bestc, 'std']:.3f}; random is {cc.loc['Random', 'mean']:.3f}. {'The best learner clears its own spread' if cc.loc[bestc, 'mean'] > cc.loc[bestc, 'std'] else 'The best learner does not clear its own fold spread, so conversion rankings are close to noise at this size'}.", SEC)
rep.result("chosen learner (conversion)", bestc)

# %%
xv, tau_v = qini(y, t, rank_order(OOF[winner][0])); tr_v = rank_order(OOF[winner][0])
xc_, gc_ = qini(yc, t, tr_v); xc2, gc2 = qini(yc, t, rank_order(OOFc[bestc][0]))
fig, ax = plt.subplots(figsize=(7, 4.4)); qini_plot(ax, {f"conversion ranked by visit-trained {winner}": (xc_, gc_), f"conversion ranked by conversion-trained {bestc}": (xc2, gc2)}, "Does a visit model help rank conversions?", ylabel="extra conversions per user")
a_tr = auuc(xc_, gc_) * K; a_cv = auuc(xc2, gc2) * K
rep.result("dev conversion AUUC visit-trained ranking", a_tr); rep.result("dev conversion AUUC conversion-trained ranking", a_cv)
rep.fig(fig, "visit_score_for_conversion", f"Ranking users by the visit-trained {winner} gives conversion AUUC {a_tr:.3f} per 1,000 users; the conversion-trained {bestc} gives {a_cv:.3f}. The visit model is {'at least as good' if a_tr >= a_cv else 'weaker'} for conversions, which matters because visit labels are about {y.mean() / max(yc.mean(), 1e-12):.0f} times more plentiful.", SEC)

# %% [markdown]
# ## 5. Ablations: what the models depend on

# %%
base = oof_scores(lambda: TLearner(**BEST), Xs_, ys_, ts_, fls)[1]; drops = np.zeros((12, 3))
with stage("ablation", 1500):
    for j in range(12):
        keep = [c for c in range(12) if c != j]; drops[j] = base - oof_scores(lambda: TLearner(**BEST), Xs_[:, keep], ys_, ts_, fls)[1]
d_m, d_s = drops.mean(1) * K, drops.std(1) * K; order = np.argsort(-d_m)
fig, ax = plt.subplots(figsize=(8, 4)); ax.bar([FEATS[i] for i in order], d_m[order], yerr=d_s[order], capsize=3, color="#4c78a8"); ax.axhline(0, color="k", lw=1); ax.set_ylabel("AUUC lost when the feature is removed\n(per 1,000 users)")
imp = [FEATS[i] for i in order if d_m[i] > d_s[i]]
rep.fig(fig, "ablation_drop_feature", f"Dropping one feature at a time (T-learner, {SMALL_N:,} rows, 3 folds): {len(imp)} features cost more than their fold spread ({', '.join(imp) if imp else 'none'}); the biggest loss is {d_m[order[0]]:.2f} per 1,000 users from {FEATS[order[0]]}. {('Removing ' + ', '.join(FEATS[i] for i in order if d_m[i] < 0) + ' scores higher, so they add noise.') if (d_m < 0).any() else 'No feature hurts the score.'}", SEC)

# %%
trn = [(tr, va) for tr, va in fls][0]; sizes = (np.array([.1, .2, .4, .7, 1.0]) * len(trn[0])).astype(int); lc = np.zeros((len(sizes), 3))
for s in range(3):
    r_ = np.random.default_rng(50 + s)
    for i, n in enumerate(sizes):
        ix = r_.choice(trn[0], n, replace=False); lc[i, s] = auuc_of(ys_[trn[1]], ts_[trn[1]], TLearner(**BEST).fit(Xs_[ix], ys_[ix], ts_[ix]).predict(Xs_[trn[1]])) * K
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.errorbar(sizes, lc.mean(1), yerr=lc.std(1), marker="o", capsize=3); ax.set_xlabel("training users"); ax.set_ylabel("AUUC on one held-out fold (per 1,000 users)"); ax.set_xscale("log")
sp_lc = lc.std(1)[:-1].mean()
rep.fig(fig, "learning_curve", f"AUUC goes from {lc.mean(1)[0]:.2f} with {sizes[0]:,} training users to {lc.mean(1)[-1]:.2f} with {sizes[-1]:,}; the last step adds {lc.mean(1)[-1] - lc.mean(1)[-2]:+.2f}, against a typical repeat-to-repeat spread of {sp_lc:.2f} at smaller sizes. {'More data is still helping' if lc.mean(1)[-1] - lc.mean(1)[-2] > sp_lc else 'The curve is flattening within noise'}.", SEC)

# %%
res_w = {nm: oof_scores(lambda w=w: ClassTransform(weighted=w, **BEST), Xs_, ys_, ts_, fls)[1] * K for nm, w in (("weighted (correct)", True), ("unweighted", False))}
fig, ax = plt.subplots(figsize=(5.5, 3.8)); ax.bar(list(res_w), [v.mean() for v in res_w.values()], yerr=[v.std() for v in res_w.values()], capsize=4, color=["#4c78a8", "#bab0ac"]); ax.axhline(0, color="k", lw=1); ax.set_ylabel("AUUC (per 1,000 users)")
dw = res_w['weighted (correct)'].mean() - res_w['unweighted'].mean(); sw = max(res_w['weighted (correct)'].std(), res_w['unweighted'].std())
rep.fig(fig, "ablation_class_weights", f"Class transformation with the 1/e and 1/(1-e) weights scores {res_w['weighted (correct)'].mean():.2f}; without them {res_w['unweighted'].mean():.2f}. The weights {'help' if dw > sw else ('score worse in this run, which I did not expect and note as a finding' if dw < -sw else 'make no visible difference here')} (difference {dw:+.2f}, fold spread {sw:.2f}); they matter in theory because only 15% of users are control.", SEC)

# %% [markdown]
# ## 6. Stability: is the ranking itself stable?
# **The test.** Set aside 20,000 reference users. Ten times, split the rest at random in two halves, train on one half and score the other half. If the models were stable, the same learner would win every time and two models trained on different halves would rank the reference users alike. I also repeat the whole thing with a shuffled treatment label, where the truth is zero uplift, to see how much AUUC pure noise produces.

# %%
STAB_N = min(170_000, len(df)); si = rng.choice(len(df), STAB_N, replace=False); Xz, yz, tz = X_all[si], y_all[si], t_all[si]
ref = np.arange(min(20_000, STAB_N // 5)); pool = np.arange(len(ref), STAB_N); NS = 10
SL = {k: MAKE[k] for k in ("T-learner", "S-learner", "S-logistic", "Class transform", "X-learner")}
res = {k: np.zeros(NS) for k in SL}; plc = np.zeros(NS); ref_tau = []
with stage("stability", 2400):
    for s in range(NS):
        r_ = np.random.default_rng(100 + s); p = r_.permutation(pool); tr, va = p[:len(p) // 2], p[len(p) // 2:]
        for k, mk in SL.items():
            m = mk().fit(Xz[tr], yz[tr], tz[tr]); res[k][s] = auuc_of(yz[va], tz[va], m.predict(Xz[va])) * K
            if k == "T-learner": ref_tau.append(m.predict(Xz[ref]))
        tsh = r_.permutation(tz); m = MAKE["T-learner"]().fit(Xz[tr], yz[tr], tsh[tr]); plc[s] = auuc_of(yz[va], tsh[va], m.predict(Xz[va])) * K
R = pd.DataFrame(res); ranks = R.rank(axis=1, ascending=False)
fig, ax = plt.subplots(figsize=(8, 4)); ax.boxplot([R[k] for k in R], showmeans=True); ax.set_xticklabels(list(R)); ax.axhline(0, color="k", lw=1); ax.set_ylabel("AUUC on the held-out half (per 1,000 users)"); ax.tick_params(axis="x", rotation=20)
wins = ranks.eq(1).sum(); topk = wins.idxmax()
rep.fig(fig, "stability_auuc", f"Over 10 random re-splits ({len(pool) // 2:,} training users each) the learners' AUUC ranges are wide: {topk} wins {int(wins.max())} of 10 times; {int((wins > 0).sum())} different learner(s) came first at least once. Mean AUUC runs from {R.mean().min():.2f} to {R.mean().max():.2f} with typical spread {R.std().mean():.2f}.", SEC)

# %%
fig, ax = plt.subplots(figsize=(8, 4)); im = ax.imshow(ranks.T, cmap="viridis_r", aspect="auto"); ax.grid(False); ax.set_yticks(range(5)); ax.set_yticklabels(list(R)); ax.set_xticks(range(NS)); ax.set_xticklabels(range(1, NS + 1)); ax.set_xlabel("re-split number"); plt.colorbar(im, label="rank (1 = best)")
for i in range(5):
    for j in range(NS): ax.text(j, i, int(ranks.iloc[j, i]), ha="center", va="center", color="w", fontsize=8)
rep.fig(fig, "stability_ranks", f"Rank of each learner in each re-split. Average ranks: {', '.join(f'{k} {v:.1f}' for k, v in ranks.mean().items())}. A learner whose rank swings between 1 and 5 cannot be called the best one on this much data.", SEC)

# %%
T = np.array(ref_tau); C = np.corrcoef(np.argsort(np.argsort(T, 1), 1)); kk = len(ref) // 10
tops = [set(np.argsort(-r)[:kk]) for r in T]; J = np.array([[len(a & b) / len(a | b) for b in tops] for a in tops])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a_, M, ttl, vmin in ((ax[0], C, "Rank correlation of uplift scores", min(0, C.min())), (ax[1], J, "Overlap of the top 10% (Jaccard)", 0)):
    im = a_.imshow(M, cmap="viridis", vmin=vmin, vmax=1); a_.grid(False); a_.set_title(ttl); a_.set_xlabel("model trained on re-split"); plt.colorbar(im, ax=a_)
iu = np.triu_indices(NS, 1)
rep.fig(fig, "stability_ranking_agreement", f"Same T-learner, ten different training halves, scoring the same {len(ref):,} reference users. Pairs agree on rank at {C[iu].mean():.2f} on average (lowest {C[iu].min():.2f}); the top-10% lists overlap by {J[iu].mean():.0%} on average, where two random lists would overlap by about {(.1 / (2 - .1)):.0%}. {'The top group is reasonably stable' if J[iu].mean() > .5 else 'The exact top group changes a lot between training halves'}.", SEC)
rep.result("top-10% overlap between re-splits", J[iu].mean()); rep.result("rank correlation between re-splits", C[iu].mean())

# %%
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.boxplot([R["T-learner"], plc]); ax.set_xticklabels(["real treatment label", "shuffled treatment label"]); ax.axhline(0, color="k", lw=1); ax.set_ylabel("AUUC (per 1,000 users)")
rep.fig(fig, "placebo_models", f"T-learner AUUC with the real label averages {R['T-learner'].mean():.2f}; with a shuffled label (true uplift zero) it averages {plc.mean():.2f} with a largest value of {plc.max():.2f}. The real label {'beats every shuffled run' if R['T-learner'].min() > plc.max() else f'does not beat every shuffled run (its lowest value {R[chr(84) + chr(45) + chr(108) + chr(101) + chr(97) + chr(114) + chr(110) + chr(101) + chr(114)].min():.2f} is below the shuffled maximum {plc.max():.2f}), though the middle of the real runs sits far above the middle of the shuffled ones ({np.median(R[chr(84) + chr(45) + chr(108) + chr(101) + chr(97) + chr(114) + chr(110) + chr(101) + chr(114)]):.2f} against {np.median(plc):.2f}); one shuffled run can look good by luck'}.", SEC)

# %% [markdown]
# ## 7. Who are the segments? A shallow tree on the transformed outcome
# **Idea.** Give each user the number Z = y * (t - e) / (e * (1 - e)), where e is the treated share. On average, Z equals the user's uplift. A regression tree fit to Z cuts users into a few groups with similar uplift using plain rules, which is easy to read. I fit it on one half of the tuning rows and measure each group's real uplift on the other half.

# %%
half = np.random.default_rng(5).random(TUNE_N) < .5; e_ = t.mean(); Zt = y * (t - e_) / (e_ * (1 - e_))
tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(500, TUNE_N // 40), random_state=SEED).fit(X[half], Zt[half])
fig, ax = plt.subplots(figsize=(15, 6)); plot_tree(tree, feature_names=FEATS, filled=True, rounded=True, fontsize=7, ax=ax, impurity=False, proportion=True)
leaf_a, leaf_b = tree.apply(X[half]), tree.apply(X[~half]); rows = []
for lf in np.unique(leaf_b):
    ea, eb = effect(y[half][leaf_a == lf], t[half][leaf_a == lf]), effect(y[~half][leaf_b == lf], t[~half][leaf_b == lf]); rows.append(dict(leaf=lf, share=(leaf_b == lf).mean(), fit_half=ea["diff"], held_half=eb["diff"], lo=eb["lo"], hi=eb["hi"]))
L = pd.DataFrame(rows).sort_values("held_half", ascending=False).reset_index(drop=True)
rep.fig(fig, "segment_tree", f"A depth-3 tree on the transformed outcome finds {len(L)} user groups (box colour = estimated uplift, 'value' is in outcome-rate units). Rules are printed on the boxes.", SEC)
print(export_text(tree, feature_names=FEATS))

# %%
fig, ax = plt.subplots(figsize=(8, 4)); w = .38; xs = np.arange(len(L))
ax.bar(xs - w / 2, L.fit_half * 100, w, label="on the half the tree was fit on", color="#bab0ac"); ax.bar(xs + w / 2, L.held_half * 100, w, yerr=np.vstack([np.clip(L.held_half - L.lo, 0, None), np.clip(L.hi - L.held_half, 0, None)]) * 100, capsize=3, label="on the other half", color="#4c78a8")
ax.axhline(ate * 100, color="k", ls="--", lw=1, label="plain average"); ax.axhline(0, color="k", lw=.5); ax.set_xticks(xs); ax.set_xticklabels([f"leaf {l}\n{s:.0%} of users" for l, s in zip(L.leaf, L.share)], fontsize=7); ax.set_ylabel("measured visit effect (points)"); ax.legend(fontsize=8)
shrink = (L.fit_half.iloc[0] - L.held_half.iloc[0]) * 100
rep.fig(fig, "segment_effects", f"The leaf with the biggest effect on the fitting half shows {L.fit_half.iloc[0] * 100:+.2f} points there and {L.held_half.iloc[0] * 100:+.2f} on the other half (shrinkage {shrink:.2f} points): picking the best group always flatters it. The lowest leaf reads {L.held_half.iloc[-1] * 100:+.2f} points (range {L.lo.iloc[-1] * 100:+.2f} to {L.hi.iloc[-1] * 100:+.2f}).", SEC)

# %% [markdown]
# ## 8. What I carry into the exam
# The learner with the best mean AUUC, the tuned settings and the conversion choice are saved to `reports/results.json`. Notebook 3 refits all of them on the full development half and opens the sealed exam half once.

# %%
rep.result("stability: times the top learner won of 10", int(wins.max())); rep.result("tuning rows", TUNE_N)
print("chosen visit learner:", winner, "| tuned params:", BEST, "| chosen conversion learner:", bestc, "|", rep.count(), "figures so far")
