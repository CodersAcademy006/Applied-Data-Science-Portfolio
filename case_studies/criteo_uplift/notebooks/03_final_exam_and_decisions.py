# %% [markdown]
# # Criteo uplift, part 3: the sealed exam, the budget question and what drives uplift
#
# **What is new here.** Notebooks 0 to 2 only used the development half. This notebook opens the other half, the **exam**, exactly once (the code leaves a marker file with the time). Everything was decided before this point: which learners, the tuning settings, the winner by development folds, and which score ranks users for the money question (rule in the budget section). Nothing is refit or retuned after the exam is scored.
#
# **Questions answered**
# 1. How well do the models rank users on data they never saw, with bootstrap ranges (200 redraws of the exam users)?
# 2. If the advertiser can show ads only to the top k% of users, how many extra conversions is that, and does it beat showing ads to everyone? **Money numbers are assumptions**, listed in one place below, and are not facts about Criteo.
# 3. Who is hurt by the ad (negative uplift), who would visit anyway ("sure things"), who is a lost cause, who is persuadable?
# 4. What drives the uplift score? Two methods (permutation importance and SHAP) and partial dependence.
#
# **What this study can and cannot claim.** Users were assigned to treatment at random, so measured differences between treated and control inside any group of users (chosen using only their features) are causal effects of being assigned to the campaign for that group. Groups defined by model scores are still groups of users described by their features, so those statements stay valid. Anything about *why* a feature matters, or about what would happen if a feature were changed for a user, is outside what a randomised assignment can show.
#
# **Words**
# * **Bootstrap range**: redraw the exam users with replacement 200 times, recompute the number each time; the middle 95% of the results is the range.
# * **Persuadable / sure thing / lost cause / sleeping dog**: users the ad changes for the better / who act anyway / who do not act either way / whom the ad pushes the wrong way.
# * **Permutation importance**: shuffle one feature among exam users and see how much the AUUC falls.
# * **SHAP**: a way to split a model's output for one user into a contribution per feature. Because the uplift score is built from several models, I fit one lightweight stand-in model to copy the final score on development users, check how faithfully it copies, and explain that one.
# * **Partial dependence**: set one feature to a value for many users, predict, average. It shows what the model does when only that feature moves.

# %%
import sys, os, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
from data import SMOKE, OUT, CACHE, FEATS, dev, open_exam
from uplift import *
from viz import qini_plot, forest, decile_bars, COL
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT); SEC = "3. Final exam and decisions"
K = 1000; B = int(os.environ.get("CRITEO_BOOT", 200)); rng = np.random.default_rng(SEED)

# ---- ASSUMPTIONS for the money story. Not from Criteo. Change them here; every number below follows.
VALUE_PER_CONVERSION = float(os.environ.get("CRITEO_VALUE", 10.0))   # assumed profit for one extra conversion, in currency units
COST_PER_AD = float(os.environ.get("CRITEO_COST", 0.008))            # assumed cost of showing one ad to one user, same units
USERS = 100_000                                                       # all budget numbers are per this many users
print(f"ASSUMPTIONS: one extra conversion is worth {VALUE_PER_CONVERSION}, one ad costs {COST_PER_AD}")
chosen = rep.res.get("chosen learner (visit)", "T-learner"); chosen_c = rep.res.get("chosen learner (conversion)", "T-learner")
BEST = json.loads(rep.res.get("tuned gb params", '{"min_samples_leaf": 200, "max_leaf_nodes": 15}'))
a_tr, a_cv = rep.res.get("dev conversion AUUC visit-trained ranking", np.nan), rep.res.get("dev conversion AUUC conversion-trained ranking", np.nan)
use_visit_rank = bool(a_tr >= a_cv) if np.isfinite(a_tr) and np.isfinite(a_cv) else True
RANK_NAME = f"visit-trained {chosen}" if use_visit_rank else f"conversion-trained {chosen_c}"
print("chosen on development data:", chosen, "(visit),", chosen_c, "(conversion), settings", BEST, "| money ranking:", RANK_NAME)
MAKE = make_learners(BEST)

# %% [markdown]
# ## 1. Fit everything on the full development half
# Fitted models are cached on disk so a re-run does not refit them. Nothing in this section sees the exam.

# %%
D = dev(); FINAL_N = min(int(os.environ.get("CRITEO_FINAL_N", 10 ** 9)), len(D))
Dn = D.sample(FINAL_N, random_state=SEED) if FINAL_N < len(D) else D
Xd, yd, ycd, td = Dn[FEATS].to_numpy(np.float32), Dn.visit.to_numpy(), Dn.conversion.to_numpy(), Dn.treatment.to_numpy()
print(f"fitting on {len(Dn):,} development users")
models, convm = {}, {}
with stage("fit visit models", 3000):
    for k, mk in MAKE.items(): models[k] = cached(CACHE / f"visit_{k}.joblib", lambda mk=mk: mk().fit(Xd, yd, td))
    models["Response model"] = cached(CACHE / "visit_resp.joblib", lambda: ResponseModel(**BEST).fit(Xd, yd, td))
    models["Best single feature"] = cached(CACHE / "visit_single.joblib", lambda: SingleFeature(FEATS).fit(Xd, yd, td))
    models["Random"] = RandomScore(3)
with stage("fit conversion models", 2400):
    for k in ("T-learner", "S-logistic", "Class transform"): convm[k] = cached(CACHE / f"conv_{k}.joblib", lambda k=k: MAKE[k]().fit(Xd, ycd, td))
    convm["Random"] = RandomScore(4)
print("single feature picked:", models["Best single feature"].f, "sign", models["Best single feature"].s)

# %% [markdown]
# ## 2. Open the exam (once) and score it

# %%
E = open_exam(); Xe, ye, yce, te = E[FEATS].to_numpy(np.float32), E.visit.to_numpy(), E.conversion.to_numpy(), E.treatment.to_numpy()
print(f"EXAM OPENED: {len(E):,} users, {te.mean():.1%} treated; marker written to {OUT / 'exam_opened.txt'}")
S = {k: m.predict(Xe) for k, m in models.items()}; Sc = {k: m.predict(Xe) for k, m in convm.items()}
ORD = {k: rank_order(v) for k, v in S.items()}; ORDc = {k: rank_order(v) for k, v in Sc.items()}
money_score = S[chosen] if use_visit_rank else Sc[chosen_c]; ORDc[RANK_NAME] = ORD[chosen] if use_visit_rank else ORDc[chosen_c]
ate_e, ate_ce = effect(ye, te), effect(yce, te)
print(f"exam plain effects: visit {ate_e['diff']:+.4%}, conversion {ate_ce['diff']:+.5%}")
rep.result("exam rows", len(E)); rep.result("exam ATE visit", ate_e["diff"]); rep.result("exam ATE conversion", ate_ce["diff"])
names = ["Random", "Best single feature", "Response model", "T-learner", "S-learner", "S-logistic", "Class transform", "X-learner"]
with stage("bootstrap AUUC", 2400):
    BA = boot_auuc(ye, te, {k: ORD[k] for k in names}, B=B, seed=1)
point = {k: auuc(*qini(ye, te, ORD[k])) * K for k in names}
lo_hi = {k: np.percentile(np.array(BA[k]) * K, [2.5, 97.5]) for k in names}

# %% [markdown]
# ## 3. How well do the models rank users the model has never seen?

# %%
curves = {k: qini(ye, te, ORD[k]) for k in ["Best single feature", "Response model"] + list(MAKE)}
with stage("bootstrap curve", 1200):
    xb, Gb = boot_curve(ye, te, ORD[chosen], B=B, seed=2)
fig, ax = plt.subplots(figsize=(7.6, 4.8)); qini_plot(ax, curves, "Exam: Qini curves", band=(xb, np.percentile(Gb, 2.5, 0), np.percentile(Gb, 97.5, 0)))
rep.fig(fig, "exam_qini_visit", f"Exam Qini curves for visits. The shaded band is the bootstrap 95% range for {chosen}. At the right end every curve equals the plain exam effect ({ate_e['diff']:+.3%}); {chosen} reaches {np.interp(.3, curves[chosen][0], curves[chosen][1]) / ate_e['diff']:.0%} of that total by targeting only the top 30%, where random targeting gives 30%.", SEC)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.4))
est = [point[k] for k in names]; lo = [lo_hi[k][0] for k in names]; hi = [lo_hi[k][1] for k in names]
forest(ax, names, est, lo, hi, ref=0, xlabel="exam AUUC (extra visits per 1,000 users) with bootstrap 95% range")
bestm = max(names[3:], key=lambda k: point[k]); beat = [k for k in names[3:] if lo_hi[k][0] > max(lo_hi["Random"][1], 0)]
rep.fig(fig, "exam_auuc_forest", f"On the exam, {len(beat)} of 5 learners have a range entirely above random's. Highest point value: {bestm} at {point[bestm]:.2f} (range {lo_hi[bestm][0]:.2f} to {lo_hi[bestm][1]:.2f}); the development-fold winner was {chosen} at {point[chosen]:.2f}. Best single feature: {point['Best single feature']:.2f}; response model: {point['Response model']:.2f}.", SEC)
for k in names: rep.result(f"EXAM AUUC per 1000 {k}", point[k])
rep.result("EXAM AUUC range lo (chosen)", lo_hi[chosen][0]); rep.result("EXAM AUUC range hi (chosen)", lo_hi[chosen][1])

# %%
others = [k for k in names if k != chosen]; dif = {k: (np.array(BA[chosen]) - np.array(BA[k])) * K for k in others}
fig, ax = plt.subplots(figsize=(7.5, 4.2)); forest(ax, others, [dif[k].mean() for k in others], [np.percentile(dif[k], 2.5) for k in others], [np.percentile(dif[k], 97.5) for k in others], ref=0, xlabel=f"AUUC of {chosen} minus AUUC of the model (per 1,000 users)", color="#e45756")
clear = [k for k in others if np.percentile(dif[k], 2.5) > 0]; behind = [k for k in others if np.percentile(dif[k], 97.5) < 0]
rep.fig(fig, "exam_paired_differences", f"Paired bootstrap of {chosen} against each other model. It is clearly ahead of {len(clear)} of {len(others)} ({', '.join(clear) if clear else 'none'}) and clearly behind {len(behind)} ({', '.join(behind) if behind else 'none'}). Overlap with zero means the exam cannot rank those two.", SEC)

# %%
dv = {k: rep.res.get(f"CV AUUC per 1000 {k}", np.nan) for k in names}
fig, ax = plt.subplots(figsize=(9, 4)); xs = np.arange(len(names)); w = .38
ax.bar(xs - w / 2, [dv[k] for k in names], w, label="development folds (notebook 2)", color="#bab0ac"); ax.bar(xs + w / 2, [point[k] for k in names], w, yerr=np.vstack([np.clip(np.array(est) - lo, 0, None), np.clip(np.array(hi) - np.array(est), 0, None)]), capsize=3, label="exam", color="#4c78a8")
ax.set_xticks(xs); ax.set_xticklabels(names, rotation=30, ha="right"); ax.axhline(0, color="k", lw=1); ax.set_ylabel("AUUC (per 1,000 users)"); ax.legend()
gapd = np.nanmean([point[k] - dv[k] for k in names[3:]])
rep.fig(fig, "dev_vs_exam", f"Average exam minus development-fold AUUC over the five learners: {gapd:+.2f} per 1,000 users. Exam scores come from models trained on the whole development half, so some difference is expected from training size; a clearly lower exam would point to over-optimistic tuning.", SEC)
rep.result("mean exam minus dev AUUC", gapd)

# %%
tab = decile_table(ye, te, S[chosen]); top, bot = tab.iloc[0], tab.iloc[-1]
fig, ax = plt.subplots(figsize=(7.6, 4)); decile_bars(ax, tab, f"Exam: measured visit effect by {chosen} decile"); ax.axhline(ate_e["diff"], color="#e45756", ls="--", lw=1, label="plain exam average"); ax.legend(fontsize=8)
ax.set_yticklabels([f"{v * 100:.1f}" for v in ax.get_yticks()]); ax.set_ylabel("measured visit effect (points)")
mono = stats.spearmanr(tab.bin, tab["diff"])[0]
rep.fig(fig, "exam_deciles_visit", f"On users never used for fitting, the top decile shows {top['diff'] * 100:+.2f} points (range {top['lo'] * 100:+.2f} to {top['hi'] * 100:+.2f}) and the bottom decile {bot['diff'] * 100:+.2f} (range {bot['lo'] * 100:+.2f} to {bot['hi'] * 100:+.2f}); rank trend over the ten deciles {mono:+.2f}. Plain exam average {ate_e['diff'] * 100:+.2f}.", SEC)
rep.result("exam top decile visit uplift", top["diff"]); rep.result("exam bottom decile visit uplift", bot["diff"])

# %% [markdown]
# ## 4. Conversions on the exam
# Conversion is what the money story needs, and it is the rare, noisy outcome. The development data decided the ranking used for money: the AUUC of the visit-trained and the conversion-trained rankings on conversions in notebook 2 were compared and the larger won, so the rule was fixed before the exam. The ranking used is printed at the top of the notebook ("money ranking").

# %%
namesc = ["Random", "T-learner", "S-logistic", "Class transform", RANK_NAME]
with stage("bootstrap conversion", 2400): BC = boot_auuc(yce, te, {k: ORDc[k] for k in namesc}, B=B, seed=3)
pc = {k: auuc(*qini(yce, te, ORDc[k])) * K for k in namesc}; rc = {k: np.percentile(np.array(BC[k]) * K, [2.5, 97.5]) for k in namesc}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained"); qini_plot(ax[0], {k: qini(yce, te, ORDc[k]) for k in namesc[1:]}, "Exam: conversion Qini curves", ylabel="extra conversions per user")
forest(ax[1], namesc, [pc[k] for k in namesc], [rc[k][0] for k in namesc], [rc[k][1] for k in namesc], ref=0, xlabel="exam AUUC (extra conversions per 1,000 users)")
okc = [k for k in namesc[1:] if rc[k][0] > max(rc["Random"][1], 0)]
rep.fig(fig, "exam_conversion_models", f"{len(okc)} of {len(namesc) - 1} conversion rankings have a bootstrap range wholly above random's ({', '.join(okc) if okc else 'none'}). The ranking chosen on development data for money, {RANK_NAME}, scores {pc[RANK_NAME]:.3f} (range {rc[RANK_NAME][0]:.3f} to {rc[RANK_NAME][1]:.3f}) per 1,000 users.", SEC)
rep.result("exam conversion AUUC per 1000 (money ranking)", pc[RANK_NAME])

# %%
tc = decile_table(yce, te, money_score)
fig, ax = plt.subplots(figsize=(7.6, 4)); decile_bars(ax, tc, f"Exam: measured conversion effect by decile of {RANK_NAME}", color="#f58518"); ax.axhline(ate_ce["diff"], color="#e45756", ls="--", lw=1)
ax.set_yticklabels([f"{v * 1000:.1f}" for v in ax.get_yticks()]); ax.set_ylabel("extra conversions per 1,000 users")
rep.fig(fig, "exam_deciles_conversion", f"Measured conversion effect in the top decile is {tc['diff'].iloc[0] * K:+.2f} extra conversions per 1,000 users (range {tc['lo'].iloc[0] * K:+.2f} to {tc['hi'].iloc[0] * K:+.2f}) and {tc['diff'].iloc[-1] * K:+.2f} in the bottom decile (range {tc['lo'].iloc[-1] * K:+.2f} to {tc['hi'].iloc[-1] * K:+.2f}); the plain average is {ate_ce['diff'] * K:+.2f}. With few conversion events per decile the ranges are wide.", SEC)

# %% [markdown]
# ## 5. The budget story
# **Setting.** The advertiser has 100,000 users and can show ads to the top k% by the money ranking chosen above. Showing an ad to one user costs `COST_PER_AD`; each extra conversion is worth `VALUE_PER_CONVERSION`. **Both are assumptions I made up to tell the story** (see the top of the notebook). "Extra conversions" come from the exam Qini curve and need no assumption. Profit = value of extra conversions minus cost of all ads shown.

# %%
xc_, gc_ = qini(yce, te, ORDc[RANK_NAME], grid=100)
with stage("bootstrap budget", 1800): xbb, Gbb = boot_curve(yce, te, ORDc[RANK_NAME], B=B, seed=4, grid=50)
inc = gc_ * USERS; ib = Gbb * USERS
ks = [.1, .2, .3, .5, 1.0]; at = lambda x, g, k: float(np.interp(k, x, g))
share_all = {k: at(xc_, gc_, k) / gc_[-1] if gc_[-1] else np.nan for k in ks}
fig, ax = plt.subplots(figsize=(7.4, 4.6)); ax.plot(xc_, inc, color=COL[0], lw=2, label=RANK_NAME); ax.fill_between(xbb, np.percentile(ib, 2.5, 0), np.percentile(ib, 97.5, 0), color=COL[0], alpha=.2); ax.plot([0, 1], [0, inc[-1]], "k--", lw=1, label="random targeting")
for k in (.1, .3): ax.scatter([k], [at(xc_, inc, k)], color="#e45756", zorder=3)
ax.set_xlabel("share of users shown the ad (best score first)"); ax.set_ylabel(f"extra conversions per {USERS:,} users"); ax.legend()
rep.fig(fig, "budget_extra_conversions", f"Showing ads to everyone yields {inc[-1]:.0f} extra conversions per {USERS:,} users. The top 10% of users yield {at(xc_, inc, .1):.0f} ({share_all[.1]:.0%} of the total) and the top 30% yield {at(xc_, inc, .3):.0f} ({share_all[.3]:.0%}); random targeting would give 10% and 30%. Shaded band: bootstrap 95% range.", SEC)
rep.result("extra conversions per 100k, treat all", inc[-1]); rep.result("share of extra conversions from top 30%", share_all[.3])

# %%
pf = lambda x, g: profit_curve(x, g, COST_PER_AD, VALUE_PER_CONVERSION) * USERS
prof = pf(xc_, gc_); pb = np.array([pf(xbb, g) for g in Gbb]); xs_, ps_ = best_share(xc_, gc_, COST_PER_AD, VALUE_PER_CONVERSION)
# honest check: choose the share on one random half of the exam users, measure it on the other half
half = rng.random(len(E)) < .5; chk = []
for a, b in ((half, ~half), (~half, half)):
    xa, ga = qini(yce[a], te[a], rank_order(money_score[a])); xb_, gb_ = qini(yce[b], te[b], rank_order(money_score[b]))
    xs_a, _ = best_share(xa, ga, COST_PER_AD, VALUE_PER_CONVERSION); chk.append((xs_a, at(xb_, pf(xb_, gb_), xs_a), pf(xb_, gb_)[-1]))
chk_x, chk_p, chk_all = np.mean([c[0] for c in chk]), np.mean([c[1] for c in chk]), np.mean([c[2] for c in chk])
fig, ax = plt.subplots(figsize=(7.6, 4.6)); ax.plot(xc_, prof, color=COL[0], lw=2); ax.fill_between(xbb, np.percentile(pb, 2.5, 0), np.percentile(pb, 97.5, 0), color=COL[0], alpha=.2); ax.axhline(0, color="k", lw=1)
ax.scatter([xs_], [ps_ * USERS], color="#e45756", zorder=3, label=f"best share {xs_:.0%}"); ax.scatter([1], [prof[-1]], color="k", zorder=3, label="show to everyone"); ax.legend()
ax.set_xlabel("share of users shown the ad"); ax.set_ylabel(f"assumed profit per {USERS:,} users"); ax.set_title(f"ASSUMED value {VALUE_PER_CONVERSION}/conversion, cost {COST_PER_AD}/ad", fontsize=9)
rep.fig(fig, "budget_profit_curve", f"Under the assumed numbers, the best point on the exam curve is the top {xs_:.0%} with profit {ps_ * USERS:.0f} per {USERS:,} users, against {prof[-1]:.0f} for showing ads to everyone. That best point was picked on the same data, so I also chose the share on one random half and measured it on the other: the top {chk_x:.0%} then earns {chk_p:.0f} against {chk_all:.0f} for everyone.", SEC)
rep.result("assumed value per conversion", VALUE_PER_CONVERSION); rep.result("assumed cost per ad", COST_PER_AD); rep.result("best share (assumed costs, exam curve)", xs_)
rep.result("profit per 100k at best share", ps_ * USERS); rep.result("profit per 100k treat all", prof[-1]); rep.result("split-half profit at chosen share", chk_p); rep.result("split-half profit treat all", chk_all)

# %%
ratios = np.array([.25, .5, .75, 1, 1.25, 1.5, 2]); breakeven = VALUE_PER_CONVERSION * gc_[-1]   # cost per ad at which showing ads to everyone just breaks even
Hm = np.array([profit_curve(xc_, gc_, r * breakeven, VALUE_PER_CONVERSION) * USERS for r in ratios]); bs = [xc_[np.argmax(h)] for h in Hm]; gain_all = [h.max() - h[-1] for h in Hm]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
im = ax[0].imshow(Hm, aspect="auto", cmap="RdYlGn", extent=[0, 1, len(ratios), 0], vmin=-np.abs(Hm).max(), vmax=np.abs(Hm).max()); ax[0].grid(False); plt.colorbar(im, ax=ax[0], label="profit per 100,000 users")
ax[0].set_yticks(np.arange(len(ratios)) + .5); ax[0].set_yticklabels([f"{r:g}x" for r in ratios]); ax[0].set_xlabel("share of users shown the ad"); ax[0].set_ylabel("ad cost as a multiple of the break-even cost\nfor showing ads to everyone")
for i, b in enumerate(bs): ax[0].scatter([b], [i + .5], marker="*", color="k", s=70)
ax[1].plot(ratios, bs, marker="o", color=COL[0], label="best share to target"); ax[1].set_ylabel("best share"); ax[1].set_ylim(0, 1.05); ax[1].set_xlabel("ad cost as a multiple of break-even cost"); a2 = ax[1].twinx(); a2.plot(ratios, gain_all, marker="s", color=COL[1]); a2.set_ylabel("extra profit of best share over everyone", color=COL[1]); ax[1].legend(loc="upper right")
rep.fig(fig, "budget_cost_sweep", f"Showing ads to everyone breaks even at an ad cost of {breakeven:.4f} (value x average effect, assumed value {VALUE_PER_CONVERSION}). When ads cost half of that, the best share is {bs[1]:.0%}; at 1.5 times that cost it is {bs[5]:.0%}; at 2 times it is {bs[6]:.0%}. Stars mark the best share in each row. Costs and value are assumptions.", SEC)
rep.result("break-even ad cost for treat-all (assumed value)", breakeven)

# %%
prow = {k: (at(xc_, prof, k), np.percentile(pb[:, np.argmin(np.abs(xbb - k))], [2.5, 97.5])) for k in ks}
fig, ax = plt.subplots(figsize=(7.5, 4)); xs = np.arange(len(ks))
ax.bar(xs, [prow[k][0] for k in ks], yerr=np.vstack([[max(prow[k][0] - prow[k][1][0], 0) for k in ks], [max(prow[k][1][1] - prow[k][0], 0) for k in ks]]), capsize=4, color=[COL[0]] * 4 + ["#bab0ac"]); ax.axhline(0, color="k", lw=1)
ax.set_xticks(xs); ax.set_xticklabels([f"top {k:.0%}" if k < 1 else "everyone" for k in ks]); ax.set_ylabel(f"assumed profit per {USERS:,} users")
better = [k for k in ks[:-1] if prow[k][1][0] > prow[1.0][1][1]]
rep.fig(fig, "budget_scenarios", f"Assumed profit per {USERS:,} users with bootstrap ranges: top 10% {prow[.1][0]:.0f}, top 20% {prow[.2][0]:.0f}, top 30% {prow[.3][0]:.0f}, top 50% {prow[.5][0]:.0f}, everyone {prow[1.0][0]:.0f}. {'Targeted scenarios with a range entirely above the range for everyone: ' + ', '.join(f'top {k:.0%}' for k in better) if better else 'No targeted scenario has a range entirely above the range for everyone, so the gain from targeting is not settled by this exam at these assumed costs'}.", SEC)

# %% [markdown]
# ## 6. Who is hurt, who would visit anyway
# **Sign of the score.** Users with a negative predicted uplift are the ones the model thinks the ad pushes away. If the model is right, treating them should show a negative or zero measured effect on the exam.

# %%
tau_e = S[chosen]; neg = tau_e < 0; rows = []
for nm, m in (("predicted negative", neg), ("predicted positive", ~neg)):
    for oc, yy in (("visit", ye), ("conversion", yce)):
        e = effect(yy[m], te[m]); e.update(group=nm, outcome=oc, share=m.mean()); rows.append(e)
G = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a_, oc, u in zip(ax, ("visit", "conversion"), (100, K)):
    s = G[G.outcome == oc]; a_.bar(s.group, s["diff"] * u, yerr=np.vstack([np.clip(s["diff"] - s.lo, 0, None), np.clip(s.hi - s["diff"], 0, None)]) * u, color=["#e45756", "#4c78a8"], capsize=4); a_.axhline(0, color="k", lw=1); a_.set_ylabel("measured effect (points)" if oc == "visit" else "extra conversions per 1,000 users"); a_.set_title(oc)
gn = G[(G.outcome == "visit") & (G.group == "predicted negative")].iloc[0]; gp = G[(G.outcome == "visit") & (G.group == "predicted positive")].iloc[0]
rep.fig(fig, "who_is_hurt", f"{neg.mean():.3%} of exam users ({int(neg.sum()):,} people) get a negative predicted visit uplift. Their measured visit effect is {gn['diff'] * 100:+.2f} points (range {gn['lo'] * 100:+.2f} to {gn['hi'] * 100:+.2f}), against {gp['diff'] * 100:+.2f} for the rest. {'The ad looks harmful or useless for this group' if gn['hi'] < 0 else ('The range for the predicted-negative group includes zero and does not show harm' if gn['lo'] <= 0 <= gn['hi'] else 'The group still shows a positive effect, so the sign of the score does not find harmed users')}.", SEC)
rep.result("share predicted negative", neg.mean()); rep.result("measured visit effect, predicted negative", gn["diff"])

# %%
p0e = models["T-learner"].parts(Xe)[1]; q_hi, q_lo = np.quantile(tau_e, [.8, .2]); med = np.median(p0e)
quad = np.where(tau_e >= q_hi, "persuadables", np.where(tau_e <= q_lo, "sleeping dogs", np.where(p0e >= med, "sure things", "lost causes")))
Q = []
for qn in ("persuadables", "sure things", "lost causes", "sleeping dogs"):
    m = quad == qn; e = effect(ye[m], te[m]); e.update(group=qn, share=m.mean()); Q.append(e)
Q = pd.DataFrame(Q); display(Q[["group", "share", "p0", "p1", "diff", "lo", "hi"]].round(4))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8)); cols = ["#54a24b", "#4c78a8", "#bab0ac", "#e45756"]
ax[0].bar(Q.group, Q.share * 100, color=cols); ax[0].set_ylabel("% of users"); ax[0].set_title("Size")
ax[1].bar(Q.group, Q.p0 * 100, color=cols); ax[1].set_ylabel("visit rate if NOT shown the ad (%)"); ax[1].set_title("Visits anyway")
ax[2].bar(Q.group, Q["diff"] * 100, yerr=np.vstack([np.clip(Q["diff"] - Q.lo, 0, None), np.clip(Q.hi - Q["diff"], 0, None)]) * 100, color=cols, capsize=4); ax[2].axhline(0, color="k", lw=1); ax[2].set_ylabel("measured visit effect (points)"); ax[2].set_title("What the ad adds")
for a_ in ax: a_.tick_params(axis="x", rotation=25)
sure = Q.set_index("group")
rep.fig(fig, "four_groups", f"Groups by predicted uplift (top 20% = persuadables, bottom 20% = sleeping dogs) and, for the middle 60%, by baseline visit chance above or below the median. Measured effects: persuadables {sure.loc['persuadables', 'diff'] * 100:+.2f}, sure things {sure.loc['sure things', 'diff'] * 100:+.2f}, lost causes {sure.loc['lost causes', 'diff'] * 100:+.2f}, sleeping dogs {sure.loc['sleeping dogs', 'diff'] * 100:+.2f} points. Sure things visit {sure.loc['sure things', 'p0'] * 100:.1f}% of the time without the ad, lost causes {sure.loc['lost causes', 'p0'] * 100:.1f}%.", SEC)

# %%
Z = pd.DataFrame({qn: [(Xe[quad == qn, j].mean() - Xe[:, j].mean()) / Xe[:, j].std() for j in range(12)] for qn in Q.group}, index=FEATS)
fig, ax = plt.subplots(figsize=(6.5, 5)); lim = max(.1, np.abs(Z.to_numpy()).max()); im = ax.imshow(Z, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False); ax.set_xticks(range(4)); ax.set_xticklabels(Z.columns, rotation=25); ax.set_yticks(range(12)); ax.set_yticklabels(FEATS); plt.colorbar(im, label="group average minus overall, in standard deviations")
big = Z.abs().stack().idxmax()
rep.fig(fig, "group_profiles", f"What each group looks like on the 12 anonymous features. The largest shift is {big[0]} for {big[1]} at {Z.loc[big]:+.2f} standard deviations. Persuadables stand out most on {Z['persuadables'].abs().idxmax()} ({Z.loc[Z['persuadables'].abs().idxmax(), 'persuadables']:+.2f}).", SEC)

# %%
q4 = {f: qbin(Xe[:, j], 4) for j, f in enumerate(FEATS)}; pts = []
for f in FEATS:
    for b in range(4):
        m = q4[f] == b; e = effect(ye[m], te[m]); pts.append((f, b + 1, tau_e[m].mean(), e["diff"], e["se"]))
P = pd.DataFrame(pts, columns=["feature", "q", "pred", "meas", "se"]); nbad = int(P[["pred", "meas"]].isna().any(axis=1).sum()); P = P.dropna(subset=["pred", "meas"])  # empty or one-armed cells are skipped
fig, ax = plt.subplots(figsize=(6, 5.2)); ax.errorbar(P.pred * 100, P.meas * 100, yerr=1.96 * P.se * 100, fmt="o", alpha=.6, color="#4c78a8"); mm = max(np.abs(P.pred).max(), np.abs(P.meas).max()) * 100; ax.plot([-mm, mm], [-mm, mm], "k--", lw=1)
ax.set_xlabel("average predicted uplift in the segment (points)"); ax.set_ylabel("measured uplift in the segment (points)")
slope = np.polyfit(P.pred, P.meas, 1)[0]; mae = np.abs(P.pred - P.meas).mean()
rep.fig(fig, "segment_calibration", f"Error analysis over {len(P)} segments (12 features x 4 quartiles, {nbad} skipped as empty) on the exam. Slope of measured on predicted uplift is {slope:.2f} (1 = well calibrated) and the average gap is {mae * 100:.2f} points. {'Predicted uplift differences are smaller than the real ones' if slope > 1.3 else ('The model exaggerates differences between segments' if slope < .7 else 'Predicted and measured segment uplift move together about one for one')}.", SEC)
big_gap = P.assign(gap=(P.pred - P.meas).abs()).sort_values("gap", ascending=False).iloc[0]
print(f"largest segment error: {big_gap.feature} quartile {int(big_gap.q)}: predicted {big_gap.pred * 100:+.2f}, measured {big_gap.meas * 100:+.2f} points")

# %% [markdown]
# ## 7. What drives the uplift score?

# %%
PN = min(int(os.environ.get("CRITEO_PERM_N", 300_000)), len(E)); pi = rng.choice(len(E), PN, replace=False)
with stage("permutation", 1800): base_p, drop = perm_importance(models[chosen], Xe[pi], ye[pi], te[pi], B=3, seed=5)
dm, ds = drop.mean(1) * K, drop.std(1) * K; od = np.argsort(-dm)
fig, ax = plt.subplots(figsize=(8, 4)); ax.bar([FEATS[i] for i in od], dm[od], yerr=ds[od], capsize=3, color="#4c78a8"); ax.axhline(0, color="k", lw=1); ax.set_ylabel("AUUC lost when the feature is shuffled\n(per 1,000 users)")
rep.fig(fig, "permutation_importance", f"Shuffling {FEATS[od[0]]} costs {dm[od[0]]:.2f} per 1,000 users of AUUC (baseline {base_p * K:.2f}), the most of any feature; the top 3 ({', '.join(FEATS[i] for i in od[:3])}) account for {dm[od[:3]].clip(min=0).sum() / max(dm.clip(min=0).sum(), 1e-12):.0%} of the total loss. {int((dm <= ds).sum())} features cost no more than their repeat-to-repeat spread.", SEC)

# %%
shap_ok = True
try:
    import lightgbm as lgb, shap
    sidx = rng.choice(len(Xd), min(200_000, len(Xd)), replace=False); tau_d = models[chosen].predict(Xd[sidx])
    sur = lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=.1, subsample=.8, subsample_freq=1, n_jobs=2, verbose=-1, random_state=SEED).fit(Xd[sidx], tau_d)
    chk_i = rng.choice(len(Xe), min(20_000, len(Xe)), replace=False); fid_p = np.corrcoef(sur.predict(Xe[chk_i]), tau_e[chk_i])[0, 1]; fid_s = stats.spearmanr(sur.predict(Xe[chk_i]), tau_e[chk_i])[0]
    si = rng.choice(len(Xe), min(2000, len(Xe)), replace=False)
    sv = shap.TreeExplainer(sur).shap_values(Xe[si]); msh = np.abs(sv).mean(0)
    fig, ax = plt.subplots(figsize=(8, 4)); o2 = np.argsort(-msh); ax.bar([FEATS[i] for i in o2], msh[o2] * 100, color="#b279a2"); ax.set_ylabel("mean |SHAP| (uplift points)")
    rep.fig(fig, "shap_importance", f"SHAP on a stand-in model that copies the {chosen} score (correlation {fid_p:.3f}, rank correlation {fid_s:.3f} on 20,000 exam users), explaining {len(si):,} exam users. The largest average contribution is {FEATS[o2[0]]} at {msh[o2[0]] * 100:.2f} points; the top 3 are {', '.join(FEATS[i] for i in o2[:3])}.", SEC)
    rep.result("SHAP surrogate rank correlation", fid_s)
except Exception as ex:
    shap_ok = False; print("SHAP skipped:", repr(ex))

# %%
if shap_ok:
    try:
        shap.summary_plot(sv, Xe[si], feature_names=FEATS, show=False, plot_size=(8, 5)); fig = plt.gcf()
        rep.fig(fig, "shap_beeswarm", f"Each dot is one exam user; position shows how much that feature pushes the uplift score up or down, colour shows the feature value. {FEATS[o2[0]]} spans {np.ptp(sv[:, o2[0]]) * 100:.2f} points of contribution across these users.", SEC)
    except Exception as ex:
        plt.close("all"); print("beeswarm skipped:", repr(ex))
    r_ps = stats.spearmanr(dm, msh)[0]
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.scatter(dm, msh * 100, color="#4c78a8")
    for j, f in enumerate(FEATS): ax.annotate(f, (dm[j], msh[j] * 100), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("permutation importance (AUUC lost per 1,000 users)"); ax.set_ylabel("mean |SHAP| (uplift points)")
    both = set(FEATS[i] for i in od[:3]) & set(FEATS[i] for i in o2[:3])
    rep.fig(fig, "two_methods_agree", f"The two importance methods agree on rank at {r_ps:+.2f} (Spearman over 12 features). Top 3 by permutation: {', '.join(FEATS[i] for i in od[:3])}; top 3 by SHAP: {', '.join(FEATS[i] for i in o2[:3])}; {len(both)} of 3 in common.", SEC)
    rep.result("permutation vs SHAP rank correlation", r_ps)

# %%
top6 = [FEATS[i] for i in od[:6]]; fig, axs = plt.subplots(2, 3, figsize=(14, 7)); pdr, agree = {}, {}
for ax, f in zip(axs.ravel(), top6):
    j = FEATS.index(f); g, ice = partial_dependence(models[chosen], Xe, j, grid_n=15, n=min(20_000, len(Xe)), seed=6); pdm = ice.mean(0)
    ax.fill_between(g, np.percentile(ice, 10, 0) * 100, np.percentile(ice, 90, 0) * 100, color="#bab0ac", alpha=.5, label="middle 80% of users"); ax.plot(g, pdm * 100, color="#4c78a8", lw=2, label="average (partial dependence)")
    qb = qbin(Xe[:, j], 8); mx_ = np.array([Xe[qb == b, j].mean() for b in range(8)]); mv_ = np.array([effect(ye[qb == b], te[qb == b])["diff"] * 100 for b in range(8)])
    ax.scatter(mx_, mv_, color="#e45756", s=25, zorder=3, label="measured, 8 bins"); ax.axhline(0, color="k", lw=.5); ax.set_title(f); ax.set_xlabel("feature value"); ax.set_ylabel("uplift (points)")
    pdr[f] = np.ptp(pdm) * 100; agree[f] = stats.spearmanr(np.interp(mx_, g, pdm), mv_)[0] if len(g) > 2 and np.ptp(pdm) > 0 else np.nan
axs[0, 2].legend(fontsize=7, loc="upper right"); fig.tight_layout(); fmax = max(pdr, key=pdr.get); n_ag = sum(v > .5 for v in agree.values() if np.isfinite(v))
rep.fig(fig, "partial_dependence", f"Partial dependence of predicted visit uplift for the six most important features. The average curve moves most for {fmax}, by {pdr[fmax]:.2f} points across its range. Red dots are measured exam effects in 8 bins of each feature: the model's average curve and the measured dots agree in direction (rank correlation above 0.5) for {n_ag} of 6 features ({', '.join(f'{k} {v:+.2f}' if np.isfinite(v) else f'{k} n/a (too few distinct values for a curve)' for k, v in agree.items())}); a rank correlation from eight noisy bins is only a rough guide.", SEC)
rep.result("PDP features agreeing with measured bins (of 6)", n_ag)

# %% [markdown]
# ## 8. What this exam says, in one place
# Every number below is read from `reports/results.json`, which this notebook and the earlier ones filled while running.

# %%
print("exam marker:", (OUT / "exam_opened.txt").read_text())
rep.result("figures in whole study", rep.count())
print(rep.count(), "figures in total")
