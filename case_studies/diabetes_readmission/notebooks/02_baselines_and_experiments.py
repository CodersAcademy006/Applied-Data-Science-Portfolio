# %% [markdown]
# # Diabetes readmissions, part 2: split, baselines, and the experiments that choose the model
#
# Part 1 gave a clean table and a target. Now I build models. The rules for this notebook:
# * **A locked test set first.** About 20% of *patients* (all of each patient's stays together) go into a drawer and stay there until part 3.
# * **Everything else uses 5-fold cross-validation on the other 80%.** Cross-validation means: cut the practice data into 5 parts by patient, train on 4, score on the 5th, rotate, and report the mean and the spread (sd) of the five scores. The spread tells me how much two models have to differ before the gap means something.
# * **Simple models before clever ones**, and one change at a time so every gain or loss has a name.
#
# **How I judge (and why not accuracy).** About 1 stay in 9 is a return, so "never flag anyone" is 89% accurate and useless. I use **PR-AUC** (how well the true returners are pushed to the top of the list; a model with no skill scores the base rate, about 0.11), **ROC-AUC** (the chance a random returner outranks a random non-returner), **recall at a stated precision** (if we only flag patients until 1 in 5 flagged really returns, what share of all returners do we catch) and **recall in the riskiest 10%** (a care team can follow up about 1 in 10 discharges, how many returners are inside that group), plus the **Brier score** (average squared gap between the predicted risk and what happened; lower is better).

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from reportkit import Report, stage
from nbutil import SMOKE, paths, load, say, verdict
from data import clean
from features import add_features, make_X, GROUPS
from models import same_order, zoo, lgbm, cv_oof, scores, split, recall_at_precision, PREC, TOPK, SEED
PROJ, OUT = paths(HERE)
rep = Report(OUT)
K = 3 if SMOKE else 5
raw, df, log, f = load(PROJ)
X = make_X(f); y = f.y
tr, te = split(f)
Xtr, ytr, gtr, ftr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True), f.patient_nbr.iloc[tr].reset_index(drop=True), f.iloc[tr].reset_index(drop=True)
base = ytr.mean()
C1, C2, RED = "#5c7c8a", "#9db4c0", "#c0504d"
M = lambda d, c="pr_auc": d[c].mean(); S = lambda d, c="pr_auc": d[c].std()
print("smoke run" if SMOKE else "full run", "| practice", Xtr.shape, "| folds", K)

# %% [markdown]
# ## 1. The locked test set
# **Why by patient:** a patient with five stays looks like themselves five times. If some of those stays are in practice and some in the exam, the model can recognise the person and the exam score is flattered. Part 2.3 measures how much.

# %%
pt_tr, pt_te = set(f.patient_nbr.iloc[tr]), set(f.patient_nbr.iloc[te]); assert not (pt_tr & pt_te), "a patient is on both sides"
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for a, (t, v, u) in zip(ax, [("stays", [len(tr), len(te)], ""), ("patients", [len(pt_tr), len(pt_te)], ""), ("readmission rate (%)", [100 * y.iloc[tr].mean(), 100 * y.iloc[te].mean()], "%")]):
    a.bar(["practice (80%)", "locked test (20%)"], v, color=[C1, RED]); a.set_title(t)
    for i, x in enumerate(v): a.text(i, x, f"{x:,.1f}{u}" if u else f"{x:,}", ha="center", va="bottom")
rep.fig(fig, "split_check", f"The split puts {len(pt_tr):,} patients ({len(tr):,} stays) into practice and {len(pt_te):,} patients ({len(te):,} stays) into the locked test. No patient is on both sides (checked in code). The readmission rate is {100*y.iloc[tr].mean():.2f}% vs {100*y.iloc[te].mean():.2f}%, so the two parts are alike.", "4. Split and baselines")
rep.result("practice stays", len(tr)); rep.result("test stays", len(te)); rep.result("test patients", len(pt_te))

# %% [markdown]
# ## 2. Baselines: from no skill to a boosted model
# Six models, simplest first. **Why this ladder:** each rung should earn its place by beating the one below by more than the fold spread. All use the same 47 columns from part 1's feature table (categories read directly by tree models and one-hot encoded for the linear model).
# * **Guess the base rate**: gives everyone the same risk. This is the floor.
# * **Shallow decision tree** (4 levels deep): a few if-then rules a person can read.
# * **Logistic regression**: a weighted sum of clues turned into a probability. Easy to explain.
# * **Random forest**: many trees voting.
# * **HistGradBoost and LightGBM**: trees built one after another, each fixing the last one's errors.

# %%
res, oof = {}, {}
with stage("model zoo", 1500):
    for name, m in zoo().items():
        res[name], oof[name] = cv_oof(m, Xtr, ytr, gtr, k=K); print(f"{name:24s} PR-AUC {M(res[name]):.4f} +- {S(res[name]):.4f}   ROC {M(res[name],'roc_auc'):.4f}")
tab = pd.DataFrame({n: {"PR-AUC": M(r), "PR sd": S(r), "ROC-AUC": M(r, "roc_auc"), "recall@prec 0.20": M(r, "recall_at_prec20"), "recall top 10%": M(r, "recall_top10"), "Brier": M(r, "brier")} for n, r in res.items()}).T.round(4); tab

# %%
rule = (ftr.number_inpatient >= 1).astype(float); rs = scores(ytr, rule)
order = tab.sort_values("PR-AUC").index.tolist()
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.barh(order, tab.loc[order, "PR-AUC"], xerr=tab.loc[order, "PR sd"], color=C1, capsize=3)
ax.axvline(base, c="k", ls="--", lw=1, label=f"no skill = base rate {base:.3f}"); ax.axvline(rs["pr_auc"], c=RED, ls=":", lw=1.5, label=f"one-line rule (any earlier inpatient stay) {rs['pr_auc']:.3f}"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), fontsize=8, frameon=False); ax.set_xlabel("PR-AUC, mean of folds (whisker = sd)")
for i, n in enumerate(order): ax.text(tab.loc[n, "PR-AUC"] + tab.loc[n, "PR sd"] + .002, i, f"{tab.loc[n,'PR-AUC']:.3f}", va="center", fontsize=9)
bestn = tab["PR-AUC"].idxmax(); lgb_ = tab.loc["LightGBM"]; lr_ = tab.loc["Logistic regression"]
rep.fig(fig, "model_race", f"Best PR-AUC is {bestn} at {tab.loc[bestn,'PR-AUC']:.3f}. The floor is {base:.3f}. The simple one-line rule scores {rs['pr_auc']:.3f}. Logistic regression gets {lr_['PR-AUC']:.3f} and LightGBM {lgb_['PR-AUC']:.3f}, a gap of {lgb_['PR-AUC']-lr_['PR-AUC']:+.3f} where one fold sd is about {lgb_['PR sd']:.3f}.", "4. Split and baselines")
rep.result("CV PR-AUC, LightGBM default", float(lgb_["PR-AUC"])); rep.result("CV PR-AUC, logistic", float(lr_["PR-AUC"])); rep.result("CV PR-AUC, one-line rule", rs["pr_auc"])
verdict("boosted trees clearly beat a plain logistic regression.", lgb_["PR-AUC"] - lr_["PR-AUC"] > max(lgb_["PR sd"], lr_["PR sd"]), f"The gap is {lgb_['PR-AUC']-lr_['PR-AUC']:+.4f} against a fold sd of about {max(lgb_['PR sd'], lr_['PR sd']):.4f}.")

# %%
met = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall_at_prec20", "recall at precision 0.20"), ("recall_top10", "recall in riskiest 10%")]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8)); nm = [n for n in tab.index if n != "Guess the base rate"]
for a, (c, t) in zip(ax, met):
    v = [M(res[n], c) for n in nm]; a.bar(range(len(nm)), v, yerr=[S(res[n], c) for n in nm], color=C1, capsize=2); a.set_xticks(range(len(nm))); a.set_xticklabels(nm, fontsize=7, rotation=35, ha="right"); a.set_title(t, fontsize=10); e = [S(res[n], c) for n in nm]; a.set_ylim(0, max(np.add(v, e)) * 1.15)
    for i, x in enumerate(v): a.text(i, x + e[i], f"{x:.2f}", ha="center", va="bottom", fontsize=8)  # label sits above the whisker so the whisker cannot strike through it
other = ["ROC-AUC", "recall@prec 0.20", "recall top 10%"]; agree = same_order(tab.loc[nm], other)
said = "All four measures rank the models in the same order." if len(agree) == 3 else f"Against PR-AUC, the order of the models is {'the same for ' + ' and '.join(agree) + ' and ' if agree else ''}different for {' and '.join(c for c in other if c not in agree)}."
rep.fig(fig, "metrics_panel", f"LightGBM: ROC-AUC {M(res['LightGBM'],'roc_auc'):.3f}, recall at precision 0.20 is {M(res['LightGBM'],'recall_at_prec20'):.3f}, recall in the riskiest 10% is {M(res['LightGBM'],'recall_top10'):.3f} (a random 10% would catch 0.100). {said}", "4. Split and baselines")
rep.result("CV recall in riskiest 10%, LightGBM default", M(res["LightGBM"], "recall_top10"))

# %%
fig, ax = plt.subplots(figsize=(8.5, 4)); fr = pd.DataFrame({n: res[n].pr_auc for n in nm})
for i, n in enumerate(nm): ax.scatter([i] * K, fr[n], color=C1, s=35, zorder=3); ax.plot([i - .25, i + .25], [fr[n].mean()] * 2, c=RED, lw=2)
ax.set_xticks(range(len(nm))); ax.set_xticklabels(nm, fontsize=8); ax.set_ylabel("PR-AUC in each of the folds"); ax.axhline(base, ls="--", c="k", lw=1)
rep.fig(fig, "fold_spread", f"One dot per fold, red line is the mean. The widest spread across folds is {fr.max().sub(fr.min()).max():.3f} ({fr.max().sub(fr.min()).idxmax()}) and the smallest {fr.max().sub(fr.min()).min():.3f} ({fr.max().sub(fr.min()).idxmin()}). Differences between models smaller than about this are not worth reading into.", "4. Split and baselines")

# %%
fig, ax = plt.subplots(figsize=(7, 5))
for n in nm:
    p, r, _ = precision_recall_curve(ytr, oof[n]); ax.plot(r, p, label=f"{n} ({M(res[n]):.3f})", lw=1.6)
ax.axhline(base, c="k", ls="--", lw=1, label=f"base rate {base:.3f}"); ax.axhline(PREC, c=RED, ls=":", lw=1); ax.text(.98, PREC + .005, "precision 0.20", ha="right", color=RED, fontsize=8)
ax.set_xlabel("recall (share of returners caught)"); ax.set_ylabel("precision (share of flagged who return)"); ax.set_ylim(0, .6); ax.legend(fontsize=8)
rr = {n: recall_at_precision(ytr, oof[n]) for n in nm}
rep.fig(fig, "pr_curves", f"Out-of-fold precision-recall curves. At precision 0.20 the recall is {rr['LightGBM']:.3f} for LightGBM and {rr['Logistic regression']:.3f} for logistic regression. The model curves start above the base rate and fall toward it as more patients are flagged.", "4. Split and baselines")

# %%
d = (res["LightGBM"].pr_auc - res["Logistic regression"].pr_auc).values
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar([f"fold {i+1}" for i in range(K)], d, color=[C1 if v > 0 else RED for v in d]); ax.axhline(0, c="k", lw=1); ax.set_ylabel("PR-AUC: LightGBM minus logistic")
rep.fig(fig, "paired_diff", f"On the same folds LightGBM beats logistic regression in {int((d>0).sum())} of {K} folds, by {d.mean():+.4f} on average (range {d.min():+.4f} to {d.max():+.4f}).", "4. Split and baselines")

# %% [markdown]
# ## 3. Experiments (one change at a time, all on the practice set)

# %% [markdown]
# ### 3.1 How much does splitting by row inflate the score?
# **Guess:** if the same patient can sit in practice and in the validation part, a flexible model scores higher than it deserves. I run both splits on the same rows with two LightGBM models: a cautious one and a flexible one (63 leaves, small leaves, so it can memorise).

# %%
def cv_rows(model, k=K):
    rows = []
    for a, b in StratifiedKFold(k, shuffle=True, random_state=SEED).split(Xtr, ytr):
        m = __import__("sklearn.base", fromlist=["clone"]).clone(model).fit(Xtr.iloc[a], ytr.iloc[a]); rows.append(scores(ytr.iloc[b], m.predict_proba(Xtr.iloc[b])[:, 1]))
    return pd.DataFrame(rows)
cands = {"cautious (8 leaves)": lgbm(), "flexible (63 leaves)": lgbm(num_leaves=63, min_child_samples=10, n_estimators=400, learning_rate=.05)}
leak = {}
with stage("leak", 900):
    for n, m in cands.items(): leak[n] = {"by row (leaky)": cv_rows(m), "by patient": cv_oof(m, Xtr, ytr, gtr, k=K)[0]}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); w = .35
for a, c, t in zip(ax, ["pr_auc", "roc_auc"], ["PR-AUC", "ROC-AUC"]):
    for j, (n, dd) in enumerate(leak.items()):
        for h, (sp, r) in enumerate(dd.items()): a.bar(j + (h - .5) * w, M(r, c), w, yerr=S(r, c), color=[RED, C1][h], capsize=3, label=sp if j == 0 else None); a.text(j + (h - .5) * w, M(r, c) + S(r, c), f"{M(r, c):.3f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks([0, 1]); a.set_xticklabels(list(leak)); a.set_title(t); a.set_ylim(0 if c == "pr_auc" else .5, None)
ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.25); ax[0].legend(fontsize=8, loc="upper center", ncol=2)
fl = leak["flexible (63 leaves)"]; ca = leak["cautious (8 leaves)"]
rep.fig(fig, "leak_row_vs_patient", f"Splitting by row, with no patient grouping, moves the PR-AUC of the flexible model from {M(fl['by patient']):.3f} to {M(fl['by row (leaky)']):.3f} ({M(fl['by row (leaky)'])-M(fl['by patient']):+.3f}) and the cautious one from {M(ca['by patient']):.3f} to {M(ca['by row (leaky)']):.3f} ({M(ca['by row (leaky)'])-M(ca['by patient']):+.3f}). Same data, same model; only the split changed.", "5. Experiments")
verdict("a row split flatters the flexible model more than the cautious one.", (M(fl["by row (leaky)"]) - M(fl["by patient"])) > (M(ca["by row (leaky)"]) - M(ca["by patient"])), f"Inflation is {M(fl['by row (leaky)'])-M(fl['by patient']):+.4f} for flexible and {M(ca['by row (leaky)'])-M(ca['by patient']):+.4f} for cautious.")
rep.result("PR-AUC inflation from row split (flexible model)", M(fl["by row (leaky)"]) - M(fl["by patient"]))

# %% [markdown]
# ### 3.2 What if the died and hospice stays stay in?
# **Guess:** keeping them makes the model's job easier on those rows (it can learn "this discharge code never returns"), so the all-rows score looks better, and the score on the normal rows stays about the same. **Why test it:** it shows whether the cleaning decision from part 1 changes the headline number.

# %%
dk, _ = clean(raw, keep_ended=True); fk = add_features(dk); fk = fk[fk.patient_nbr.isin(pt_tr)].reset_index(drop=True); Xk = make_X(fk); yk = fk.y
ended = fk.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21]).values
ok, oofk = cv_oof(lgbm(), Xk, yk, fk.patient_nbr, k=K)
all_rows = scores(yk, oofk); norm_rows = scores(yk[~ended], oofk[~ended]); clean_arm = res["LightGBM"]
labs = ["clean table\n(ended stays removed)", "ended stays kept,\nscored on all rows", "ended stays kept,\nscored on normal rows"]; vals = [M(clean_arm), all_rows["pr_auc"], norm_rows["pr_auc"]]; rv = [M(clean_arm, "roc_auc"), all_rows["roc_auc"], norm_rows["roc_auc"]]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, v, t in zip(ax, [vals, rv], ["PR-AUC", "ROC-AUC"]):
    a.bar(labs, v, color=[C1, RED, C2]); a.set_title(t); a.set_ylim(min(v) * .9, max(v) * 1.03); plt.setp(a.get_xticklabels(), fontsize=8)
    for i, x in enumerate(v): a.text(i, x, f"{x:.3f}", ha="center", va="bottom")
rep.fig(fig, "ended_rows_experiment", f"With the {int(ended.sum()):,} died or hospice stays that belong to practice-set patients kept in (the other ended stays are not in this experiment), ROC-AUC on all rows is {all_rows['roc_auc']:.3f} vs {M(clean_arm,'roc_auc'):.3f} with them removed, and PR-AUC is {all_rows['pr_auc']:.3f} vs {M(clean_arm):.3f}. On the normal rows only the PR-AUC is {norm_rows['pr_auc']:.3f}. The score on normal rows changes by {norm_rows['pr_auc']-M(clean_arm):+.3f} PR-AUC compared with the clean table. (Axes start above zero.)", "5. Experiments")
rep.result("ROC-AUC change if died/hospice stays are kept", all_rows["roc_auc"] - M(clean_arm, "roc_auc"))
verdict("keeping died and hospice stays raises the all-rows score.", all_rows["roc_auc"] > M(clean_arm, "roc_auc"), f"ROC-AUC {all_rows['roc_auc']:.3f} vs {M(clean_arm,'roc_auc'):.3f} (a change of {all_rows['roc_auc']-M(clean_arm,'roc_auc'):+.3f}).")

# %% [markdown]
# ### 3.3 Which groups of columns matter? (drop one, and keep only one)
# **Why:** 47 columns is a lot to explain. If one group carries most of the signal, that is the story. "Drop one" shows what is lost without a group (a big loss means nothing else covers for it). "Only one" shows what a group can do alone.

# %%
def cv_cols(cols, **kw): return cv_oof(lgbm(**kw), Xtr[cols], ytr, gtr, k=K)[0]
allc = list(Xtr.columns); full = res["LightGBM"]; drop, only = {}, {}
with stage("ablation", 1500):
    for g, cols in GROUPS.items():
        cols = [c for c in cols if c in Xtr.columns]
        drop[g] = cv_cols([c for c in allc if c not in cols]); only[g] = cv_cols(cols)
dd = pd.Series({g: M(full) - M(r) for g, r in drop.items()}).sort_values(); oo = pd.Series({g: M(r) for g, r in only.items()}).sort_values()
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.barh(dd.index, dd.values, color=[RED if v > 0 else C2 for v in dd.values]); ax.axvline(0, c="k", lw=1); ax.set_xlabel("PR-AUC lost when the group is removed")
rep.fig(fig, "ablation_drop_one", f"Removing {dd.index[-1]} costs {dd.iloc[-1]:.4f} PR-AUC, the most of any group. Removing {dd.index[0]} changes it by {dd.iloc[0]:+.4f}. Full model: {M(full):.4f}. Losses smaller than about {S(full):.3f} (one fold sd) are within noise.", "5. Experiments")
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.barh(oo.index, oo.values, color=C1); ax.axvline(base, c="k", ls="--", lw=1); ax.axvline(M(full), c=RED, ls=":", lw=1.5); ax.set_xlabel("PR-AUC using only this group (dashed: no skill, dotted: all groups)")
rep.fig(fig, "ablation_only_one", f"Alone, {oo.index[-1]} reaches PR-AUC {oo.iloc[-1]:.3f} ({100*(oo.iloc[-1]-base)/(M(full)-base):.0f}% of the way from the base rate {base:.3f} to the full model's {M(full):.3f}). The weakest group alone is {oo.index[0]} at {oo.iloc[0]:.3f}.", "5. Experiments")
rep.result("strongest single group", oo.index[-1])

# %% [markdown]
# ### 3.4 Class imbalance: should the rare class be up-weighted?
# **Why:** with 1 positive in 9, many people reach for "balanced" class weights. They push the model to flag more patients, which can help recall but bends the predicted probabilities upward (a predicted 40% no longer means 40%). **Guess:** weights will not improve the ranking quality (PR-AUC) and will hurt the Brier score.

# %%
neg_pos = (1 - base) / base; cw = {"no weighting": 1.0, "square-root weight": float(np.sqrt(neg_pos)), "fully balanced": float(neg_pos)}; cwr = {}
with stage("class weight", 900):
    for n, w in cw.items(): cwr[n] = cv_oof(lgbm(scale_pos_weight=w), Xtr, ytr, gtr, k=K)[0]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, (c, t) in zip(ax, [("pr_auc", "PR-AUC (higher is better)"), ("recall_at_prec20", "recall at precision 0.20"), ("brier", "Brier score (lower is better)")]):
    v = [M(r, c) for r in cwr.values()]; a.bar([f"{n}\n(x{cw[n]:.1f})" for n in cwr], v, yerr=[S(r, c) for r in cwr.values()], color=[C1, C2, RED], capsize=3); a.set_title(t, fontsize=10); plt.setp(a.get_xticklabels(), fontsize=8)
    a.set_ylim(min(v) * .9, max(v) * 1.08)
    for i, x in enumerate(v): a.text(i, x, f"{x:.3f}", ha="center", va="bottom", fontsize=8)
bw = max(cwr, key=lambda n: M(cwr[n])); nw = cwr["no weighting"]
rep.fig(fig, "class_weight", f"PR-AUC is {M(nw):.4f} with no weighting, {M(cwr['square-root weight']):.4f} with square-root weight and {M(cwr['fully balanced']):.4f} fully balanced. The Brier score goes from {M(nw,'brier'):.4f} to {M(cwr['fully balanced'],'brier'):.4f}. (Axes start above zero.)", "5. Experiments")
use_w = cw[bw] if M(cwr[bw]) - M(nw) > S(nw) else 1.0
verdict("class weights do not improve PR-AUC and worsen the Brier score.", (M(cwr["fully balanced"]) - M(nw) <= S(nw)) and M(cwr["fully balanced"], "brier") > M(nw, "brier"), f"Balanced vs none: PR-AUC {M(cwr['fully balanced'])-M(nw):+.4f} (fold sd {S(nw):.4f}), Brier {M(cwr['fully balanced'],'brier')-M(nw,'brier'):+.4f}. I use weight x{use_w:.1f}.")
rep.result("class weight used", use_w)

# %% [markdown]
# ### 3.5 A small tuning grid for LightGBM
# **Why small:** the signal is weak, so a huge search mostly fits noise in the folds. Two knobs: **tree size** (`num_leaves`, how complicated each tree can be) and **number of trees**. Learning rate stays 0.03.

# %%
leaves, trees = [4, 8, 16, 31], [150, 300, 600]; grid = pd.DataFrame(index=leaves, columns=trees, dtype=float); gsd = grid.copy()
with stage("grid", 2400):
    for nl in leaves:
        for nt in trees:
            r = cv_oof(lgbm(num_leaves=nl, n_estimators=nt, scale_pos_weight=use_w), Xtr, ytr, gtr, k=K)[0]; grid.loc[nl, nt] = M(r); gsd.loc[nl, nt] = S(r)
bl, bt = [(i, c) for i in leaves for c in trees if grid.loc[i, c] == grid.values.max()][0]
fig, ax = plt.subplots(figsize=(6.5, 4)); sns.heatmap(grid.astype(float), annot=True, fmt=".4f", cmap="Blues", ax=ax, cbar_kws={"label": "CV PR-AUC"}); ax.set_xlabel("number of trees"); ax.set_ylabel("leaves per tree")
rep.fig(fig, "tuning_grid", f"The best cell is {bl} leaves with {bt} trees at PR-AUC {grid.values.max():.4f}; the worst is {grid.values.min():.4f}. The whole grid spans {grid.values.max()-grid.values.min():.4f}, against a fold sd of about {gsd.values.mean():.4f}, so tuning {'matters little here' if grid.values.max()-grid.values.min() < 3*gsd.values.mean() else 'does move the score'}.", "5. Experiments")
rep.result("tuned LightGBM: leaves", bl); rep.result("tuned LightGBM: trees", bt)
oks, ooof = cv_oof(lgbm(num_leaves=bl, n_estimators=bt, scale_pos_weight=use_w), Xtr, ytr, gtr, k=K)
rep.result("CV PR-AUC, tuned LightGBM", M(oks)); rep.result("CV PR-AUC sd, tuned LightGBM", S(oks)); rep.result("CV recall at precision 0.20, tuned", M(oks, "recall_at_prec20"))
verdict("tuning moves the score by more than the fold-to-fold noise.", grid.values.max() - M(full) > S(full), f"Tuned {M(oks):.4f} vs default {M(full):.4f}, a change of {M(oks)-M(full):+.4f} (fold sd {S(oks):.4f}).")

# %% [markdown]
# ### 3.6 Learning curve: would more data help?
# **Why:** if the curve is still rising at 100% of the training patients, more data would help. If it flattens, the limit is the clues, and more rows will not fix it.

# %%
fracs = [.1, .2, .4, .6, .8, 1.0]; lc = {f_: [] for f_ in fracs}; rng = np.random.RandomState(SEED)
with stage("learning curve", 1500):
    for a, b in StratifiedGroupKFold(K, shuffle=True, random_state=SEED).split(Xtr, ytr, gtr):
        pa = pd.Series(gtr.iloc[a].unique()); order_ = rng.permutation(len(pa))
        for f_ in fracs:
            keep = set(pa.iloc[order_[:int(len(pa) * f_)]]); ia = a[gtr.iloc[a].isin(keep).values]
            m = lgbm(num_leaves=bl, n_estimators=bt, scale_pos_weight=use_w).fit(Xtr.iloc[ia], ytr.iloc[ia]); lc[f_].append(average_precision_score(ytr.iloc[b], m.predict_proba(Xtr.iloc[b])[:, 1]))
lcm = pd.DataFrame(lc); mu, sd = lcm.mean(), lcm.std()
fig, ax = plt.subplots(figsize=(7, 4)); ax.errorbar([f_ * 100 for f_ in fracs], mu, yerr=sd, marker="o", color=C1, capsize=3); ax.axhline(base, ls="--", c="k", lw=1); ax.set_xlabel("% of training patients used"); ax.set_ylabel("PR-AUC on held-out fold")
rep.fig(fig, "learning_curve", f"PR-AUC goes from {mu.iloc[0]:.3f} with {int(fracs[0]*100)}% of the training patients to {mu.iloc[-1]:.3f} with all of them. The last step (80% to 100%) adds {mu.iloc[-1]-mu.iloc[-2]:+.4f}, against a spread of {sd.iloc[-1]:.4f}.", "5. Experiments")
verdict("more data would still help noticeably.", (mu.iloc[-1] - mu.iloc[-2]) > sd.iloc[-1], f"The last step adds {mu.iloc[-1]-mu.iloc[-2]:+.4f} vs a fold sd of {sd.iloc[-1]:.4f}.")

# %% [markdown]
# ### 3.7 Does the CV split seed change the answer?
# **Why:** if a different random cut of patients gives a quite different score, then any gap smaller than that is luck.

# %%
seeds = [1, 2, 3, 4]; sr = []
with stage("seeds", 1200):
    for s in seeds: sr.append(M(cv_oof(lgbm(num_leaves=bl, n_estimators=bt, scale_pos_weight=use_w), Xtr, ytr, gtr, k=K, seed=s)[0]))
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar([f"seed {s}" for s in seeds], sr, color=C1); ax.set_ylim(min(sr) * .98, max(sr) * 1.01); ax.set_ylabel("CV PR-AUC")
for i, v in enumerate(sr): ax.text(i, v, f"{v:.4f}", ha="center", va="bottom")
rep.fig(fig, "seed_stability", f"Four different patient cuts give CV PR-AUC from {min(sr):.4f} to {max(sr):.4f}, a range of {max(sr)-min(sr):.4f}. Differences between settings below this range are not reliable. (Axis starts above zero.)", "5. Experiments")
rep.result("CV PR-AUC range across split seeds", max(sr) - min(sr))

# %% [markdown]
# ### 3.8 Choosing the flag threshold
# **Why:** a model gives a risk number; the care team needs a yes/no list. I set the threshold on the **practice** predictions (out-of-fold) so that about 1 in 5 flagged patients really returns (precision 0.20). That number goes into the drawer with the model and is applied to the test set once in part 3.

# %%
p, r, th = precision_recall_curve(ytr, ooof); ok_ = p[:-1] >= PREC; thr = float(th[ok_][np.argmax(r[:-1][ok_])]); flagged = float((ooof >= thr).mean()); rec_ = float(ytr[ooof >= thr].sum() / ytr.sum()); prec_ = float(ytr[ooof >= thr].mean())
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.plot(th, p[:-1], label="precision", c=C1); ax.plot(th, r[:-1], label="recall", c=RED); ax.axvline(thr, ls=":", c="k"); ax.axhline(PREC, ls="--", c="gray", lw=1)
ax.set_xlabel("flag patients whose risk is at least ..."); ax.set_xlim(0, min(1, th.max())); ax.set_ylim(0, 1); ax.legend()
rep.fig(fig, "threshold_choice", f"Flagging patients with predicted risk at or above {thr:.3f} gives precision {prec_:.3f} and recall {rec_:.3f}, and flags {100*flagged:.1f}% of discharges. Asking for higher precision means a shorter list that catches fewer returners.", "5. Experiments")
rep.result("flag threshold (precision 0.20 on practice predictions)", thr); rep.result("practice flagged share at threshold (%)", 100 * flagged)

# %% [markdown]
# ## 4. What goes to part 3
# * Model: LightGBM (the best booster; the model race in section 2 shows how close the top models are), with settings from 3.4 and 3.5 stored in `results.json`. TreeSHAP in part 3 works on tree models, which is another reason for a tree booster.
# * Threshold from 3.8, set on practice predictions only.
# * Reminder: the test set has not been used for anything yet.

# %%
print("figures in this notebook so far:", rep.count())
