# %% [markdown]
# # PaySim, part 2: baselines, honest validation, experiments
#
# **Plan.** (1) Set up a time-ordered split that matches how a fraud screen is used. (2) Beat dumb rules, one at a time. (3) Add idea groups (balances, balance consistency, account network) and see what each is worth. (4) Test whether the best scores come from information a live system would not have. (5) Tune a little. (6) Compare a very small rule list an analyst can read with boosted trees.
#
# **How the split works.** The month has 743 hours. Hours 1 to 600 are the **development period** used here. Hours 601 to 743 are a sealed **final exam**, opened once in notebook 03. Inside development I use three forward steps: train on hours 1-300, test on 301-400; train on 1-400, test on 401-500; train on 1-500, test on 501-600. The model never sees the future, as in real use.
#
# **How scores are counted.** The sample has every fraud and 5% of normal rows. Every score below is **weighted** (a kept normal row counts 20 times), so numbers describe real traffic and leave out the thinning of the sample. Two scores are used:
# * **PR score** (average precision): how well the highest-scored rows are mostly fraud. Higher is better. A random ranking scores about the fraud rate (tiny).
# * **Recall at budget**: if analysts can look at only the top 0.5% of real transactions, what share of all fraud is inside that slice?
#
# **Information rule.** Some columns (the *new* balances and anything computed from them) are written only after the transaction clears. I call them **post-event**. A live screen cannot use them. Section 4 measures how much of the apparent skill depends on them.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib, os
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from reportkit import Report, stage
import data as D
from features import add_model_cols, ALL, PRE, POST, NOBAL, READABLE, GROUPS, LADDER, feats
from models import zoo, cv, fit, oof, score, topk, rule_table, FOLDS, BUDGET, SEED
from util import pct, n_, pick, ratio, wrap
rep = Report("/tmp/paysim_smoke" if D.SMOKE else PROJ); SEC = "2. Models on the development period"
BLUE, RED, GREY, GREEN = "#4c78a8", "#e45756", "#bab0ac", "#54a24b"; NJ = int(os.environ.get("N_JOBS", "1"))
s = add_model_cols(D.load_sample()); dev, _sealed = D.split(s); del _sealed        # the exam rows are dropped here and never looked at
assert dev.step.max() <= D.DEV_END
print(len(dev), "dev rows,", int(dev.is_fraud.sum()), "frauds, steps", dev.step.min(), "to", dev.step.max())
MEMO = {}
def mcv(name, cols, model=None, **kw):
    key = (name, tuple(cols), tuple(sorted(kw.items())))
    if key not in MEMO: MEMO[key] = cv(model if model is not None else zoo(NJ)[name], dev, list(cols), **kw)
    return MEMO[key]
def ms(r, k="pr"): return r[k].mean(), r[k].std()

# %% [markdown]
# ## 1. The three forward folds
# **Why:** a picture of what is trained on and tested on, plus how many frauds each test window holds. A window with few frauds gives a shaky score.

# %%
ps = dev.groupby("step").is_fraud.sum()
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.plot(ps.index, ps.rolling(12, min_periods=1).mean(), color=RED, lw=1)
cols_ = [GREEN, "#f58518", BLUE]
for (a, b), c in zip(FOLDS, cols_): ax.axvspan(a + 1, b, color=c, alpha=.18); ax.text((a + b) / 2, ax.get_ylim()[1] * .9, f"test {a+1}-{b}", ha="center", fontsize=8)
ax.axvline(D.DEV_END, color="k", ls="--"); ax.text(D.DEV_END + 3, ax.get_ylim()[1] * .55, "sealed exam\n(not shown)", fontsize=8); ax.set_xlim(0, D.DEV_END + 40); ax.set_xlabel("step"); ax.set_ylabel("fraud rows in sample (12h avg)"); ax.set_title("Forward-chaining folds on the development period")
fr = [int(dev[(dev.step > a) & (dev.step <= b)].is_fraud.sum()) for a, b in FOLDS]
rep.fig(fig, "forward_chaining_folds", f"Each test window holds {fr[0]}, {fr[1]} and {fr[2]} frauds (training grows from {int(dev[dev.step <= 300].is_fraud.sum())} to {int(dev[dev.step <= 500].is_fraud.sum())}). Every test window starts after its training data ends. The exam period starts at step {D.DEV_END + 1} and is kept out of this notebook.", SEC)

# %% [markdown]
# ## 2. Baselines: dumb rules first
# **Why:** a model only matters if it beats something a person could write in a minute. Each rule below turns one column into a score. The flag from the file is included, as is a coin flip.

# %%
val = dev[dev.step > FOLDS[0][0]].reset_index(drop=True)      # all three test windows pooled
rules = {"coin flip": np.random.default_rng(0).random(len(val)), "file's own flag": val.flagged, "TRANSFER over 200,000": ((val.type == "TRANSFER") & (val.amount > 200_000)).astype(float),
         "bigger amount = riskier": val.amount, "is a TRANSFER": val.is_transfer, "sender emptied (amount = old balance)": val.amount_eq_old,
         "receiver balance stays 0 (post-event)": val.dest_zero_both, "empty sender AND receiver 0 (post-event)": val.amount_eq_old * val.dest_zero_both}
bl = pd.DataFrame({k: score(val.is_fraud, np.asarray(v, float) + 1e-9 * np.random.default_rng(1).random(len(val)), val.w) for k, v in rules.items()}).T.sort_values("pr")
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); ax[0].barh(bl.index, bl.pr, color=[RED if "post-event" in k else BLUE for k in bl.index]); ax[0].set_xlabel("PR score (weighted)"); ax[0].set_title("Baseline rules: PR score")
ax[1].barh(bl.index, bl.recall_at_budget, color=[RED if "post-event" in k else BLUE for k in bl.index]); ax[1].set_xlabel(f"recall at a {BUDGET*100:.1f}% review budget"); ax[1].set_yticklabels([]); ax[1].set_title("Baseline rules: share of fraud found")
prev = np.average(val.is_fraud, weights=val.w)
best_pre = bl[[("post-event" not in k) for k in bl.index]].pr.idxmax(); best_any = bl.pr.idxmax()
flag_pr = bl.loc["file's own flag", "pr"]
rep.fig(fig, "baseline_floor", f"Real fraud rate in these windows is {pct(prev, 3)}, which is what a coin flip scores (PR {bl.loc['coin flip', 'pr']:.3f}). The file's own flag reaches PR {flag_pr:.3f}. The best rule that uses only pre-event columns is '{best_pre}' (PR {bl.loc[best_pre, 'pr']:.2f}, recall at budget {bl.loc[best_pre, 'recall_at_budget']:.2f}); the best of all is '{best_any}' (PR {bl.loc[best_any, 'pr']:.2f}). Red bars use post-event columns.", SEC)
rep.result("baseline best pre-event rule", best_pre); rep.result("baseline best pre-event rule PR", round(float(bl.loc[best_pre, "pr"]), 4)); rep.result("baseline best any rule PR", round(float(bl.loc[best_any, "pr"]), 4))

# %% [markdown]
# ## 3. Why the split matters: a careless random split
# **Why:** if rows are shuffled before splitting, a model trains on hours after the ones it is tested on, and accounts show up on both sides. This is how many fraud tutorials report great numbers. I run both ways with the same model and columns.

# %%
with stage("careless", 300):
    rng = np.random.default_rng(SEED); idx = rng.permutation(len(dev)); cut = int(len(dev) * .7); tr, te = dev.iloc[idx[:cut]], dev.iloc[idx[cut:]]
    m = fit(zoo(NJ)["Boosted trees"], tr, PRE); careless = score(te.is_fraud, m.predict_proba(te[PRE])[:, 1], te.w)
    honest = mcv("Boosted trees", PRE); h_pr = honest.pr.mean()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(["shuffled split", "forward in time"], [careless["pr"], h_pr], color=[RED, BLUE]); ax.set_ylabel("PR score (weighted)"); ax.set_title("Same model, same columns, two ways of splitting")
for i, v in enumerate([careless["pr"], h_pr]): ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
rep.fig(fig, "careless_vs_time_split", f"The shuffled split gives PR {careless['pr']:.3f} and the forward-in-time split gives {h_pr:.3f} ({careless['pr']-h_pr:+.3f}). " + pick(careless["pr"] > h_pr + .01, "The shuffle flatters the model, so every later number uses the time split.", "Here the shuffle does not flatter the model much, but the time split stays the rule because it matches use."), SEC)

# %% [markdown]
# ## 4. Idea ladder and the leak check
# **Why (ladder).** Add one group of columns at a time and watch the PR score. A group that adds nothing can be dropped. The groups are `plain` (type, amount, hour), `balances` (the four balance columns), `consistency` (do the books add up, is the sender emptied, is the receiver zero) and `network` (what the receiver did in the past, built from earlier hours only).
#
# **Why (leak check).** Next to the ladder I score the same model on `post-event only` columns and on `pre-event only` columns. If the skill vanishes without post-event columns, the model was reading the answer and predicting nothing.

# %%
with stage("ladder", 600):
    lad = {nm: mcv("Boosted trees", feats(g)) for nm, g in LADDER}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
for a, k, t in [(ax[0], "pr", "PR score"), (ax[1], "recall_at_budget", f"recall at {BUDGET*100:.1f}% budget")]:
    m_ = [lad[n][k].mean() for n in lad]; e_ = [lad[n][k].std() for n in lad]; a.bar(list(lad), m_, yerr=e_, color=BLUE, capsize=3); a.set_title(f"{t}, mean and spread over 3 folds"); a.tick_params(axis="x", rotation=15)
    for i, v in enumerate(m_): a.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
names = list(lad); gains = [lad[names[i]].pr.mean() - lad[names[i - 1]].pr.mean() for i in range(1, len(names))]; big = names[1 + int(np.argmax(gains))]
rep.fig(fig, "feature_ladder", f"PR score goes {' -> '.join(f'{lad[n].pr.mean():.2f}' for n in names)} as groups are added. The largest step is at '{big}' ({max(gains):+.2f}). " + pick(gains[-1] > .01, f"The network group still lifts it by {gains[-1]:+.3f}.", f"The network group moves it by {gains[-1]:+.3f}, which is within fold noise ({lad[names[-1]].pr.std():.3f})."), SEC)

# %%
variants = {"plain only": feats(["plain"]), "no balance column (plain + network)": NOBAL, "pre-event columns (a live screen)": PRE, "post-event columns only": POST, "everything": ALL}
with stage("ablation", 600):
    ab = {k: mcv("Boosted trees", v) for k, v in variants.items()}
fig, ax = plt.subplots(figsize=(10, 3.9)); order = list(ab); mm = [ab[k].pr.mean() for k in order]; ee = [ab[k].pr.std() for k in order]
ax.barh(order, mm, xerr=ee, color=[RED if "post" in k or k == "everything" else BLUE for k in order], capsize=3); ax.set_xlabel("PR score (weighted), mean and spread over 3 folds"); ax.set_title("Leak check: how much skill is left without post-event columns?")
for i, v in enumerate(mm): ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
every, pre, nobal = ab["everything"].pr.mean(), ab["pre-event columns (a live screen)"].pr.mean(), ab["no balance column (plain + network)"].pr.mean()
rep.fig(fig, "leak_ablation", f"Everything scores PR {every:.3f}. With only pre-event columns it is {pre:.3f} ({pre-every:+.3f}), and with no balance column at all it is {nobal:.3f}. " + pick(every - pre > .1, "A large share of the apparent skill comes from columns a live system would not have, so the headline model in notebook 03 is the pre-event one.", "Dropping post-event columns costs little, so the pre-event model is nearly as good as the full one."), SEC)
rep.result("PR everything", round(float(every), 4)); rep.result("PR pre-event", round(float(pre), 4)); rep.result("PR no balance column", round(float(nobal), 4))

# %%
groups = {"balances": GROUPS["balances"], "consistency": GROUPS["consistency"], "network": GROUPS["network"], "hour": ["hour"]}
with stage("drop_one", 600):
    dr = {g: mcv("Boosted trees", [c for c in ALL if c not in cs]) for g, cs in groups.items()}
loss = {g: every - r.pr.mean() for g, r in dr.items()}
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(list(loss), list(loss.values()), color=BLUE); ax.axvline(0, color="k", lw=.6); ax.set_xlabel("PR score lost when the group is removed (starting from everything)"); ax.set_title("Drop-one-group check")
top_g = max(loss, key=loss.get)
rep.fig(fig, "drop_one_group", f"PR score lost by removing a group (positive means lost): '{top_g}' {loss[top_g]:+.3f} is the largest; the others are " + ", ".join(f"{g} {v:+.3f}" for g, v in loss.items() if g != top_g) + ". Groups that overlap (balances and consistency hold the same facts) hide each other's value, so a small loss does not mean a useless group.", SEC)

# %% [markdown]
# ## 5. Which model family?
# **Why:** boosted trees are the usual choice for tables like this, but a plain logistic regression, a random forest, and a four-leaf tree are cheap to try. I compare all four on the pre-event columns (the honest set) and on everything.

# %%
with stage("zoo", 900):
    zr = {(mn, cs): mcv(mn, cols) for mn in zoo(NJ) for cs, cols in [("pre-event", PRE), ("everything", ALL)]}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); mods = list(zoo(NJ))
for a, cs in zip(ax, ["pre-event", "everything"]):
    a.bar(mods, [zr[(m_, cs)].pr.mean() for m_ in mods], yerr=[zr[(m_, cs)].pr.std() for m_ in mods], color=BLUE, capsize=3); a.set_title(f"PR score, {cs} columns"); a.tick_params(axis="x", rotation=18); a.set_ylim(0, 1.02)
    for i, m_ in enumerate(mods): a.text(i, zr[(m_, cs)].pr.mean(), f"{zr[(m_, cs)].pr.mean():.2f}", ha="center", va="bottom", fontsize=8)
bm = max(mods, key=lambda m_: zr[(m_, "pre-event")].pr.mean()); sm_ = zr[("Small tree (4 leaves)", "pre-event")].pr.mean()
rep.fig(fig, "model_comparison", f"On pre-event columns the best family is {bm} (PR {zr[(bm, 'pre-event')].pr.mean():.3f}); the four-leaf tree reaches {sm_:.3f} and boosted trees {zr[('Boosted trees', 'pre-event')].pr.mean():.3f}. Gaps of less than one spread ({zr[(bm, 'pre-event')].pr.std():.3f}) are within fold noise. " + pick(bm != "Boosted trees", "Boosted trees do not win on development here; a simpler family does as well or better.", "Boosted trees come out on top.") + " All four sit within a few thousandths of each other, which the zero-to-one axis hides.", SEC)
fig, ax = plt.subplots(figsize=(8, 3.8)); x = [f"{a}-{b}" for a, b in FOLDS]
for m_, c in zip(mods, [GREY, GREEN, BLUE, RED]): r = zr[(m_, "pre-event")]; ax.plot(r.fold, r.pr, marker="o", label=m_, color=c)
ax.set_ylabel("PR score"); ax.set_xlabel("test window (steps)"); ax.legend(fontsize=8); ax.set_title("Same ranking of models in every window? (pre-event columns)")
win = [max(mods, key=lambda m_: zr[(m_, "pre-event")].pr.iloc[i]) for i in range(len(FOLDS)) if len(zr[(mods[0], "pre-event")]) > i]
rep.fig(fig, "fold_stability", f"The best model in each window is {', '.join(win)}. " + pick(len(set(win)) == 1, "The same family wins every window, so the choice is stable.", "The winner changes between windows, so differences between families are small compared with window-to-window noise."), SEC)

# %% [markdown]
# ## 6. A small tuning grid
# **Why:** boosted trees have dials. I try a small grid (tree depth, learning rate, number of rounds) on a 40% sample of the training normals with the same three folds. Keeping it small stops me from fitting the folds' luck.

# %%
grid = [(d, lr, it) for d in (3, 5, 7) for lr in (.05, .15) for it in (60, 150)]
with stage("tuning", 900):
    tune = pd.DataFrame([{"depth": d, "lr": lr, "rounds": it, "pr": mcv("tune", PRE, HGB(max_depth=d, learning_rate=lr, max_iter=it, random_state=SEED), thin=.4).pr.mean()} for d, lr, it in grid])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a, it in zip(ax, (60, 150)):
    p_ = tune[tune.rounds == it].pivot(index="depth", columns="lr", values="pr"); im = a.imshow(p_.values, cmap="Blues", aspect="auto"); a.set_xticks(range(len(p_.columns)), p_.columns); a.set_yticks(range(len(p_.index)), p_.index); a.set_xlabel("learning rate"); a.set_ylabel("depth"); a.set_title(f"{it} rounds"); a.grid(False)
    for i in range(p_.shape[0]):
        for j in range(p_.shape[1]): a.text(j, i, f"{p_.values[i, j]:.3f}", ha="center", va="center", fontsize=8)
bt = tune.loc[tune.pr.idxmax()]; default_pr = tune[(tune.depth == 5) & (tune.lr == .15) & (tune.rounds == 150)].pr.iloc[0]
rep.fig(fig, "tuning_grid", f"Best cell: depth {int(bt.depth)}, learning rate {bt.lr}, {int(bt.rounds)} rounds, PR {bt.pr:.3f}. The spread across all {len(tune)} cells is {tune.pr.max()-tune.pr.min():.3f}" + pick(tune.pr.max() - tune.pr.min() < .03, ", so the dials matter little here.", ", so the dials do matter."), SEC)
TUNED = dict(max_depth=int(bt.depth), learning_rate=float(bt.lr), max_iter=int(bt.rounds), random_state=SEED)
tuned_full = mcv("tuned", PRE, HGB(**TUNED)); print("tuned on full folds:", ms(tuned_full), "default:", ms(mcv("Boosted trees", PRE)))

# %% [markdown]
# ## 7. Does older data help?
# **Why:** a fraud pattern can change. If recent hours predict better than all past hours, an old window just adds stale rows. Train on all past hours, the last 300 hours, and the last 150 hours, then test in the same windows.

# %%
with stage("window", 600):
    wn = {nm: mcv("Boosted trees", PRE, window=w) for nm, w in [("all past hours", None), ("last 300 hours", 300), ("last 150 hours", 150)]}
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.bar(list(wn), [r.pr.mean() for r in wn.values()], yerr=[r.pr.std() for r in wn.values()], color=BLUE, capsize=3); ax.set_ylabel("PR score"); ax.set_title("Training window")
best_w = max(wn, key=lambda k: wn[k].pr.mean())
rep.fig(fig, "training_window", f"Scores are " + ", ".join(f"{k} {r.pr.mean():.3f}" for k, r in wn.items()) + f". The best window is '{best_w}'. " + pick(best_w == "all past hours", "Older data helps (or at least does not hurt), so the exam model trains on everything before it.", pick(max(r.pr.mean() for r in wn.values()) - wn["all past hours"].pr.mean() > 2 * max(r.pr.std() for r in wn.values()), "Recent data scores higher by more than the fold noise, so older rows add little here.", "The gap between windows is within the fold noise, so this does not show that recent data is better.")), SEC)
rep.result("best training window", best_w)

# %% [markdown]
# ## 8. Are the weights doing their job?
# **Why:** I thinned the normals to 5%. Two checks: (a) what if I ignored the weights when scoring (shows how misleading raw sample numbers would be); (b) does the model change if I train on even fewer normals (halving, then quartering the sample)?

# %%
oo = oof(zoo(NJ)["Boosted trees"], dev, PRE)
pr_w, pr_u = average_precision_score(oo.is_fraud, oo.p, sample_weight=oo.w), average_precision_score(oo.is_fraud, oo.p)
rw, pw = topk(oo.is_fraud, oo.p, oo.w); ru, pu = topk(oo.is_fraud, oo.p, np.ones(len(oo)))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); ax[0].bar(["unweighted", "weighted"], [pr_u, pr_w], color=[RED, BLUE]); ax[0].set_title("PR score of the same predictions")
ax[1].bar(["unweighted", "weighted"], [pu, pw], color=[RED, BLUE]); ax[1].set_title(f"Precision inside the top {BUDGET*100:.1f}% slice")
rep.fig(fig, "weighted_vs_unweighted", f"Same predictions, two ways of counting: PR {pr_u:.3f} unweighted against {pr_w:.3f} weighted, and precision in the review slice {pu:.3f} against {pw:.3f}. " + pick(pr_u > pr_w, "Ignoring weights makes the model look better than it is on real traffic, because normals are scarce in the sample.", "Weighting changes the numbers little here."), SEC)
fr_ = {f: mcv("Boosted trees", PRE, thin=f) for f in (.25, .5, 1.0)}
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.errorbar([f * D.NORMAL_SHARE * 100 for f in fr_], [r.pr.mean() for r in fr_.values()], yerr=[r.pr.std() for r in fr_.values()], marker="o", color=BLUE, capsize=3); ax.set_xscale("log"); ax.set_xlabel("share of ALL normal rows used for training (%)"); ax.set_ylabel("PR score (weighted, full test windows)"); ax.set_title("Does the score depend on how many normals I kept?")
sp = max(r.pr.mean() for r in fr_.values()) - min(r.pr.mean() for r in fr_.values())
rep.fig(fig, "normal_share_sensitivity", f"Training on {D.NORMAL_SHARE*25:.2f}%, {D.NORMAL_SHARE*50:.2f}% and {D.NORMAL_SHARE*100:.1f}% of normal rows gives PR " + ", ".join(f"{r.pr.mean():.3f}" for r in fr_.values()) + f" (range {sp:.3f}). " + pick(sp < .03, "The score barely moves, so a 5% sample is enough.", "More normals still help, so a larger sample could be worth it."), SEC)

# %% [markdown]
# ## 9. A rule list an analyst can read
# **Why:** fraud teams must explain alerts. A tree with a handful of leaves turns into plain if-then rules. I build it only from columns known before the money moves. I let the number of leaves grow from 2 to 8 and pick the smallest tree that gets within 95% of the best tree's PR score.

# %%
leaves = list(range(2, 9))
with stage("rules", 600):
    rl = {k: mcv(f"tree{k}", READABLE, DecisionTreeClassifier(max_leaf_nodes=k, min_samples_leaf=20, random_state=SEED)) for k in leaves}
mp = [rl[k].pr.mean() for k in leaves]; K = next(k for k in leaves if rl[k].pr.mean() >= .95 * max(mp)); bt_pr = mcv("Boosted trees", PRE).pr.mean()
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.errorbar(leaves, mp, yerr=[rl[k].pr.std() for k in leaves], marker="o", color=BLUE, capsize=3, label="small tree"); ax.axhline(bt_pr, color=RED, ls="--", label="boosted trees (pre-event)"); ax.axvline(K, color=GREY, ls=":")
ax.set_xlabel("number of leaves (rules)"); ax.set_ylabel("PR score"); ax.legend(); ax.set_title("How small can the rule list be?")
rep.fig(fig, "rule_list_size_curve", f"A tree with {K} leaves reaches PR {rl[K].pr.mean():.3f}, which is {pct(rl[K].pr.mean() / max(max(mp), 1e-9), 0)} of the best small tree ({max(mp):.3f}). Boosted trees reach {bt_pr:.3f}, so the readable list gives up {abs(bt_pr - rl[K].pr.mean()):.3f} PR to stay readable.", SEC)
rep.result("rule list leaves", K)
tree = clone(DecisionTreeClassifier(max_leaf_nodes=K, min_samples_leaf=20, random_state=SEED)).fit(dev[READABLE], dev.is_fraud); rt = rule_table(tree, dev, READABLE); rt["precision"] = rt.precision.round(3); rt["share_of_all_fraud"] = rt.share_of_all_fraud.round(3); rt["real_rows"] = rt.real_rows.round(0).astype(int)
print(rt.to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(12, .8 * len(rt) + 1)); ax.axis("off")
tb = ax.table(cellText=[[wrap(r_[0])] + list(r_[1:]) for r_ in rt.values], colLabels=["rule", "rows hit", "% fraud", "% of all fraud"], loc="center", cellLoc="left", colWidths=[.58, .12, .15, .15]); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 2.6)
top = rt.iloc[0]
rep.fig(fig, "rule_list_table", f"The {K}-leaf rule list on the development period. The sharpest rule ('{top.rule}') covers {n_(top.real_rows)} real rows, of which {pct(top.precision, 0)} are fraud, and holds {pct(top.share_of_all_fraud, 0)} of all fraud. These are in-sample counts for reading; the exam gives honest ones.", SEC)

# %% [markdown]
# ## 10. How far does a review budget go?
# **Why:** analysts have a fixed capacity. For each model I sort development test rows by score, review from the top, and measure what share of all fraud has been found after looking at 0.05%, 0.1%, ... 5% of real transactions.

# %%
shares = [.0005, .001, .002, .005, .01, .02, .05]
oo_t = oof(DecisionTreeClassifier(max_leaf_nodes=K, min_samples_leaf=20, random_state=SEED), dev, READABLE)
curves = {"boosted trees (pre-event)": oo.p, "boosted trees (everything)": oof(zoo(NJ)["Boosted trees"], dev, ALL).p, f"{K}-leaf rule list": oo_t.p, "bigger amount = riskier": oo.amount}
fig, ax = plt.subplots(figsize=(8, 4.2))
for (k, p_), c in zip(curves.items(), [BLUE, RED, GREEN, GREY]): ax.plot([x * 100 for x in shares], [topk(oo.is_fraud, p_.values + 1e-9 * np.random.default_rng(2).random(len(p_)), oo.w, x)[0] for x in shares], marker="o", color=c, label=k)
ax.set_xscale("log"); ax.set_xlabel("share of real transactions reviewed (%)"); ax.set_ylabel("share of all fraud found"); ax.legend(fontsize=8); ax.set_title("Fraud found against review effort")
r_pre = topk(oo.is_fraud, oo.p.values, oo.w)[0]; r_rule = topk(oo.is_fraud, oo_t.p.values + 1e-9 * np.random.default_rng(2).random(len(oo_t)), oo.w)[0]; r_amt = topk(oo.is_fraud, oo.amount.values, oo.w)[0]
rep.fig(fig, "budget_curve", f"At a {BUDGET*100:.1f}% review budget the pre-event boosted model finds {pct(r_pre, 0)} of all fraud, the {K}-leaf rule list {pct(r_rule, 0)}, and 'bigger amount = riskier' {pct(r_amt, 0)}. Rule lists give few distinct scores, so ties are broken at random.", SEC)
oo_tuned = oof(HGB(**TUNED), dev, PRE)         # the final model is the tuned one, so the alert line comes from ITS out-of-fold scores
_o = np.argsort(-oo_tuned.p.values, kind="stable"); _cw = np.cumsum(oo_tuned.w.values[_o]); thr = float(oo_tuned.p.values[_o][min(np.searchsorted(_cw, BUDGET * _cw[-1]), len(_o) - 1)])   # score of the last row the review budget reaches, on real-scale weights

# %% [markdown]
# ## 11. Save what notebook 03 needs
# **Why:** the final models are fitted once on the whole development period and saved. Notebook 03 loads them and nothing is refitted on the exam.

# %%
final = {"boost_pre": fit(HGB(**TUNED), dev, PRE), "boost_all": fit(HGB(**TUNED), dev, ALL), "boost_nobal": fit(HGB(**TUNED), dev, NOBAL), "logit_pre": fit(zoo(NJ)["Logistic regression"], dev, PRE),
         "rules": tree}
D.CACHE.mkdir(parents=True, exist_ok=True); joblib.dump(final, D.CACHE / "models.joblib")
json.dump({"tuned": TUNED, "rule_leaves": int(K), "threshold": thr, "cv_pr_pre": float(ms(tuned_full)[0]), "cv_pr_all": float(every), "cv_pr_nobal": float(nobal), "cv_pr_rules": float(rl[K].pr.mean()), "dev_oof_rate": float(np.average(oo.is_fraud, weights=oo.w))}, open(D.CACHE / "dev_summary.json", "w"))
print("saved", list(final), "| figures so far:", rep.count())
