# %% [markdown]
# # ESC-50, part 2: models, tested the way they will really be used
#
# **The question.** Which way of describing a sound and which model name the class best, when the test clips come from recordings the model has never heard?
#
# **How I test.** Only folds 1 to 4 are used here (1,600 clips). I train on three of them and test on the fourth, four times (**leave one fold out**), using the dataset's own folds. Fold 5 is the sealed exam for notebook 03 and a helper raises an error if any code here touches it.
#
# **What I do, in order**
# 1. Dumb baselines first, so every model has to beat something.
# 2. Prove why the official folds matter: the same models with a random split.
# 3. Plain averages against averages over the non-silent frames only.
# 4. Model line-up, small tuning on a sample, ablations, learning curve.
# 5. Augmentation: does adding changed copies of the training sounds help, and does it help when the test sound is noisy?
# 6. A small CNN on the spectrogram pictures (only if the machine has torch and time).
#
# **Hypotheses, written before running anything**
# * **A** Averaging over active frames only beats plain averages by at least 1 point.
# * **B** A random split gives clearly higher accuracy than the official folds (more than 3 points) because clips of one recording leak across.
# * **C** An RBF support vector machine beats the best random-forest style model.
# * **D** No feature group is essential: dropping any single one costs less than 2 points.
# * **E** Adding augmented copies (shift and gain, noise, speed) raises clean accuracy by at least 1 point.
# * **F** Noise augmentation helps most when the test clips are noisy.
# * **G** A small CNN on log-mels beats the best hand-made-feature model.
#
# **Words**
# * **Accuracy**: share of clips named correctly. Random guessing scores 1 in 50.
# * **SVM (RBF)**: a model that draws curved borders between classes in feature space.
# * **Augmentation**: making extra training clips by slightly changing real ones.
# * **SNR**: signal-to-noise ratio in dB. 20 dB is a quiet hiss, 0 dB is as loud as the sound itself.

# %%
import sys, pathlib, warnings, os, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from reportkit import Report, stage
from data import SMOKE, OUT, CACHE, load_meta, build_cache, folds_dev, dev_idx, assert_dev_only, aug_features
from models import zoo, cv_oof, fit_eval, SEED
from plots import super_legend, class_table, SUPER_COLORS, pct, pts
from audio import FEATURE_GROUPS
rep = Report(OUT); rng = np.random.default_rng(SEED)
meta = load_meta(); cache = build_cache(meta)
Xa, Xp = cache["X_active"], cache["X_all"]; names, groups = list(cache["names"]), cache["groups"]
y = meta.target.values; folds = folds_dev(meta); dev = dev_idx(meta); assert_dev_only(dev, meta)
for tr, va in folds: assert_dev_only(np.r_[tr, va], meta)
NF = len(folds); chance = 1 / len(np.unique(y))
Z = (Xa - Xa.mean(0)) / (Xa.std(0) + 1e-9)
Z_ = zoo(names)
def cv(make, X, fl=None, tag=None):
    a, p = cv_oof(make, X, y, fl or folds); return a, p
def fold_dots(ax, accs, labels, colors=None, h=False):
    for i, a in enumerate(accs):
        ax.bar(i, a.mean(), color=(colors[i] if colors else "#4c78a8"), alpha=.75, yerr=a.std(), capsize=3); ax.scatter([i] * len(a), a, c="k", s=9, zorder=3)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8); ax.set_ylabel("accuracy (4 test folds)")
print(len(dev), "development clips,", NF, "folds, chance", pct(chance, 1))

# %% [markdown]
# ## 1. Dumb baselines
# **Why:** a model that cannot beat "always say the most common class" or "take the nearest class average" has learned nothing. A tiny tree on only two numbers (how loud, how bright) shows what a simple rule can do.

# %%
base_names = ["Majority class", "Nearest class centroid", "Two-feature tree (loudness, brightness)"]
res = {}
with stage("baselines", 600):
    for n in base_names: res[n] = cv(Z_[n], Xa)[0]
fig, ax = plt.subplots(figsize=(7, 3.8)); fold_dots(ax, [res[n] for n in base_names], [n.split(" (")[0] for n in base_names]); ax.axhline(chance, color="r", ls="--", lw=.8)
best_b = max(base_names, key=lambda n: res[n].mean())
rep.fig(fig, "baselines", f"Chance is {pct(chance,1)}. The nearest class average gets {pct(res[base_names[1]].mean(),1)} and a tree on loudness and brightness alone gets {pct(res[base_names[2]].mean(),1)}; the best dumb rule is {best_b.split(' (')[0].lower()} at {pct(res[best_b].mean(),1)}, which every real model must beat.", "Baselines and validation")
rep.result("baseline best dev accuracy %", 100 * res[best_b].mean()); rep.result("baseline best rule", best_b)

# %% [markdown]
# ## 2. Why the official folds matter
# **Why:** I compare the same two models under three ways of making four test groups:
# * **official folds** (what I use),
# * **random split** (shuffle clips, ignore the recordings),
# * **grouped random split** (random, but clips of one recording stay together).
# If the random split scores higher, the model got credit for recognising a recording it had heard before.

# %%
devfold_rows = dev
def split_to_folds(kind, seed):
    if kind == "random": it = StratifiedKFold(NF, shuffle=True, random_state=seed).split(dev, y[dev])
    else: it = StratifiedGroupKFold(NF, shuffle=True, random_state=seed).split(dev, y[dev], meta.src_file.values[dev])
    return [(dev[a], dev[b]) for a, b in it]
leak = {}
with stage("leak test", 900):
    for mname in ["SVM (RBF)", "Extra trees"]:
        leak[(mname, "official folds")] = cv(Z_[mname], Xa)[0].mean()
        for kind in ["random", "grouped"]:
            leak[(mname, kind)] = float(np.mean([cv(Z_[mname], Xa, split_to_folds(kind, s))[0].mean() for s in (0, 1)]))
labs = ["official folds", "grouped", "random"]
fig, ax = plt.subplots(figsize=(7, 3.8)); w = .38
for k, mname in enumerate(["SVM (RBF)", "Extra trees"]): ax.bar(np.arange(3) + k * w, [leak[(mname, l)] for l in labs], w, label=mname)
ax.set_xticks(np.arange(3) + w / 2); ax.set_xticklabels(["official folds", "grouped random\n(same recording together)", "plain random"]); ax.set_ylabel("accuracy"); ax.legend()
gap = {m: leak[(m, "random")] - leak[(m, "official folds")] for m in ["SVM (RBF)", "Extra trees"]}
okB = max(gap.values()) > .03
rep.fig(fig, "leak_split_types", f"With the same models, a plain random split scores {pts(gap['SVM (RBF)'])} (SVM) and {pts(gap['Extra trees'])} (extra trees) above the official folds; grouping by recording gives {pts(leak[('SVM (RBF)','grouped')]-leak[('SVM (RBF)','official folds')])} above for the SVM. Hypothesis B (more than 3 points) is {'confirmed' if okB else 'rejected'}.", "Baselines and validation")
rep.result("B random split gap vs official folds (points, SVM)", 100 * gap["SVM (RBF)"]); rep.result("B confirmed", bool(okB))
def nn_same_source(fl):
    out = []
    for tr, va in fl:
        d = ((Z[va][:, None, :] - Z[tr][None, :, :]) ** 2).sum(2); j = d.argmin(1)
        out.append((meta.src_file.values[tr][j] == meta.src_file.values[va]).mean())
    return float(np.mean(out))
nn = {"official folds": nn_same_source(folds), "grouped random": nn_same_source(split_to_folds("grouped", 0)), "plain random": nn_same_source(split_to_folds("random", 0))}
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar(nn.keys(), nn.values(), color=["#54a24b", "#f58518", "#e45756"]); ax.set_ylabel("test clips whose nearest training clip\ncomes from the same recording")
rep.fig(fig, "leak_nearest_same_source", f"For {pct(nn['plain random'],1)} of test clips under a random split the closest training clip is from the same recording, against {pct(nn['official folds'],1)} with the official folds: this is the direct measure of how much a random split lets a model look the answer up.", "Baselines and validation")
rep.result("nearest training clip same recording % (random)", 100 * nn["plain random"]); rep.result("nearest training clip same recording % (official)", 100 * nn["official folds"])

# %% [markdown]
# ## 3. Plain averages against silence-aware averages
# **Why:** hypothesis A. Part 1 (H10) showed that padded clips change a lot when only sounding frames are averaged. Does that help the model?

# %%
with stage("silence", 600):
    a_act = cv(Z_["SVM (RBF)"], Xa)[0]; a_all = cv(Z_["SVM (RBF)"], Xp)[0]
d = a_act - a_all
fig, ax = plt.subplots(figsize=(5.5, 3.8)); fold_dots(ax, [a_all, a_act], ["all frames", "active frames only"], ["#999999", "#54a24b"])
okA = d.mean() >= .01
rep.fig(fig, "silence_aware", f"Active-frame averages score {pct(a_act.mean(),1)} against {pct(a_all.mean(),1)} for plain averages (gain {pts(d.mean())}, better in {int((d>0).sum())} of {NF} folds). Hypothesis A (at least 1 point) is {'confirmed' if okA else 'rejected'}.", "Baselines and validation")
rep.result("A active minus plain accuracy (points)", 100 * d.mean()); rep.result("A confirmed", bool(okA))
Xuse = Xa if d.mean() >= 0 else Xp; USE_ACTIVE = bool(d.mean() >= 0); rep.result("feature version used from here", "active frames" if USE_ACTIVE else "all frames")

# %% [markdown]
# ## 4. The line-up
# **Why:** one feature table, seven kinds of model with their default settings, all tested with the same four folds. Boosted trees are left out on purpose: with 50 classes they train 50 trees per round and the time is not worth it for a table this small.

# %%
zoo_names = ["Logistic regression", "k nearest neighbours (k=5)", "SVM (RBF)", "Random forest", "Extra trees"]
zres, zpred = {}, {}
with stage("model zoo", 1500):
    for n in zoo_names:
        t = time.time(); zres[n], zpred[n] = cv(Z_[n], Xuse); print(f"  {n}: {zres[n].mean():.3f} +- {zres[n].std():.3f} ({time.time()-t:.0f}s)")
order = sorted(zoo_names, key=lambda n: -zres[n].mean())
fig, axs = plt.subplots(1, 2, figsize=(13, 4)); fold_dots(axs[0], [zres[n] for n in order], order)
for n in order[:3]: axs[1].plot(range(1, NF + 1), zres[n], "o-", label=n)
axs[1].set_xlabel("fold used as test"); axs[1].set_ylabel("accuracy"); axs[1].legend(fontsize=8); axs[1].set_xticks(range(1, NF + 1))
forest = max(["Random forest", "Extra trees"], key=lambda n: zres[n].mean()); okC = zres["SVM (RBF)"].mean() > zres[forest].mean()
spread = max(zres[order[0]]) - min(zres[order[0]])
rep.fig(fig, "model_zoo", f"Default settings, mean over {NF} folds: best is {order[0]} at {pct(zres[order[0]].mean(),1)}, worst is {order[-1]} at {pct(zres[order[-1]].mean(),1)}. The best model's folds vary by {pts(spread)} between easiest and hardest fold, which is the size of difference I should not trust. SVM against the best forest ({forest}): {pts(zres['SVM (RBF)'].mean()-zres[forest].mean())}, hypothesis C {'confirmed' if okC else 'rejected'}.", "Models")
rep.result("C confirmed", bool(okC)); rep.result("default model line-up best", order[0])

# %% [markdown]
# ## 5. Small tuning on a sample
# **Why:** I search a small grid on a 40% sample of each fold (the same folds, fewer clips) to keep this fast, then re-test the winner on all development clips. The test folds are still never used for choosing.

# %%
sub = np.concatenate([rng.choice(v, int(len(v) * .4), replace=False) for _, v in folds]); sub_set = set(sub)
sfolds = [(np.array([i for i in tr if i in sub_set]), np.array([i for i in va if i in sub_set])) for tr, va in folds]
nfe = Xuse.shape[1]
Cs, gs = [1, 3, 10, 30, 100], [.25, 1, 4]
grid = np.zeros((len(gs), len(Cs)))
with stage("SVM grid", 900):
    for i, g in enumerate(gs):
        for j, C in enumerate(Cs):
            m = clone(Z_["SVM (RBF)"]).set_params(svc__C=C, svc__gamma=g / nfe); grid[i, j] = cv(m, Xuse, sfolds)[0].mean()
bi, bj = np.unravel_index(grid.argmax(), grid.shape)
fig, ax = plt.subplots(figsize=(6, 3.4)); im = ax.imshow(grid, cmap="viridis", aspect="auto"); ax.set_xticks(range(len(Cs))); ax.set_xticklabels(Cs); ax.set_yticks(range(len(gs))); ax.set_yticklabels([f"{g}/features" for g in gs]); ax.set_xlabel("C (strictness)"); ax.set_ylabel("gamma (how curvy)"); ax.grid(False)
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]): ax.text(j, i, f"{grid[i,j]*100:.0f}", ha="center", va="center", color="w", fontsize=8)
plt.colorbar(im, ax=ax)
rep.fig(fig, "svm_tuning_grid", f"On the 40% sample the best SVM setting is C={Cs[bj]}, gamma={gs[bi]}/features at {pct(grid.max(),1)}; the worst corner scores {pct(grid.min(),1)}, so settings matter by {pts(grid.max()-grid.min())} here and the top settings are {'close' if np.sort(grid.ravel())[-2] > grid.max() - .01 else 'separated'}.", "Models")
lrC, ks = [.003, .01, .03, .1, .3, 1], [1, 3, 5, 9, 15]
lr_sc, kn_sc = [], []
with stage("LR and kNN sweeps", 900):
    for C in lrC: lr_sc.append(cv(clone(Z_["Logistic regression"]).set_params(logisticregression__C=C), Xuse, sfolds)[0].mean())
    for k in ks: kn_sc.append(cv(clone(Z_["k nearest neighbours (k=5)"]).set_params(kneighborsclassifier__n_neighbors=k), Xuse, sfolds)[0].mean())
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4)); axs[0].semilogx(lrC, lr_sc, "o-"); axs[0].set_xlabel("logistic regression C"); axs[0].set_ylabel("accuracy"); axs[1].plot(ks, kn_sc, "o-", color="#f58518"); axs[1].set_xlabel("neighbours k")
bC, bk = lrC[int(np.argmax(lr_sc))], ks[int(np.argmax(kn_sc))]
rep.fig(fig, "lr_knn_tuning", f"Logistic regression peaks at C={bC} ({pct(max(lr_sc),1)}) and k nearest neighbours at k={bk} ({pct(max(kn_sc),1)}); the nearest-neighbour curve {'falls' if kn_sc[-1] < kn_sc[int(np.argmax(kn_sc))] else 'is flat'} for larger k.", "Models")
tuned = {"SVM (RBF)": dict(svc__C=Cs[bj], svc__gamma=gs[bi] / nfe), "Logistic regression": dict(logisticregression__C=bC), "k nearest neighbours (k=5)": dict(kneighborsclassifier__n_neighbors=bk)}
tres = {}
with stage("tuned on all dev", 900):
    for n, p in tuned.items(): tres[n], _ = cv(clone(Z_[n]).set_params(**p), Xuse)
for n in zoo_names:
    if n not in tres: tres[n] = zres[n]
bestn = max(tres, key=lambda n: tres[n].mean())
fig, ax = plt.subplots(figsize=(8, 3.8)); o = sorted(tres, key=lambda n: -tres[n].mean()); fold_dots(ax, [tres[n] for n in o], o)
rep.fig(fig, "tuned_models", f"After tuning: best is {bestn} at {pct(tres[bestn].mean(),1)} (+-{pct(tres[bestn].std(),1)} across folds). Tuning moved the SVM by {pts(tres['SVM (RBF)'].mean()-zres['SVM (RBF)'].mean())} and logistic regression by {pct(tres['Logistic regression'].mean()-zres['Logistic regression'].mean(),1)}.", "Models")
rep.result("best tuned model (dev)", bestn); rep.result("best tuned dev accuracy %", 100 * tres[bestn].mean())

# %% [markdown]
# ## 6. Ablation and learning curve (tuned SVM)
# **Why (ablation):** which of the six feature groups matter? Single group alone, and everything except that group. **Why (learning curve):** will more recordings help? If accuracy keeps climbing as I add training clips, data is the limit. If it flattens, the model or the features are.

# %%
SV = clone(Z_["SVM (RBF)"]).set_params(**tuned["SVM (RBF)"])
alone, without = {}, {}
with stage("ablation", 1200):
    for g in FEATURE_GROUPS:
        c = np.where(groups == g)[0]; r = np.where(groups != g)[0]
        m1 = clone(SV).set_params(svc__gamma=1 / max(len(c), 1)); alone[g] = cv(m1, Xuse[:, c])[0]
        m2 = clone(SV).set_params(svc__gamma=1 / max(len(r), 1)); without[g] = cv(m2, Xuse[:, r])[0]
full = tres["SVM (RBF)"]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
axs[0].bar(range(6), [alone[g].mean() for g in FEATURE_GROUPS], color="#4c78a8"); axs[0].set_title("one group alone")
axs[1].bar(range(6), [full.mean() - without[g].mean() for g in FEATURE_GROUPS], color="#e45756"); axs[1].set_title("accuracy lost when the group is removed"); axs[1].axhline(0, color="k", lw=.5)
for a in axs: a.set_xticks(range(6)); a.set_xticklabels(FEATURE_GROUPS, rotation=30, ha="right", fontsize=8)
loss = {g: full.mean() - without[g].mean() for g in FEATURE_GROUPS}; worst = max(loss, key=loss.get); okD = max(loss.values()) < .02
rep.fig(fig, "feature_group_ablation", f"Strongest group alone: {max(alone, key=lambda g: alone[g].mean())} ({pct(max(a.mean() for a in alone.values()),1)}); removing {worst} costs the most ({pts(loss[worst])}). Hypothesis D (no single group costs 2 points or more) is {'confirmed: the groups overlap in what they say' if okD else 'rejected: some group is carrying real weight'}.", "Ablations")
rep.result("D confirmed", bool(okD)); rep.result("most costly group to remove", worst)
fr = [.25, .5, .75, 1.0]; lc = []
with stage("learning curve", 900):
    for f in fr:
        a = []
        for tr, va in folds:
            t2 = np.sort(np.random.default_rng(SEED).choice(tr, max(int(len(tr) * f), 2 * len(np.unique(y))), replace=False))
            a.append(float((fit_eval(SV, Xuse, y, t2, va)[1] == y[va]).mean()))
        lc.append(a)
lc = np.array(lc); fig, ax = plt.subplots(figsize=(6, 3.8)); ax.errorbar([f * len(folds[0][0]) for f in fr], lc.mean(1), lc.std(1), marker="o", capsize=3); ax.set_xlabel("training clips"); ax.set_ylabel("accuracy")
rep.fig(fig, "learning_curve", f"Going from {int(fr[0]*100)}% to 100% of the training clips moves accuracy from {pct(lc[0].mean(),1)} to {pct(lc[-1].mean(),1)}; the last quarter added {pts(lc[-1].mean()-lc[-2].mean())}, so {'more recordings would still help' if lc[-1].mean()-lc[-2].mean() > .01 else 'the curve is flattening'}.", "Ablations")

# %% [markdown]
# ## 7. Augmentation test
# **Why:** 1,200 training clips for 50 classes is small. I make extra copies of the training clips: **shift and gain** (move the sound in time, change volume), **noise** (add a hiss at 10 to 25 dB), **speed** (10% faster or slower, which also moves pitch). Copies are made only for clips inside the training folds, so a validation clip never has a copy in training. The copies are made once, one per clip, with fixed seeds, and this part always uses the active-frame features so original and copies match.

# %%
KINDS = ["shift_gain", "noise", "speed"]
AUG = {}
with stage("augmented features", 3000):
    for k in KINDS: AUG[k] = aug_features(meta, dev, k); print(" ", k, AUG[k].shape)
pos = {r: i for i, r in enumerate(dev)}
def fit_aug(make, tr, kinds):
    Xs = [Xa[tr]] + [AUG[k][[pos[r] for r in tr]] for k in kinds]; ys = np.concatenate([y[tr]] * (1 + len(kinds)))
    return clone(make).fit(np.vstack(Xs), ys)
variants = {"none": [], "shift+gain": ["shift_gain"], "noise": ["noise"], "speed": ["speed"], "all three": KINDS}
ares = {}
with stage("augmentation CV", 1800):
    for v, ks_ in variants.items():
        a = []
        for tr, va in folds: a.append(float((fit_aug(SV, tr, ks_).predict(Xa[va]) == y[va]).mean()))
        ares[v] = np.array(a)
gain = {v: (ares[v] - ares["none"]) for v in variants if v != "none"}
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8)); fold_dots(axs[0], list(ares.values()), list(ares))
axs[1].boxplot(list(gain.values())); axs[1].axhline(0, color="k", lw=.6); axs[1].set_xticks(range(1, len(gain) + 1)); axs[1].set_xticklabels(list(gain), rotation=20, fontsize=8); axs[1].set_ylabel("gain over no augmentation (per fold)")
bv = max(gain, key=lambda v: gain[v].mean()); okE = gain[bv].mean() >= .01
rep.fig(fig, "augmentation_clean", f"On clean test clips the best variant is '{bv}' with a gain of {pts(gain[bv].mean())} (positive in {int((gain[bv]>0).sum())} of {NF} folds); 'all three' gives {pct(gain['all three'].mean(),1)}. Hypothesis E (gain of at least 1 point) is {'confirmed' if okE else 'rejected'}. The spread between folds (one standard deviation) is {pts(ares['none'].std())}, so gains below that are within noise.", "Augmentation")
rep.result("E best augmentation variant", bv); rep.result("E best gain (points)", 100 * gain[bv].mean()); rep.result("E confirmed", bool(okE))
USE_AUG = None
if okE and (gain[bv] > 0).sum() >= NF - 1: USE_AUG = variants[bv]
rep.result("augmentation used in final model", ", ".join(USE_AUG) if USE_AUG else "none")

# %% [markdown]
# ### Does noise augmentation help when the test clips are noisy?
# **Why:** clean accuracy is not what a phone hears. I train on folds 1 to 3 and test on fold 4 after adding white noise to the test clips at 20, 10 and 0 dB SNR. White noise is the same type as the training noise copies, so the result may be too kind to the noise copies (an artefact risk I name here); a different noise type is a next step.

# %%
tr, va = folds[-1]; SNRS = [20, 10, 0]
with stage("noisy test features", 2400):
    NOISY = {s: aug_features(meta, va, "snr", snr=s, seed=5000) for s in SNRS}
fam = {"no augmentation": [], "noise copies": ["noise"], "all three copies": KINDS}
rob = {}
for fname, ks_ in fam.items():
    m = fit_aug(SV, tr, ks_); rob[fname] = [float((m.predict(Xa[va]) == y[va]).mean())] + [float((m.predict(NOISY[s]) == y[va]).mean()) for s in SNRS]
fig, ax = plt.subplots(figsize=(7, 4))
for fname, v in rob.items(): ax.plot(["clean"] + [f"{s} dB" for s in SNRS], v, "o-", label=fname)
ax.set_ylabel("accuracy on fold 4"); ax.set_xlabel("noise added to the test clips (lower dB = louder noise)"); ax.legend()
g0 = rob["noise copies"][3] - rob["no augmentation"][3]; okF = g0 > .02
rep.fig(fig, "noise_robustness", f"With 0 dB noise the model without augmentation scores {pct(rob['no augmentation'][3],1)} and with noise copies {pct(rob['noise copies'][3],1)} (gain {pts(g0)}; clean: {pct(rob['no augmentation'][0],1)} against {pct(rob['noise copies'][0],1)}). Hypothesis F (noise copies help in noise) is {'confirmed' if okF else 'rejected'}; this is one test fold of {len(va)} clips, so one extra correct clip is worth {pts(1/len(va))}.", "Augmentation")
rep.result("F confirmed", bool(okF)); rep.result("accuracy at 0 dB no augmentation %", 100 * rob["no augmentation"][3]); rep.result("accuracy at 0 dB with noise copies %", 100 * rob["noise copies"][3])

# %% [markdown]
# ## 8. Where the best model fails (development folds)
# **Why:** one number hides which classes are weak. This is the out-of-fold prediction of the tuned best model, each clip predicted by a model that never saw its fold. It shapes what I look for in the final exam.

# %%
best_make = clone(Z_[bestn]).set_params(**tuned[bestn]) if bestn in tuned else clone(Z_[bestn])
if bestn == "SVM (RBF)" and USE_AUG:
    pred = np.full(len(y), -1)
    for tr_, va_ in folds: pred[va_] = fit_aug(best_make, tr_, USE_AUG).predict(Xa[va_])
    oof_acc = np.mean([float((pred[va_] == y[va_]).mean()) for _, va_ in folds])
else:
    a_, pred = cv(best_make, Xuse); oof_acc = a_.mean()
ct = class_table(meta); pc = pd.Series(pred[dev] == y[dev]).groupby(y[dev]).mean().reindex(ct.target)
fig, ax = plt.subplots(figsize=(12, 3.8)); o = np.argsort(pc.values)
ax.bar(range(len(o)), pc.values[o], color=[SUPER_COLORS[ct.super[i]] for i in o]); ax.set_xticks(range(len(o))); ax.set_xticklabels([ct.category[i].replace("_", " ") for i in o], rotation=90, fontsize=7); ax.set_ylabel("accuracy on development folds"); super_legend(ax, "upper left")
rep.fig(fig, "dev_per_class_accuracy", f"Per-class accuracy runs from {pct(pc.min())} ({ct.category[o[0]].replace('_',' ')}) to {pct(pc.max())} ({ct.category[o[-1]].replace('_',' ')}); {int((pc==0).sum())} classes are never right and {int((pc>=.8).sum())} are right at least 80% of the time.", "Error preview")
sg = pd.crosstab(meta.super.values[dev], meta.super.values[pred[dev]], normalize="index"); sg = sg.reindex(index=list(sg.index), columns=list(sg.index)).fillna(0)
fig, ax = plt.subplots(figsize=(5.6, 4.6)); im = ax.imshow(sg.values, cmap="Blues", vmin=0, vmax=1); ax.set_xticks(range(len(sg))); ax.set_xticklabels(sg.columns, rotation=30, ha="right", fontsize=7); ax.set_yticks(range(len(sg))); ax.set_yticklabels(sg.index, fontsize=7); ax.grid(False)
for i in range(len(sg)):
    for j in range(len(sg)): ax.text(j, i, f"{sg.values[i,j]*100:.0f}", ha="center", va="center", fontsize=8, color="w" if sg.values[i, j] > .5 else "k")
ax.set_xlabel("predicted group"); ax.set_ylabel("true group")
offd = sg.values.copy(); np.fill_diagonal(offd, 0); i_, j_ = np.unravel_index(offd.argmax(), offd.shape)
rep.fig(fig, "dev_group_confusion", f"On average {pct(np.mean(np.diag(sg.values)))} of the clips of a group are predicted as a class of that group. The biggest leak between groups is {sg.index[i_]} read as {sg.columns[j_]} ({pct(offd[i_, j_])}).", "Error preview")

# %% [markdown]
# ## 9. A small CNN on the spectrogram pictures
# **Why:** hypothesis G. In place of 207 hand-made numbers the CNN looks at the 64 by 214 spectrogram. To keep this cheap I train on folds 1-3 and test on fold 4 only (one split), with a time budget, and compare with the SVM on the same split. It is trained from scratch, no pre-training, which is a real limit with 1,200 clips.

# %%
import cnn as C
EPOCHS, SECONDS = int(os.environ.get("CNN_EPOCHS", "25")), int(os.environ.get("CNN_SECONDS", "900"))
tr, va = folds[-1]; svm_same = float((fit_eval(SV if not USE_AUG else SV, Xuse, y, tr, va)[1] == y[va]).mean())
if USE_AUG: svm_same = float((fit_aug(SV, tr, USE_AUG).predict(Xa[va]) == y[va]).mean())
cnn_res = {}
if C.HAVE_TORCH:
    LM = cache["logmel"]; cl = np.unique(y)
    with stage("cnn", SECONDS + 600):
        sv, hist, npar = C.train_cnn(LM[tr], y[tr], LM[va], y[va], cl, epochs=EPOCHS, seconds=SECONDS, threads=int(os.environ.get("CNN_THREADS", "2")))
    h = pd.DataFrame(hist); cnn_acc = float((cl[sv.argmax(1)] == y[va]).mean())
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6)); axs[0].plot(h.epoch, h.train_loss); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("training loss"); axs[1].plot(h.epoch, h.val_acc, color="#f58518"); axs[1].axhline(svm_same, color="k", ls="--", label="SVM, same split"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("accuracy on fold 4"); axs[1].legend()
    okG = cnn_acc > svm_same
    rep.fig(fig, "cnn_training", f"The CNN ({npar:,} weights, {len(h)} epochs, {h.seconds.iloc[-1]:.0f}s) reaches {pct(cnn_acc,1)} on fold 4 against {pct(svm_same,1)} for the SVM on the same split. Hypothesis G is {'confirmed' if okG else 'rejected'}; the validation curve {'is still rising at the end, so more epochs could change the answer' if len(h) > 3 and h.val_acc.iloc[-1] > h.val_acc.iloc[-3] + .01 else 'has levelled off'}; one split of {len(va)} clips, so differences under about 3 points are noise.", "CNN")
    cnn_res = dict(acc=cnn_acc, epochs=len(h), params=npar); rep.result("G CNN fold-4 accuracy %", 100 * cnn_acc); rep.result("G SVM fold-4 accuracy %", 100 * svm_same); rep.result("G confirmed", bool(okG))
else:
    print("torch is not installed here: CNN part skipped"); rep.result("G confirmed", "not run (no torch)")

# %% [markdown]
# ## 10. What goes into the final exam
# The rule is fixed now, before fold 5 is opened: **the best tuned model by mean accuracy on folds 1-4**, with augmentation only if it passed the rule above (gain of at least 1 point and better in all but at most one fold).

# %%
cfg = dict(model=bestn, params={k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in tuned.get(bestn, {}).items()},
           features="active" if (USE_ACTIVE or USE_AUG) else "all", augment=USE_AUG or [], dev_accuracy=float(tres[bestn].mean()), dev_std=float(tres[bestn].std()),
           svm_params={k: float(v) for k, v in tuned["SVM (RBF)"].items()}, lr_C=float(bC), baseline_best=best_b, cnn=cnn_res)
(CACHE / "chosen.json").write_text(json.dumps(cfg, indent=1)); print(json.dumps(cfg, indent=1))
rep.result("final model choice", f"{bestn}{' + augmentation' if USE_AUG else ''}"); rep.result("figures after notebook 02", rep.count())
