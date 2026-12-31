# %% [markdown]
# # ESC-50, part 3: the sealed fold, opened once
#
# **What this part does.** Notebooks 0 to 2 never touched fold 5 (400 clips). Notebook 02 wrote down the final choice in `chosen.json` before this notebook existed. Now I train that choice on folds 1-4, score fold 5 **once**, and spend the rest of the notebook understanding the answer: how sure am I, which sounds get mixed up and why, and what the model listens to.
#
# **Rules I keep**
# * One exam run. No tuning after seeing a number. If something looks off I report it, I do not retrain to fix it.
# * Uncertainty is measured by redrawing whole **source recordings** (not single clips), because clips cut from the same recording are not independent.
# * Interpretation uses two methods (shuffling feature groups and SHAP) and I check whether they agree.
#
# **Words**
# * **Bootstrap**: redraw the 400 test clips (with whole source recordings drawn together) 200 times and see how much accuracy moves. The middle 95% of those redraws is the range.
# * **Top-k accuracy**: the right class is among the model's k best guesses.
# * **Permutation importance**: scramble one group of numbers across the test clips and see how much accuracy falls.
# * **SHAP**: a way to share a prediction out among the input numbers, so each gets a push up or down for each class.
# * **Partial dependence**: set one number to a value for every clip and average the model's score, to see the typical effect of that number.

# %%
import sys, pathlib, warnings, os, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from reportkit import Report, stage
from data import SMOKE, OUT, CACHE, AUDIO, load_meta, build_cache, folds_dev, dev_idx, exam_idx, aug_features
from models import zoo, scores, classes_of, cluster_bootstrap, topk_acc, partial_dependence, grouped_permutation, SEED
from plots import super_legend, class_table, SUPER_COLORS, pct, pts
from audio import FEATURE_GROUPS, load_clip, SR
rep = Report(OUT); rng = np.random.default_rng(SEED)
meta = load_meta(); cache = build_cache(meta); ct = class_table(meta)
cfg = json.loads((CACHE / "chosen.json").read_text()); print(json.dumps(cfg, indent=1))
Xa, Xp = cache["X_active"], cache["X_all"]; names, groups = list(cache["names"]), cache["groups"]
X = Xa if cfg["features"] == "active" else Xp
y = meta.target.values; dev, ex = dev_idx(meta), exam_idx(meta)
assert set(meta.fold.values[dev]).isdisjoint(set(meta.fold.values[ex])) and len(ex) > 0
src = meta.src_file.values; cat = meta.category.str.replace("_", " ").values
print(len(dev), "training clips (folds 1-4),", len(ex), "exam clips (fold 5); the exam is read exactly once, in the next cell")

# %% [markdown]
# ## 1. The exam, once
# **Why one cell:** every model that will ever be compared on fold 5 is trained on folds 1-4 and scored in this one cell. After it, nothing is retrained. The other models are included only so the final choice can be put in context, and the choice itself was made in notebook 02.

# %%
Z_ = zoo(names)
def build(name, params=None): return clone(Z_[name]).set_params(**(params or {}))
final_model_name = cfg["model"]; base_X = {"Xa": Xa}
with stage("exam", 2400):
    models = {"Majority class": build("Majority class"), "Nearest class centroid": build("Nearest class centroid"),
              "Two-feature tree (loudness, brightness)": build("Two-feature tree (loudness, brightness)"),
              "Logistic regression": build("Logistic regression", {"logisticregression__C": cfg["lr_C"]}),
              "SVM (RBF)": build("SVM (RBF)", cfg["svm_params"]), "Extra trees": build("Extra trees")}
    fin_key = f"FINAL: {final_model_name}{' + augmentation' if cfg['augment'] else ''}"
    Xtr, ytr = X[dev], y[dev]
    if cfg["augment"]:
        pos = dev
        Xtr = np.vstack([X[dev]] + [aug_features(meta, dev, k) for k in cfg["augment"]]); ytr = np.concatenate([y[dev]] * (1 + len(cfg["augment"])))
    models[fin_key] = build(final_model_name, cfg["params"])
    fitted, S, P = {}, {}, {}
    for n, m in models.items():
        Xf, yf = (Xtr, ytr) if n == fin_key else (X[dev], y[dev])
        fitted[n] = m.fit(Xf, yf); S[n] = scores(fitted[n], X[ex]); P[n] = classes_of(fitted[n])[S[n].argmax(1)]
yex = y[ex]; correct = {n: (P[n] == yex).astype(float) for n in P}
acc = {n: correct[n].mean() for n in P}
print({n: round(a, 3) for n, a in acc.items()})
fkey = fin_key; cl = classes_of(fitted[fkey])
rep.result("EXAM accuracy %", 100 * acc[fkey]); rep.result("EXAM model", fkey)

# %% [markdown]
# ## 2. How sure am I?
# **Why:** 400 clips is a small exam, so the number has a range. I redraw whole source recordings 200 times for every model.

# %%
with stage("bootstrap", 600):
    ci = {n: cluster_bootstrap(correct[n], src[ex], n=200) for n in P}
o = sorted(P, key=lambda n: ci[n][0])
fig, ax = plt.subplots(figsize=(9, 4)); ax.errorbar([ci[n][0] for n in o], range(len(o)), xerr=[np.clip([ci[n][0] - ci[n][1] for n in o], 0, None), np.clip([ci[n][2] - ci[n][0] for n in o], 0, None)], fmt="o", capsize=3, color="#4c78a8")
ax.set_yticks(range(len(o))); ax.set_yticklabels([n.split(" (")[0] for n in o], fontsize=8); ax.set_xlabel("accuracy on fold 5 with 95% range (200 redraws by source recording)"); ax.axvline(1 / len(np.unique(y)), color="r", ls="--", lw=.8)
dumb = ["Majority class", "Nearest class centroid", "Two-feature tree (loudness, brightness)"]; best_dumb = max(dumb, key=lambda n: acc[n])
rep.fig(fig, "exam_scoreboard", f"The chosen model scores {pct(ci[fkey][0],1)} (range {pct(ci[fkey][1],1)} to {pct(ci[fkey][2],1)}) on {len(ex)} unseen clips, against {pct(1/len(np.unique(y)),1)} for guessing and {pct(acc[best_dumb],1)} for the best dumb rule ({best_dumb.split(' (')[0].lower()}); it is {pts(acc[fkey]-acc[best_dumb]) if acc[fkey]>=acc[best_dumb] else 'below'} {'ahead of' if acc[fkey]>=acc[best_dumb] else 'that rule by ' + pts(acc[best_dumb]-acc[fkey])}{' the rule' if acc[fkey]>=acc[best_dumb] else ''}.", "Final exam")
dev_acc = cfg["dev_accuracy"]
rep.result("EXAM 95% range low %", 100 * ci[fkey][1]); rep.result("EXAM 95% range high %", 100 * ci[fkey][2]); rep.result("dev accuracy % (folds 1-4)", 100 * dev_acc)
inside = ci[fkey][1] <= dev_acc <= ci[fkey][2]
fig, ax = plt.subplots(figsize=(5.5, 3.8)); ax.bar(["dev (4 folds)", "exam (fold 5)"], [dev_acc, ci[fkey][0]], yerr=[[0, ci[fkey][0] - ci[fkey][1]], [cfg["dev_std"], ci[fkey][2] - ci[fkey][0]]], capsize=4, color=["#999999", "#4c78a8"]); ax.set_ylabel("accuracy")
rep.fig(fig, "dev_vs_exam", f"Development accuracy was {pct(dev_acc,1)} (spread across folds {pct(cfg['dev_std'],1)}); the exam says {pct(ci[fkey][0],1)}. The difference is {pts(ci[fkey][0]-dev_acc)} and the development number is {'inside' if inside else 'outside'} the exam's range, so the choice {'held up' if inside else 'did not generalise the way the folds suggested'}.", "Final exam")
rng2 = np.random.default_rng(SEED); ug, inv = np.unique(src[ex], return_inverse=True); diffs = {}
for n in P:
    if n == fkey or n == "Majority class": continue
    d = []
    for _ in range(200):
        pick = rng2.integers(0, len(ug), len(ug)); w = np.bincount(pick, minlength=len(ug))[inv]; d.append(((correct[fkey] - correct[n]) * w).sum() / w.sum())
    diffs[n] = (float(np.mean(d)), *np.percentile(d, [2.5, 97.5]))
fig, ax = plt.subplots(figsize=(8, 3.6)); on = list(diffs); ax.errorbar([diffs[n][0] for n in on], range(len(on)), xerr=[np.clip([diffs[n][0] - diffs[n][1] for n in on], 0, None), np.clip([diffs[n][2] - diffs[n][0] for n in on], 0, None)], fmt="o", capsize=3, color="#e45756")
ax.axvline(0, color="k", lw=.7); ax.set_yticks(range(len(on))); ax.set_yticklabels([n.split(" (")[0] for n in on], fontsize=8); ax.set_xlabel("final model minus this model (accuracy), 95% range")
not_clear = [n.split(" (")[0] for n in on if diffs[n][1] <= 0 <= diffs[n][2]]; ahead = [n for n in on if diffs[n][1] > 0]; behind = [n for n in on if diffs[n][2] < 0]
rep.fig(fig, "paired_differences", f"Head to head on the same clips: the final model is clearly ahead (range stays above zero) of {len(ahead)} of {len(on)} others and clearly behind {len(behind)}{(' (' + ', '.join(n.split(' (')[0] for n in behind) + ')') if behind else ''}; the ones I cannot separate from it are {', '.join(not_clear) if not_clear else 'none'}.", "Final exam")
rep.result("models not separable from final", ", ".join(not_clear) if not_clear else "none")

# %%
ks = list(range(1, 11)); tk = {n: [topk_acc(S[n], classes_of(fitted[n]), yex, k) for k in ks] for n in (fkey, "Logistic regression", "Nearest class centroid")}
fig, ax = plt.subplots(figsize=(6.5, 4)); [ax.plot(ks, v, "o-", label=n.split(" (")[0]) for n, v in tk.items()]; ax.set_xlabel("k (right class is among the model's k best guesses)"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
rep.fig(fig, "topk_accuracy", f"Allowing the model 3 guesses lifts accuracy from {pct(tk[fkey][0],1)} to {pct(tk[fkey][2],1)}, and 5 guesses to {pct(tk[fkey][4],1)}: {'most of the wrong answers are close calls' if tk[fkey][4]>.9 else 'a good share of the wrong answers are far off'}.", "Final exam")
rep.result("EXAM top-3 accuracy %", 100 * tk[fkey][2]); rep.result("EXAM top-5 accuracy %", 100 * tk[fkey][4])

# %% [markdown]
# ## 3. Which sounds get mixed up, and why?
# **Why:** an accuracy number says how often and nothing about where. The confusion matrix has the true class down the side and the predicted class across the top. Classes sit in the order of the dataset's five groups, so a block along the diagonal means "mistakes stay in the group".

# %%
labs = list(ct.target); li = {c: i for i, c in enumerate(labs)}
CM = np.zeros((len(labs), len(labs)), int)
for t, p in zip(yex, P[fkey]): CM[li[t], li[p]] += 1
fig, ax = plt.subplots(figsize=(9.5, 9)); im = ax.imshow(CM, cmap="Blues"); ax.grid(False)
ax.set_xticks(range(len(labs))); ax.set_xticklabels([c.replace("_", " ") for c in ct.category], rotation=90, fontsize=6); ax.set_yticks(range(len(labs))); ax.set_yticklabels([c.replace("_", " ") for c in ct.category], fontsize=6)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); plt.colorbar(im, ax=ax, fraction=.03)
gs_ = ct.super.value_counts().values; chance_in = float((gs_ * (gs_ - 1)).sum() / (len(ct) * (len(ct) - 1))) if len(ct) > 1 else 0.0
off = CM.copy(); np.fill_diagonal(off, 0); wrong = int(off.sum()); ing = sum(off[i, j] for i in range(len(labs)) for j in range(len(labs)) if ct.super[i] == ct.super[j])
rep.fig(fig, "confusion_matrix", f"{wrong} of {len(ex)} exam clips are wrong; {pct(ing/max(wrong,1))} of those mistakes land in a class of the same group (a random wrong guess would give about {pct(chance_in, 0)}): {'the groups carry real meaning, errors stay among similar sounds' if ing/max(wrong,1) > chance_in + .05 else 'errors do not stay inside groups more than luck would'}.", "Errors")
rep.result("wrong answers inside the same group %", 100 * ing / max(wrong, 1))
sg = ct.super.values; grp = list(dict.fromkeys(sg)); GM = np.zeros((len(grp), len(grp)), int)
for i in range(len(labs)):
    for j in range(len(labs)): GM[grp.index(sg[i]), grp.index(sg[j])] += CM[i, j]
GMn = GM / GM.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.8, 4.8)); ax.imshow(GMn, cmap="Blues", vmin=0, vmax=1); ax.grid(False); ax.set_xticks(range(len(grp))); ax.set_xticklabels(grp, rotation=30, ha="right", fontsize=7); ax.set_yticks(range(len(grp))); ax.set_yticklabels(grp, fontsize=7)
for i in range(len(grp)):
    for j in range(len(grp)): ax.text(j, i, f"{GMn[i,j]*100:.0f}", ha="center", va="center", color="w" if GMn[i, j] > .5 else "k")
easy, hard = grp[int(np.argmax(np.diag(GMn)))], grp[int(np.argmin(np.diag(GMn)))]
rep.fig(fig, "group_confusion_exam", f"At group level the easiest group is {easy} ({pct(np.diag(GMn).max())} of its clips land in a class of the same group) and the hardest is {hard} ({pct(np.diag(GMn).min())}).", "Errors")
sym = CM + CM.T; np.fill_diagonal(sym, 0); iu = np.triu_indices(len(labs), 1); top = np.argsort(sym[iu])[::-1][:12]
pairs = [(ct.category[iu[0][k]].replace("_", " "), ct.category[iu[1][k]].replace("_", " "), int(sym[iu][k])) for k in top if sym[iu][k] > 0]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
if pairs: ax.barh([f"{a} / {b}" for a, b, _ in pairs][::-1], [c for *_, c in pairs][::-1], color="#e45756")
ax.set_xlabel("exam clips mixed up in either direction")
rep.fig(fig, "top_confusion_pairs", (f"The most mixed-up pair is {pairs[0][0]} and {pairs[0][1]} ({pairs[0][2]} clips either way); the top {len(pairs)} pairs hold {sum(c for *_, c in pairs)} of the {wrong} mistakes." if pairs else "No mistakes at all."), "Errors")
rep.result("most confused pair", f"{pairs[0][0]} / {pairs[0][1]}" if pairs else "none")

# %% [markdown]
# ### Does the sound-alike map from notebook 01 predict the mistakes?
# **Why:** notebook 01 measured how close class averages are (folds 1-4 only). If close classes are the ones the model confuses, the mistakes have a plain cause: the numbers really are similar. If not, the mistakes come from somewhere else (for example, from within-class variety).

# %%
Zd = (X[dev] - X[dev].mean(0)) / (X[dev].std(0) + 1e-9); M = np.stack([Zd[y[dev] == c].mean(0) for c in labs]); Dm = squareform(pdist(M))
dist, conf = Dm[iu], sym[iu]; ok = conf >= 0
rho, pv = stats.spearmanr(dist, conf)
fig, ax = plt.subplots(figsize=(6, 4.4)); ax.scatter(dist, conf + rng.uniform(-.12, .12, len(conf)), s=8, alpha=.4, color="#4c78a8"); ax.set_xlabel("distance between class averages (folds 1-4)"); ax.set_ylabel("exam confusions in either direction (jittered)")
q = np.percentile(dist, 10); near = conf[dist <= q].mean(); allm = conf.mean()
rep.fig(fig, "alike_vs_confused", f"Rank correlation between how alike two classes are and how often they are mixed up is {rho:.2f} (p={pv:.2g}); the 10% closest pairs are confused {near:.2f} times on average against {allm:.2f} for all pairs ({near/max(allm,1e-9):.1f} times as often). {'Alike-sounding classes are the ones that get mixed up.' if rho < -.1 and pv < .05 else 'The map explains little of the mistakes.'}", "Errors")
rep.result("sound-alike distance vs confusion rank correlation", float(rho))
pc = pd.Series(P[fkey] == yex).groupby(yex).mean().reindex(labs); o = np.argsort(pc.values)
fig, ax = plt.subplots(figsize=(12, 3.8)); ax.bar(range(len(o)), pc.values[o], color=[SUPER_COLORS[ct.super[i]] for i in o]); ax.set_xticks(range(len(o))); ax.set_xticklabels([ct.category[i].replace("_", " ") for i in o], rotation=90, fontsize=7); ax.set_ylabel("exam accuracy of the class"); super_legend(ax, "upper left")
rep.fig(fig, "per_class_exam", f"Hardest: {', '.join(ct.category[i].replace('_',' ') for i in o[:3])} ({pct(pc.values[o[0]])} to {pct(pc.values[o[2]])}); easiest: {', '.join(ct.category[i].replace('_',' ') for i in o[::-1][:3])}. With only {int(np.bincount(yex).max())} exam clips per class one clip is worth {pct(1/max(int(np.bincount(yex).max()),1))}, so class bars are rough.", "Errors")
ESC10 = meta.esc10.values[ex]
a10, a40 = float((P[fkey][ESC10] == yex[ESC10]).mean()) if ESC10.any() else np.nan, float((P[fkey][~ESC10] == yex[~ESC10]).mean()) if (~ESC10).any() else np.nan
fig, ax = plt.subplots(figsize=(5, 3.6)); ax.bar(["ESC-10 classes", "other classes"], [a10, a40], color=["#54a24b", "#999999"]); ax.set_ylabel("exam accuracy (50-way)")
rep.fig(fig, "esc10_subset", f"The 50-way model gets {pct(a10,1)} on the {int(ESC10.sum())} exam clips of the authors' easier ESC-10 classes and {pct(a40,1)} on the other {int((~ESC10).sum())}: {'the easy subset is indeed easier' if a10>a40 else 'the easy subset is not easier for this model'}.", "Errors")

# %%
act = 1 - pd.DataFrame(cache["audit"], columns=list(cache["audit_cols"])).silent_frame_frac.values[ex]
q4 = pd.qcut(act, 4, duplicates="drop"); by = pd.Series(P[fkey] == yex).groupby(q4).mean()
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar([f"{i.left:.2f}-{i.right:.2f}" for i in by.index], by.values, color="#4c78a8"); ax.set_xlabel("share of the clip that is not silent (quartiles)"); ax.set_ylabel("exam accuracy")
rep.fig(fig, "accuracy_by_activity", f"Accuracy by how much of the clip is sound: {pct(by.values[0],1)} for the most padded quarter against {pct(by.values[-1],1)} for the least padded; short, padded sounds are {'harder' if by.values[0]<by.values[-1] else 'not harder'}.", "Errors")
ld = 20 * np.log10(np.maximum(pd.DataFrame(cache["audit"], columns=list(cache["audit_cols"])).rms.values[ex], 1e-6)); q4 = pd.qcut(ld, 4, duplicates="drop"); by2 = pd.Series(P[fkey] == yex).groupby(q4).mean()
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar([f"{i.left:.0f} to {i.right:.0f}" for i in by2.index], by2.values, color="#f58518"); ax.set_xlabel("average loudness in dB (quartiles)"); ax.set_ylabel("exam accuracy")
rep.fig(fig, "accuracy_by_loudness", f"Accuracy by recording level: quietest quarter {pct(by2.values[0],1)}, loudest quarter {pct(by2.values[-1],1)}; {'quiet clips are harder' if by2.values[0] < by2.values[-1] - .03 else 'level makes little difference'}.", "Errors")
devsrc = set(src[dev]); seen = np.array([s in devsrc for s in src[ex]]); cs = correct[fkey]
a_seen, a_new = (cs[seen].mean() if seen.any() else np.nan), (cs[~seen].mean() if (~seen).any() else np.nan)
fig, ax = plt.subplots(figsize=(5, 3.6)); ax.bar(["source also in\nfolds 1-4", "source only\nin fold 5"], [a_seen, a_new], color=["#e45756", "#54a24b"]); ax.set_ylabel("exam accuracy")
rep.fig(fig, "source_leak_check", (f"No exam clip comes from a recording that also supplied training clips, so the exam is source-clean ({int((~seen).sum())} clips, {pct(a_new,1)})." if not seen.any() else f"{int(seen.sum())} exam clips come from a recording that also supplied training clips: they score {pct(a_seen,1)} against {pct(a_new,1)} for the {int((~seen).sum())} clips from recordings the model never heard. {'No sign that shared recordings inflate the exam.' if (not np.isfinite(a_new)) or a_seen<=a_new+.03 else 'Shared recordings inflate the exam score a little, so the clean number is the second bar.'}"), "Errors")
rep.result("exam clips with source in training folds", int(seen.sum())); rep.result("EXAM accuracy, clips from unseen recordings %", 100 * float(a_new) if np.isfinite(a_new) else "n/a")

# %%
Pl = fitted["Logistic regression"].predict_proba(X[ex]).max(1); wr = np.where(P[fkey] != yex)[0]; wr = wr[np.argsort(-Pl[wr])][:10]
if len(wr):
    LM = cache["logmel"].astype(np.float32)
    fig, axs = plt.subplots(2, 5, figsize=(14, 4.6)); 
    for ax in axs.ravel(): ax.axis("off")
    for ax, k in zip(axs.ravel(), wr):
        r = ex[k]; ax.axis("on"); ax.imshow(LM[r], origin="lower", aspect="auto", cmap="magma"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        pred_name = meta.category[meta.target == P[fkey][k]].iloc[0].replace("_", " "); ax.set_title(f"true: {cat[r]}\nheard as: {pred_name}", fontsize=8)
    fig.tight_layout()
    rep.fig(fig, "mistake_gallery", f"Ten wrong exam answers (the ones the logistic regression was most sure about), as spectrograms; the true and heard classes are in the titles. {len(wr)} shown of {len(np.where(P[fkey]!=yex)[0])} mistakes in all.", "Errors")

# %% [markdown]
# ## 4. Are the scores honest?
# **Why:** a phone that says "90% sure it is glass breaking" should be right 90% of the time. I check this with logistic regression, which gives real probabilities (the SVM only gives scores). If the final model is the logistic regression, it is the same model.

# %%
lr = fitted["Logistic regression"]; Pp = lr.predict_proba(X[ex]); conf_ = Pp.max(1); hit = (classes_of(lr)[Pp.argmax(1)] == yex)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
bins = np.linspace(conf_.min(), conf_.max(), 11); mid = []; accb = []
for a, b in zip(bins[:-1], bins[1:]):
    m = (conf_ >= a) & (conf_ <= b)
    if m.sum() >= 5: mid.append(conf_[m].mean()); accb.append(hit[m].mean())
axs[0].plot([0, 1], [0, 1], "k--", lw=.8); axs[0].plot(mid, accb, "o-"); axs[0].set_xlabel("confidence the model states"); axs[0].set_ylabel("how often it was right")
axs[1].hist([conf_[hit], conf_[~hit]], bins=20, label=["right", "wrong"], color=["#54a24b", "#e45756"], stacked=True); axs[1].set_xlabel("confidence"); axs[1].legend()
gap_c = float(np.mean(np.abs(np.array(mid) - np.array(accb)))) if mid else np.nan; over = float(conf_.mean() - hit.mean())
rep.fig(fig, "calibration", f"Logistic regression says it is on average {pct(conf_.mean(),1)} sure and is right {pct(hit.mean(),1)} of the time, so it is {'over' if over>0 else 'under'}confident by {pts(abs(over))}; the average gap between stated and real accuracy across confidence bins is {pts(gap_c) if np.isfinite(gap_c) else 'not measurable'}. I did not recalibrate, because that would need a held-out set and the exam is closed.", "Honesty checks")
rep.result("logistic regression confidence minus accuracy (points)", 100 * over)

# %% [markdown]
# ## 5. A noisier world
# **Why:** the exam clips are clean recordings. A phone is not. I add white noise to the exam clips at 20, 10 and 0 dB (only to the test side, after everything is fixed) and score the **same** fitted model. Nothing is retrained.

# %%
SN = [20, 10, 0]
with stage("noisy exam features", 2400):
    NX = {s: aug_features(meta, ex, "snr", snr=s, seed=7000, tag="_exam") for s in SN}
fm = fitted[fkey]; accn = [acc[fkey]] + [float((classes_of(fm)[scores(fm, NX[s]).argmax(1)] == yex).mean()) for s in SN]
lrn = [float((classes_of(lr)[scores(lr, X[ex]).argmax(1)] == yex).mean())] + [float((classes_of(lr)[scores(lr, NX[s]).argmax(1)] == yex).mean()) for s in SN]
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.plot(["clean"] + [f"{s} dB" for s in SN], accn, "o-", label=fkey.split(": ")[1]); ax.plot(["clean"] + [f"{s} dB" for s in SN], lrn, "s--", label="Logistic regression"); ax.axhline(1 / len(labs), color="r", ls=":", lw=.8); ax.set_ylabel("exam accuracy"); ax.set_xlabel("white noise added (lower dB = louder)"); ax.legend(fontsize=8)
rep.fig(fig, "exam_noise", f"At 20 dB of noise the final model keeps {pct(accn[1]/max(accn[0],1e-9))} of its clean accuracy; at 0 dB (noise as loud as the sound) it falls to {pct(accn[3],1)}, {'above' if accn[3]>1/len(labs) else 'at or below'} the {pct(1/len(labs),1)} of guessing. Only white noise was tried, so the result says nothing about wind, traffic or speech in the background.", "Honesty checks")
rep.result("EXAM accuracy at 0 dB noise %", 100 * accn[3])

# %% [markdown]
# ## 6. What does the model use?
# **Why two methods.** Shuffling a group of numbers asks "how much does the final model *need* them". SHAP asks "which numbers push predictions toward a class". They can disagree, and a disagreement is information. Shuffling is done on the final model; SHAP needs a model that SHAP can explain exactly, so I use the logistic regression (if that is also the final model, the two are the same model).

# %%
gcols = {g: np.where(groups == g)[0] for g in FEATURE_GROUPS}
with stage("permutation", 900):
    base, perm = grouped_permutation(fm, X[ex], yex, gcols, n_rep=5)
go = sorted(perm, key=lambda g: -perm[g][0])
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(go[::-1], [perm[g][0] for g in go][::-1], xerr=[perm[g][1] for g in go][::-1], color="#e45756", capsize=3); ax.set_xlabel("accuracy lost when the group is shuffled (5 shuffles)")
rep.fig(fig, "permutation_groups", f"Shuffling {go[0]} costs the most ({pts(perm[go[0]][0])}, spread {pts(perm[go[0]][1])} over shuffles), {go[-1]} the least ({pts(perm[go[-1]][0])}); groups whose loss is smaller than their spread ({', '.join(g for g in go if perm[g][0] <= perm[g][1]) or 'none'}) are not clearly used.", "Interpretation")
with stage("single-feature permutation", 900):
    imp = []
    Xe = X[ex].copy(); prng = np.random.default_rng(SEED)
    for j in range(X.shape[1]):
        d = []
        for _ in range(2):
            Zp = Xe.copy(); Zp[:, j] = Xe[prng.permutation(len(Xe)), j]; d.append(acc[fkey] - float((classes_of(fm)[scores(fm, Zp).argmax(1)] == yex).mean()))
        imp.append(np.mean(d))
imp = np.array(imp); t15 = np.argsort(imp)[::-1][:15]
fig, ax = plt.subplots(figsize=(7, 4.8)); ax.barh([names[i] for i in t15][::-1], imp[t15][::-1], color="#f58518"); ax.set_xlabel("accuracy lost when this one number is shuffled")
rep.fig(fig, "permutation_features", f"Single numbers matter little on their own: the best one, {names[t15[0]]}, costs {pts(imp[t15[0]])}, and {int((imp > 0.005).sum())} of {len(imp)} numbers cost more than half a point. Numbers that overlap in what they say cover for each other, so single shuffles understate their joint value.", "Interpretation")
import shap
lrm = fitted["Logistic regression"]; scaler, clf = lrm[0], lrm[-1]
with stage("SHAP", 900):
    Xs = scaler.transform(X[ex])[:2000]; Xb = scaler.transform(X[dev][:500])
    expl = shap.LinearExplainer(clf, Xb); sv = expl.shap_values(Xs)
sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
if sv.ndim == 3 and sv.shape[0] != Xs.shape[0]: sv = np.moveaxis(sv, 0, -1) if sv.shape[-1] == Xs.shape[0] else sv
mean_abs = np.abs(sv).mean((0, 2)); gshap = {g: mean_abs[gcols[g]].sum() for g in FEATURE_GROUPS}; gs_o = sorted(gshap, key=gshap.get, reverse=True)
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(gs_o[::-1], [gshap[g] for g in gs_o][::-1], color="#4c78a8"); ax.set_xlabel("total average |SHAP| of the group (logistic regression)")
rep.fig(fig, "shap_groups", f"SHAP ranks {gs_o[0]} first and {gs_o[-1]} last. These are summed over a group, so groups with many numbers (mel bands: {len(gcols['mel_bands'])}) have a head start.", "Interpretation")
per_feat = {g: mean_abs[gcols[g]].mean() for g in FEATURE_GROUPS}
rho_g, p_g = stats.spearmanr([perm[g][0] for g in FEATURE_GROUPS], [per_feat[g] for g in FEATURE_GROUPS])
fig, ax = plt.subplots(figsize=(5.5, 4.4)); ax.scatter([perm[g][0] for g in FEATURE_GROUPS], [per_feat[g] for g in FEATURE_GROUPS], s=40)
for g in FEATURE_GROUPS: ax.annotate(g, (perm[g][0], per_feat[g]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("accuracy lost when shuffled (final model)"); ax.set_ylabel("average |SHAP| per number (logistic regression)")
rep.fig(fig, "permutation_vs_shap", f"The two methods agree on the group order with rank correlation {rho_g:.2f} (6 groups, so anything under about 0.8 is weak evidence). {'They broadly agree.' if rho_g>.6 else 'They disagree: a group can push predictions without the final model needing it, or the final model uses it in a way the linear model does not.'}", "Interpretation")
rep.result("permutation vs SHAP group rank correlation", float(rho_g))
cls_show = [labs[int(i)] for i in [np.argmax(pc.values), np.argmin(pc.values)]] + [labs[len(labs) // 2]]
fig, axs = plt.subplots(1, len(cls_show), figsize=(5 * len(cls_show), 4.4), layout="constrained"); axs = np.atleast_1d(axs); cl_lr = list(classes_of(lrm))
for ax, c in zip(axs, cls_show):
    k = cl_lr.index(c); v = np.abs(sv[:, :, k]).mean(0); tt = np.argsort(v)[::-1][:8]; ax.barh([names[i] for i in tt][::-1], v[tt][::-1], color="#54a24b"); ax.set_title(f"{ct.category[labs.index(c)].replace('_',' ')}", fontsize=9); ax.set_xlabel("average |SHAP|", fontsize=8)
rep.fig(fig, "shap_by_class", f"What pushes toward single classes (best, worst and a middle class). Each class leans on different numbers; for the best class the top number is {names[np.argsort(np.abs(sv[:,:,cl_lr.index(cls_show[0])]).mean(0))[::-1][0]]}, for the worst class {names[np.argsort(np.abs(sv[:,:,cl_lr.index(cls_show[1])]).mean(0))[::-1][0]]}.", "Interpretation")
cj = names.index("centroid_mean"); cmeans = pd.Series(X[dev][:, cj]).groupby(y[dev]).mean(); lo_c, hi_c = int(cmeans.idxmin()), int(cmeans.idxmax())
pdl = {}
fig, ax = plt.subplots(figsize=(7, 4))
for c, colr in [(lo_c, "#4c78a8"), (hi_c, "#e45756")]:
    g_, p_ = partial_dependence(fm, X[ex], cj, c); ax.plot(g_, p_, label=cat[meta.index[meta.target == c][0]], color=colr); pdl[c] = float(p_[-1] - p_[0])
ax.set_xlabel("brightness (spectral centroid, Hz) set for every exam clip"); ax.set_ylabel("average model score for the class"); ax.legend()
rep.fig(fig, "partial_dependence_brightness", f"Raising brightness from its low to its high end changes the average score of {cat[meta.index[meta.target==lo_c][0]]} (lowest-pitched class) by {pdl[lo_c]:+.3f} and of {cat[meta.index[meta.target==hi_c][0]]} (brightest class) by {pdl[hi_c]:+.3f}: {'the two move in opposite directions as brightness suggests' if pdl[lo_c] < 0 < pdl[hi_c] else 'they do not move the way brightness alone would suggest, so the model uses other numbers too'}. Other numbers keep their real values, so some combinations are unrealistic; for non-probability models the score is a decision value and only the shape counts.", "Interpretation")

# %% [markdown]
# ## 7. The CNN on the same exam
# **Why:** notebook 02 compared the CNN on one split. Here it is trained on folds 1-4 and scored on fold 5 with the same budget. Its per-epoch accuracy is shown only as a curve; I use the **last** epoch, never the best one, so the exam does not choose anything.

# %%
import cnn as C
EPOCHS, SECONDS = int(os.environ.get("CNN_EPOCHS", "25")), int(os.environ.get("CNN_SECONDS", "900"))
if C.HAVE_TORCH:
    LMc = cache["logmel"]
    with stage("cnn exam", SECONDS + 600):
        sv_c, hist, npar = C.train_cnn(LMc[dev], y[dev], LMc[ex], yex, cl, epochs=EPOCHS, seconds=SECONDS, threads=int(os.environ.get("CNN_THREADS", "2")))
    pc_cnn = cl[sv_c.argmax(1)]; cc = (pc_cnn == yex).astype(float); cci = cluster_bootstrap(cc, src[ex], n=200)
    agree = float((pc_cnn == P[fkey]).mean()); both = float(((pc_cnn == yex) & (P[fkey] == yex)).mean()); either = float(((pc_cnn == yex) | (P[fkey] == yex)).mean())
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); h = pd.DataFrame(hist); axs[0].plot(h.epoch, h.val_acc, color="#f58518"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("exam accuracy (last epoch used)")
    axs[1].bar(["CNN", "final classic model"], [cci[0], ci[fkey][0]], yerr=[[cci[0] - cci[1], ci[fkey][0] - ci[fkey][1]], [cci[2] - cci[0], ci[fkey][2] - ci[fkey][0]]], capsize=4, color=["#f58518", "#4c78a8"])
    rep.fig(fig, "cnn_vs_classic_exam", f"CNN {pct(cci[0],1)} (range {pct(cci[1],1)} to {pct(cci[2],1)}) against {pct(ci[fkey][0],1)} for the classic model; they agree on {pct(agree)} of the clips, and one of them is right on {pct(either)} (both on {pct(both)}), so combining them {'has room to help' if either - max(cci[0], ci[fkey][0]) > .05 else 'would add little'}. Trained from scratch for {len(h)} epochs on {len(dev)} clips.", "CNN")
    rep.result("EXAM CNN accuracy %", 100 * cci[0]); rep.result("CNN and classic agree %", 100 * agree)
else:
    print("torch not installed: CNN skipped"); rep.result("EXAM CNN accuracy %", "not run (no torch)")
rep.result("figures total", rep.count()); print(rep.count(), "figures in total")
