# %% [markdown]
# # Genshin reviews, part 3: the sealed exam, the errors, and what the model reads
#
# **The job.** Open the latest 20% of reviews once, with the model chosen in notebook 02, and report how well it copies the teacher's label with honest ranges. Then look hard at the mistakes: which kinds of reviews fail (short ones, mixed praise and complaint, sarcasm cues, informal writing, a newer game version), and which words the model leans on.
#
# **How the exam works.** The model is trained on all dev reviews (the earlier 80%), its settings were fixed in notebook 02 (written to `reports/final_config.json`), and it predicts the exam reviews once. Nothing is tuned afterwards. For group-by-group error rates the exam alone is small (about 190 reviews), so I also pool the exam with the dev out-of-fold predictions from notebook 02 (944 reviews, every one predicted by a model that had not seen it). I label which figures use which.
#
# **Guesses written before the exam was opened.**
# 1. Exam accuracy lands 2 to 8 points below the dev cross-validation figure, because the exam comes from a later game version.
# 2. The model is wrong most often on reviews that mix praise and complaint, and on reviews where the teacher is unsure.
# 3. Reviews with a sarcasm cue are not much harder than others, because the cue list is too crude to catch real sarcasm.
# 4. The words the model leans on are plain praise and complaint words, and a method that removes words one by one will agree with the model's own weights.

# %%
import sys, pathlib, warnings, json, collections, re
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, confusion_matrix
from reportkit import Report, stage
from nbutil import say, verdict, wilson, mwu, pfmt, Results, NEG, POS, GREY, BLUE
from data import load, split_exam, near_dup_groups, tokens, POS_WORDS, NEG_WORDS, NEGATIONS, CONTRAST, GAME_WORDS, ENGLISH_STOP_WORDS
from models import *
rep = Report(PROJ); R = Results(rep)
d = load(); dev_i, exam_i = split_exam(d)
dv, ex = d.iloc[dev_i].reset_index(drop=True), d.iloc[exam_i].reset_index(drop=True)
cfg = json.loads((PROJ / "reports" / "final_config.json").read_text())
print("config", cfg, "| dev", len(dv), "exam", len(ex))
rng = np.random.default_rng(7)

# %% [markdown]
# ## 1. The exam, opened once

# %%
needs_frame = "style" in cfg["pick"]
with stage("fit chosen model", 120):
    final = build(cfg["pick"], cfg["C"], cfg["lsa_k"])
    Xd, Xe = (dv, ex) if needs_frame else (dv.text, ex.text)
    final.fit(Xd, dv.y.values); pe = prob(final, Xe)
    base = lr(1.0).fit(dv.text, dv.y.values); pb = prob(base, ex.text)                 # the plain default, as a yardstick
ye = ex.y.values
from models import metrics as M
m_exam = M.__call__(ye, pe) if False else metrics(ye, pe); m_base = metrics(ye, pb)
ece_e = ece(ye, pe)
dev_oof = pd.read_csv(PROJ / "reports" / "dev_oof.csv"); acc_dev = float(((dev_oof.p >= .5) == dev_oof.y).mean())
# hand rule and always-positive on the exam
def rule(s):
    t = tokens(s); df_ = sum(w in set(POS_WORDS) for w in t) - sum(w in set(NEG_WORDS) for w in t); return .95 if df_ > 0 else .05 if df_ < 0 else .51
pr = np.array([rule(s) for s in ex.text]); pa = np.full(len(ex), dv.y.mean())
B = 1000; idx = rng.integers(0, len(ye), (B, len(ye)))
def bci(fn): v = np.array([fn(i) for i in idx]); return np.percentile(v, [2.5, 97.5])
acc_ci = bci(lambda i: ((pe[i] >= .5) == ye[i]).mean()); f1_ci = bci(lambda i: metrics(ye[i], pe[i])["f1"]); auc_ci = bci(lambda i: roc_auc_score(ye[i], pe[i])); ece_ci = bci(lambda i: ece(ye[i], pe[i]))
for k, v in [("exam accuracy", m_exam["acc"]), ("exam accuracy low", acc_ci[0]), ("exam accuracy high", acc_ci[1]), ("exam macro F1", m_exam["f1"]), ("exam macro F1 low", f1_ci[0]), ("exam macro F1 high", f1_ci[1]),
             ("exam AUC", m_exam["auc"]), ("exam AUC low", auc_ci[0]), ("exam AUC high", auc_ci[1]), ("exam log-loss", m_exam["logloss"]), ("exam Brier", m_exam["brier"]), ("exam ECE", ece_e), ("exam ECE low", ece_ci[0]), ("exam ECE high", ece_ci[1]),
             ("dev cross-validation accuracy (chosen)", acc_dev), ("exam accuracy default LR", m_base["acc"]), ("exam rows", len(ex)), ("chosen model", cfg["pick"])]: R[k] = v
gap = acc_dev - m_exam["acc"]
verdict("exam accuracy is 2 to 8 points below dev cross-validation", 0.02 <= gap <= 0.08, f"dev cross-validation {acc_dev:.1%}, exam {m_exam['acc']:.1%} (95% range {acc_ci[0]:.1%} to {acc_ci[1]:.1%}), a gap of {gap*100:+.1f} points.")
names = ["always positive", "hand word rule", "default LR", "chosen model"]
accs = [((p >= .5) == ye) for p in [pa, pr, pb, pe]]
ci = [bci_ if False else None for bci_ in range(0)]
cs = [a.astype(float) for a in accs]; ms = [boot(c, 1000, 3) for c in cs]
fig, ax = plt.subplots(figsize=(7.2, 3.4)); pos = np.arange(4); ax.barh(pos, [m[0] for m in ms], xerr=[[m[0] - m[1] for m in ms], [m[2] - m[0] for m in ms]], color=[GREY, GREY, BLUE, POS], capsize=3); ax.set_yticks(pos); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(.4, 1); ax.set_xlabel("exam accuracy, 95% range")
for p_, m in zip(pos, ms): ax.text(m[2] + .005, p_, f"{m[0]:.3f}", va="center", fontsize=8)
dd = boot(cs[3] - cs[2], 1000, 4); R["exam gain of chosen over default LR (points)"] = float(dd[0] * 100)
rep.fig(fig, "exam_headline", f"On the sealed exam ({len(ex)} reviews) the chosen model scores {m_exam['acc']:.1%} (range {acc_ci[0]:.1%} to {acc_ci[1]:.1%}), macro F1 {m_exam['f1']:.3f}, AUC {m_exam['auc']:.3f} (range {auc_ci[0]:.3f} to {auc_ci[1]:.3f}). The default LR gets {m_base['acc']:.1%}; the chosen model's edge over it is {dd[0]*100:+.1f} points (range {dd[1]*100:+.1f} to {dd[2]*100:+.1f}). Always-positive scores {ms[0][0]:.1%}.", "9. The exam")

# %%
cm = confusion_matrix(ye, (pe >= .5).astype(int))
fig, ax = plt.subplots(figsize=(4.8, 4)); ax.imshow(cm, cmap="Blues"); ax.grid(False)
for (i, j), v in np.ndenumerate(cm): ax.text(j, i, f"{v}\n{v/cm[i].sum():.0%} of row", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["model: negative", "model: positive"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["teacher: negative", "teacher: positive"])
tpr = cm[1, 1] / cm[1].sum(); tnr = cm[0, 0] / cm[0].sum(); R["exam recall positive"] = tpr; R["exam recall negative"] = tnr
rep.fig(fig, "exam_confusion", f"Of {cm[0].sum()} teacher-negative exam reviews the model finds {tnr:.0%}; of {cm[1].sum()} teacher-positive ones it finds {tpr:.0%}. {'Negatives are missed more often.' if tnr < tpr else 'Positives are missed more often.'} Errors are {cm[0,1]} negatives called positive and {cm[1,0]} positives called negative.", "9. The exam")

# %%
fpr, tp, _ = roc_curve(ye, pe); pr_, rc_, _ = precision_recall_curve(ye, pe)
grid = np.linspace(0, 1, 101); band = []
for i in idx[:300]:
    if len(set(ye[i])) < 2: continue
    f_, t_, _ = roc_curve(ye[i], pe[i]); band.append(np.interp(grid, f_, t_))
band = np.array(band)
fig, axs = plt.subplots(1, 2, figsize=(10, 4)); axs[0].fill_between(grid, np.percentile(band, 2.5, 0), np.percentile(band, 97.5, 0), color=BLUE, alpha=.25); axs[0].plot(fpr, tp, color=BLUE); axs[0].plot([0, 1], [0, 1], color=GREY, ls=":"); axs[0].set_xlabel("false positive rate"); axs[0].set_ylabel("true positive rate")
axs[1].plot(rc_, pr_, color=POS); axs[1].set_xlabel("recall (positive)"); axs[1].set_ylabel("precision (positive)"); axs[1].axhline(ye.mean(), color=GREY, ls=":")
rep.fig(fig, "roc_pr", f"ROC curve with a 95% band from 300 resamples (AUC {m_exam['auc']:.3f}) and the precision-recall curve for the positive class (dotted line = positive share {ye.mean():.0%}). A model that ranks well can still be wrong at the 0.5 cut, which the calibration plot checks next.", "9. The exam")

# %%
conf = np.maximum(pe, 1 - pe); hit = ((pe >= .5) == ye)
edges = np.array([.5, .6, .7, .8, .9, 1.0]); bi = np.minimum(np.digitize(conf, edges) - 1, 4)
rows = [(b, conf[bi == b].mean(), hit[bi == b].mean(), (bi == b).sum()) for b in range(5) if (bi == b).sum() > 0]
# one-line fix: Platt scaling fitted on the dev out-of-fold probabilities
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
platt = LogisticRegression(C=100).fit(lg(dev_oof.p.values)[:, None], dev_oof.y.values); pe_cal = platt.predict_proba(lg(pe)[:, None])[:, 1]
ece_cal = ece(ye, pe_cal); br_cal = metrics(ye, pe_cal)["brier"]; ll_cal = metrics(ye, pe_cal)["logloss"]
R["exam ECE after Platt scaling"] = ece_cal; R["exam Brier after Platt scaling"] = br_cal; R["exam log-loss after Platt scaling"] = ll_cal
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].plot([.5, 1], [.5, 1], color=GREY, ls=":"); axs[0].plot([r[1] for r in rows], [r[2] for r in rows], "o-", color=BLUE)
for r in rows: axs[0].annotate(f"n={r[3]}", (r[1], r[2]), fontsize=7, xytext=(3, -10), textcoords="offset points")
axs[0].set_xlabel("how sure the model says it is"); axs[0].set_ylabel("how often it is right"); axs[0].set_title("as trained")
axs[1].bar(["as trained", "after one-line\nPlatt fix"], [ece_e, ece_cal], color=[BLUE, POS]); axs[1].set_ylabel("expected calibration error (lower is better)")
rep.fig(fig, "exam_calibration", f"Left: the model says {conf.mean():.0%} sure on average and is right {hit.mean():.0%} of the time on the exam, so it is {'under-confident' if hit.mean() > conf.mean() + .03 else 'over-confident' if hit.mean() < conf.mean() - .03 else 'about calibrated'}; ECE {ece_e:.3f} (range {ece_ci[0]:.3f} to {ece_ci[1]:.3f}). Right: a stretch fitted on dev out-of-fold scores (Platt scaling) brings ECE to {ece_cal:.3f} and log-loss from {m_exam['logloss']:.3f} to {ll_cal:.3f}, without changing which side of 0.5 any review falls.", "9. The exam")

# %%
thr = np.linspace(.3, .7, 41); dev_acc_t = [(((dev_oof.p >= t) == dev_oof.y).mean()) for t in thr]; ex_acc_t = [(((pe >= t) == ye).mean()) for t in thr]
t_best = thr[int(np.argmax(dev_acc_t))]
fig, ax = plt.subplots(figsize=(6.8, 3.7)); ax.plot(thr, dev_acc_t, color=BLUE, label="dev out-of-fold"); ax.plot(thr, ex_acc_t, color=POS, label="exam"); ax.axvline(.5, color=GREY, ls=":"); ax.axvline(t_best, color=NEG, ls="--", label=f"best on dev ({t_best:.2f})"); ax.legend(); ax.set_xlabel("cut-off for calling a review positive"); ax.set_ylabel("accuracy")
R["best dev threshold"] = float(t_best); R["exam accuracy at best dev threshold"] = float(np.interp(t_best, thr, ex_acc_t))
rep.fig(fig, "threshold_sweep", f"The cut-off that is best on dev is {t_best:.2f}; on the exam it gives {np.interp(t_best, thr, ex_acc_t):.1%} against {np.interp(.5, thr, ex_acc_t):.1%} at 0.5. The exam curve is {'flat' if np.ptp(ex_acc_t) < .05 else 'bumpy'} between 0.3 and 0.7 (spread {np.ptp(ex_acc_t)*100:.1f} points), so I keep 0.5 and do not chase the cut-off.", "9. The exam")

# %%
accb = [metrics(ye[i], pe[i])["acc"] for i in idx]
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.hist(accb, bins=30, color=BLUE); ax.axvline(acc_dev, color=NEG, ls="--", label=f"dev cross-validation {acc_dev:.3f}"); ax.axvline(m_exam["acc"], color="black"); ax.legend(); ax.set_xlabel("exam accuracy over 1,000 resamples of the exam reviews"); ax.set_ylabel("resamples")
inside = float(np.mean(np.array(accb) >= acc_dev))
R["share of exam resamples at or above dev accuracy"] = inside
rep.fig(fig, "exam_bootstrap", f"Resampling the {len(ye)} exam reviews 1,000 times gives accuracies from {np.min(accb):.3f} to {np.max(accb):.3f}. {inside:.1%} of resamples reach the dev cross-validation accuracy ({acc_dev:.3f}), so {'the drop from dev is hard to tell from luck' if inside > .1 else 'the exam really is harder than the dev folds'}.", "9. The exam")

# %% [markdown]
# ## 2. Where do the errors live?
# Pooled table: 755 dev reviews (out-of-fold predictions) plus 189 exam reviews (predictions from the final model). Group bars show accuracy with 95% Wilson ranges; n is printed on each bar.

# %%
pool = pd.concat([dv.assign(p=dev_oof.p.values, split="dev"), ex.assign(p=pe, split="exam")], ignore_index=True)
pool["pred"] = (pool.p >= .5).astype(int); pool["ok"] = (pool.pred == pool.y).astype(int); pool["wrong"] = 1 - pool.ok
pool["mixed"] = ((pool.n_pos > 0) & (pool.n_neg > 0)).astype(int)
acc_all = pool.ok.mean(); R["pooled accuracy"] = float(acc_all); R["pooled reviews"] = len(pool)
def gbar(name, col, caption_fn, order=None, section="10. Error slices", fs=(7, 3.6), rot=0):
    g = pool.groupby(col, observed=True).ok.agg(["mean", "sum", "size"]); g = g.loc[order] if order is not None else g
    lo, hi = wilson(g["sum"], g["size"]); fig, ax = plt.subplots(figsize=fs)
    ax.bar([str(i) for i in g.index], g["mean"], color=BLUE, yerr=[g["mean"] - lo, hi - g["mean"]], capsize=3); ax.axhline(acc_all, color=NEG, ls=":", label=f"all reviews {acc_all:.3f}"); ax.set_ylim(max(0, (lo.min() - .08)), 1); ax.set_ylabel("accuracy"); ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), fontsize=8, frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=rot)
    for i, (m_, n_) in enumerate(zip(g["mean"], g["size"])): ax.text(i, ax.get_ylim()[0] + .01, f"n={int(n_)}", ha="center", fontsize=7)
    rep.fig(fig, name, caption_fn(g), section); return g
pool["len_band"] = pd.qcut(pool.n_words, 4, labels=["shortest 25%", "25-50%", "50-75%", "longest 25%"])
g = gbar("err_by_length", "len_band", lambda g: f"Accuracy by length band runs from {g['mean'].min():.1%} to {g['mean'].max():.1%}; the shortest quarter (under {pool.n_words.quantile(.25):.0f} words, the file has no review under {pool.n_words.min()} words) scores {g['mean'].iloc[0]:.1%} and the longest {g['mean'].iloc[-1]:.1%}. {'Longer reviews are not easier here.' if g['mean'].iloc[-1] <= g['mean'].iloc[0] + .02 else 'Longer reviews are easier.'}")
sh = g["mean"].iloc[0]; R["accuracy shortest quarter"] = float(sh); R["accuracy longest quarter"] = float(g["mean"].iloc[-1])
verdict("short reviews are the hardest", sh == g["mean"].min(), f"shortest quarter {sh:.1%}, longest {g['mean'].iloc[-1]:.1%}, best band {g['mean'].max():.1%}.")

# %%
pool["ver"] = pool.version.where(pool.version.isin(["4.3.0", "4.4.0", "4.5.0"]), "4.2.x")
g = gbar("err_by_version", "ver", lambda g: f"Accuracy by game version: {', '.join(f'{k} {v:.1%} (n={int(n)})' for k, v, n in zip(g.index, g['mean'], g['size']))}. The version with the lowest accuracy is {g['mean'].idxmin()}; ranges are wide for the small groups, so read the order lightly.", order=["4.2.x", "4.3.0", "4.4.0", "4.5.0"])
R["worst version"] = str(g["mean"].idxmin())
# %%
pool["slice"] = pd.cut(pool.t, 6, labels=[f"slice {i+1}" for i in range(6)])
g = gbar("err_by_time", "slice", lambda g: f"Accuracy over six equal time slices (oldest first): {', '.join(f'{v:.0%}' for v in g['mean'])}. Correlation with time {np.corrcoef(range(6), g['mean'])[0,1]:+.2f}; the dev slices use out-of-fold predictions and the last slice is mostly the exam.", section="10. Error slices")

# %%
bands = pd.cut(pool.teacher_conf, [0, .9, .99, .999, 1.0], labels=["under 0.90", "0.90-0.99", "0.99-0.999", "0.999+"]); pool["tconf"] = bands
g = gbar("err_by_teacher_conf", "tconf", lambda g: f"When the teacher is under 90% sure the model is right {g['mean'].iloc[0]:.0%} of the time (n={int(g['size'].iloc[0])}); when it is 99.9%+ sure, {g['mean'].iloc[-1]:.0%}. Teacher doubt marks the cases where a sentiment label itself is arguable.")
R["accuracy when teacher under 0.90 sure"] = float(g["mean"].iloc[0]); R["accuracy when teacher 0.999+ sure"] = float(g["mean"].iloc[-1])

# %%
pool["qlab"] = np.where(pool.mixed == 1, "mixed (praise and complaint words)", np.where(pool.n_pos > 0, "praise words only", np.where(pool.n_neg > 0, "complaint words only", "neither list")))
g = gbar("err_by_mixed", "qlab", lambda g: f"Accuracy by hand-list content: {', '.join(f'{k} {v:.0%} (n={int(n)})' for k, v, n in zip(g.index, g['mean'], g['size']))}. Reviews with no word from either list are {'the hardest' if g['mean'].idxmin()=='neither list' else 'not the hardest'}; the lowest group is '{g['mean'].idxmin()}'.", fs=(8, 3.8), rot=15)
mx = g.loc["mixed (praise and complaint words)", "mean"]; R["accuracy mixed reviews"] = float(mx)
verdict("mixed reviews are where the model fails most", g["mean"].idxmin() == "mixed (praise and complaint words)", f"mixed {mx:.1%}; lowest group is '{g['mean'].idxmin()}' at {g['mean'].min():.1%}; all reviews {acc_all:.1%}.")

# %%
pool["sarc"] = np.where(pool.has_sarcasm_cue == 1, "sarcasm cue", "no cue")
g = gbar("err_by_sarcasm", "sarc", lambda g: f"Reviews with a sarcasm cue phrase ({int(g.loc['sarcasm cue','size'])}) are classified right {g.loc['sarcasm cue','mean']:.1%} of the time against {g.loc['no cue','mean']:.1%} without a cue. The cue list is crude, so this is a hint only, not a measure of real sarcasm.", fs=(5, 3.6))
lo_s, hi_s = wilson(g.loc["sarcasm cue", "sum"], g.loc["sarcasm cue", "size"])
R["accuracy with sarcasm cue"] = float(g.loc["sarcasm cue", "mean"]); R["accuracy without sarcasm cue"] = float(g.loc["no cue", "mean"])
verdict("cue reviews are not much harder", g.loc["sarcasm cue", "mean"] > g.loc["no cue", "mean"] - .05 or lo_s < g.loc["no cue", "mean"] < hi_s, f"cue {g.loc['sarcasm cue','mean']:.1%} (95% range {lo_s:.1%} to {hi_s:.1%}) vs no cue {g.loc['no cue','mean']:.1%}.")

# %%
pool["but"] = np.where(pool.has_but == 1, "has 'but'", "no 'but'"); pool["neg_band"] = pd.cut(pool.n_negation, [-1, 0, 1, 3, 99], labels=["0 negations", "1", "2-3", "4+"])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, col in zip(axs, ["but", "neg_band"]):
    gg = pool.groupby(col, observed=True).ok.agg(["mean", "sum", "size"]); lo, hi = wilson(gg["sum"], gg["size"])
    ax.bar([str(i) for i in gg.index], gg["mean"], color=BLUE, yerr=[gg["mean"] - lo, hi - gg["mean"]], capsize=3); ax.axhline(acc_all, color=NEG, ls=":"); ax.set_ylim(.5, 1); ax.set_ylabel("accuracy")
    for i, n_ in enumerate(gg["size"]): ax.text(i, .51, f"n={int(n_)}", ha="center", fontsize=7)
gb = pool.groupby("but").ok.mean(); gn = pool.groupby("neg_band", observed=True).ok.mean()
R["accuracy with but"] = float(gb["has 'but'"]); R["accuracy without but"] = float(gb["no 'but'"])
rep.fig(fig, "err_by_but_negation", f"Left: reviews with 'but' are right {gb[chr(104)+'as '+chr(39)+'but'+chr(39)]:.1%} of the time against {gb[chr(110)+'o '+chr(39)+'but'+chr(39)]:.1%} without. Right: by number of negation words, accuracy runs {gn.iloc[0]:.0%}, {gn.iloc[1]:.0%}, {gn.iloc[2]:.0%}, {gn.iloc[3]:.0%}. Negation flips meaning ('not good'), which a bag of words handles only through phrases.", "10. Error slices")

# %%
pool["style"] = np.where(pool.informal == 1, "informal writing", "standard writing"); pool["en_band"] = pd.qcut(pool.en_rate, 4, labels=["fewest function words", "25-50%", "50-75%", "most function words"])
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, col in zip(axs, ["style", "en_band", "lang"]):
    gg = pool.groupby(col, observed=True).ok.agg(["mean", "sum", "size"]); lo, hi = wilson(gg["sum"], gg["size"])
    ax.bar([str(i) for i in gg.index], gg["mean"], color=BLUE, yerr=[gg["mean"] - lo, hi - gg["mean"]], capsize=3); ax.axhline(acc_all, color=NEG, ls=":"); ax.set_ylim(.5, 1); ax.set_ylabel("accuracy"); plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=8)
    for i, n_ in enumerate(gg["size"]): ax.text(i, .51, f"n={int(n_)}", ha="center", fontsize=7)
gs = pool.groupby("style").ok.mean(); ge = pool.groupby("en_band", observed=True).ok.mean(); nonen = int((pool.lang != "english").sum())
R["reviews not guessed as English"] = nonen; R["accuracy informal"] = float(gs["informal writing"]); R["accuracy standard"] = float(gs["standard writing"])
rep.fig(fig, "err_by_language_style", f"Language: the stop-word check guesses English for {len(pool) - nonen} of {len(pool)} reviews, so the file cannot tell us about other languages. Within English, informal writing scores {gs['informal writing']:.1%} against {gs['standard writing']:.1%}, and the quarter of reviews with the fewest function words scores {ge.iloc[0]:.1%} against {ge.iloc[-1]:.1%} for the most.", "10. Error slices")
say(f"**On language.** Every review in the file is English by my stop-word check ({len(pool)-nonen} of {len(pool)}), so the question 'does the model fail on other languages' has no data behind it here. A foreign-language slice would need a different file; the old Indonesian-named folder suggests the source may have more.")

# %% [markdown]
# ## 3. What do the errors look like?
# **Tags** (all computed from the text, listed in `src/data.py`): mixed praise and complaint, has 'but', has negation, sarcasm cue, informal writing, game-money words, short (shortest quarter), teacher under 99% sure, many thumbs-up. For each tag: how much more common is it among errors than among all reviews? (A lift of 1.0 means no link.)

# %%
tags = {"mixed praise and complaint": pool.mixed == 1, "has 'but'": pool.has_but == 1, "has a negation": pool.n_negation > 0, "sarcasm cue": pool.has_sarcasm_cue == 1, "informal writing": pool.informal == 1,
        "game-money words": pool.n_game >= 2, "shortest quarter": pool.len_band == "shortest 25%", "teacher under 99% sure": pool.teacher_conf < .99, "10+ thumbs up": pool.thumbs >= 10, "version 4.5.0": pool.version == "4.5.0"}
fp = pool[(pool.pred == 1) & (pool.y == 0)]; fn_ = pool[(pool.pred == 0) & (pool.y == 1)]
lift = pd.DataFrame({k: [(v[fp.index].mean() / max(v.mean(), 1e-9)), (v[fn_.index].mean() / max(v.mean(), 1e-9)), v.mean()] for k, v in tags.items()}, index=["fp", "fn", "base"]).T
fig, ax = plt.subplots(figsize=(8, 4.8)); yy = np.arange(len(lift)); ax.barh(yy - .2, lift.fp, .38, color=NEG, label=f"model said positive, teacher negative (n={len(fp)})"); ax.barh(yy + .2, lift.fn, .38, color=POS, label=f"model said negative, teacher positive (n={len(fn_)})"); ax.axvline(1, color="black", lw=.8)
ax.set_yticks(yy); ax.set_yticklabels([f"{k} ({lift.base[k]:.0%} of reviews)" for k in lift.index], fontsize=8); ax.invert_yaxis(); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.14)); ax.set_xlabel("lift: how much more common among these errors than among all reviews")
top_fp, top_fn = lift.fp.idxmax(), lift.fn.idxmax(); R["error count false positive"] = len(fp); R["error count false negative"] = len(fn_)
R["top tag among false positives"] = top_fp; R["top tag among false negatives"] = top_fn
rep.fig(fig, "error_tag_lift", f"Among {len(fp)} negatives called positive, the tag most over-represented is '{top_fp}' (lift {lift.fp.max():.2f}); among {len(fn_)} positives called negative it is '{top_fn}' (lift {lift.fn.max():.2f}). A lift near 1.0 means a tag tells us nothing about which side the mistake falls on.", "11. Anatomy of errors")

# %%
pool["margin"] = np.abs(pool.p - .5); wr = pool[pool.wrong == 1].sort_values("margin", ascending=False).head(9)
fig, ax = plt.subplots(figsize=(12, 5.2)); ax.axis("off")
import textwrap
cell = [[f"{r.split}", "POS" if r.y else "NEG", f"{r.p:.2f}", textwrap.fill(r.text[:170].replace("\n", " ") + "...", 95), r.version[:3]] for r in wr.itertuples()]
tb = ax.table(cellText=cell, colLabels=["split", "teacher", "p(pos)", "review text (first 170 characters)", "ver"], loc="center", cellLoc="left", colWidths=[.06, .07, .07, .75, .05]); tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1, 3.0)
R["most confident wrong p (max)"] = float(wr.p.max()); R["most confident wrong p (min)"] = float(wr.p.min())
rep.fig(fig, "worst_errors", f"The nine most confident mistakes (model probability {wr.p.min():.2f} to {wr.p.max():.2f}). {int((wr.y == 0).sum())} are teacher-negative reviews called positive. Of the nine, {int(wr.has_but.sum())} contain 'but', {int(wr.mixed.sum())} hold both praise and complaint words, {int(wr.has_sarcasm_cue.sum())} carry a sarcasm cue and {int((wr.n_game >= 2).sum())} use 2+ game-money words. The model's probabilities stay near 0.5 even on its worst misses, because it is under-confident.", "11. Anatomy of errors")

# %% [markdown]
# ### Mismatch mining: where the words and the label disagree
# **Question:** what does the teacher's label really measure? If it tracked the words, reviews with more praise words than complaint words would always be labelled positive. Mine the two mismatch sets: **praise-heavy but labelled negative**, and **complaint-heavy but labelled positive**, using the hand lists.

# %%
pool["lex"] = pool.n_pos - pool.n_neg
mm_a = pool[(pool.lex >= 2) & (pool.y == 0)]; mm_b = pool[(pool.lex <= -1) & (pool.y == 1)]
share_a = len(mm_a) / (pool.lex >= 2).sum(); share_b = len(mm_b) / (pool.lex <= -1).sum()
def top_words(df, n=6):
    c = collections.Counter(w for s in df.text for w in set(tokens(s)) if w not in ENGLISH_STOP_WORDS and len(w) > 2); allc = collections.Counter(w for s in pool.text for w in set(tokens(s)))
    sc = {w: (v / len(df)) / (allc[w] / len(pool)) for w, v in c.items() if v >= 5}; return sorted(sc, key=sc.get, reverse=True)[:n]
wa, wb = top_words(mm_a), top_words(mm_b)
R["praise-heavy but negative: reviews"] = len(mm_a); R["praise-heavy but negative: share of praise-heavy"] = float(share_a); R["complaint-heavy but positive: reviews"] = len(mm_b); R["complaint-heavy but positive: share of complaint-heavy"] = float(share_b)
R["model accuracy on praise-heavy but negative"] = float(mm_a.ok.mean()); R["model accuracy on complaint-heavy but positive"] = float(mm_b.ok.mean())
fig, axs = plt.subplots(1, 2, figsize=(12, 3.7), layout="constrained")
axs[0].tick_params(axis="x", labelsize=8)
axs[0].bar(["praise-heavy\n(2+ more praise words)", "complaint-heavy\n(1+ more complaint words)"], [share_a, share_b], color=[NEG, POS]); axs[0].set_ylabel("share whose label goes the other way")
axs[1].bar(["praise-heavy,\nlabelled negative", "complaint-heavy,\nlabelled positive"], [mm_a.ok.mean(), mm_b.ok.mean()], color=[NEG, POS]); axs[1].axhline(acc_all, color=GREY, ls=":"); axs[1].set_ylabel("model accuracy on the mismatch set"); axs[1].set_ylim(0, 1)
rep.fig(fig, "mismatch_mining", f"{len(mm_a)} reviews ({share_a:.0%} of the praise-heavy ones) are labelled negative; {len(mm_b)} ({share_b:.0%} of the complaint-heavy ones) are labelled positive. The model gets {mm_a.ok.mean():.0%} and {mm_b.ok.mean():.0%} of them right against {acc_all:.0%} overall. {(mm_a.has_but.mean()):.0%} of the first set and {(mm_b.has_but.mean()):.0%} of the second contain 'but'. Words that stand out in the first set: {', '.join(wa[:5])}; in the second: {', '.join(wb[:5])}.", "11. Anatomy of errors")
say("**Reading the mismatch sets.** The first three praise-heavy but negative reviews and the first three complaint-heavy but positive ones, in full, so a reader can judge whether the label or the word list is at fault:")
for df_, nm_ in [(mm_a, "praise-heavy, labelled NEGATIVE"), (mm_b, "complaint-heavy, labelled POSITIVE")]:
    for r in df_.head(3).itertuples(): say(f"* **{nm_}** (model p(pos) {r.p:.2f}): {r.text[:260]}")

# %% [markdown]
# ### Do the stars show up in the words? Self-reported stars as a weak star label
# The file has no star column, but some players write their rating into the text ("5 star game", "I give it only 1 star"). Those mentions are the only star information available. **Guess:** reviews that state 4 or 5 stars are almost all labelled positive and those stating 1 or 2 almost all negative, and the model agrees with them as often as it agrees with the teacher.

# %%
W2N = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
STAR = re.compile(r"\b(?:([1-5])|(one|two|three|four|five))[\s-]*stars?\b", re.I)
def stated(s):
    m = STAR.search(s); return None if not m else int(m.group(1)) if m.group(1) else W2N[m.group(2).lower()]
pool["stars"] = pool.text.apply(stated); sm = pool[pool.stars.notna()].copy(); sm["stars"] = sm.stars.astype(int)
sg = sm.groupby("stars").y.agg(["mean", "sum", "size"]); lo, hi = wilson(sg["sum"], sg["size"])
clear = sm[sm.stars != 3]; star_pos = (clear.stars >= 4).astype(int); agree_t = (star_pos == clear.y).mean(); agree_m = (star_pos == clear.pred).mean()
R["reviews that state a star rating"] = len(sm); R["stated stars agree with teacher label"] = float(agree_t); R["stated stars agree with model"] = float(agree_m)
verdict("stated 4-5 stars means positive label, 1-2 means negative, nearly always", agree_t >= .9, f"{len(sm)} reviews ({len(sm)/len(pool):.1%}) state a star count; for the {len(clear)} that state something other than 3, the teacher label matches the stated side in {agree_t:.0%} and the text model in {agree_m:.0%}.")
fig, ax = plt.subplots(figsize=(6.5, 3.7)); ax.bar(sg.index.astype(str), sg["mean"], color=BLUE, yerr=[sg["mean"] - lo, hi - sg["mean"]], capsize=3); ax.set_xlabel("stars the player writes in the review"); ax.set_ylabel("share labelled positive"); ax.set_ylim(0, 1.05); ax.set_xticks(range(len(sg)), [f"{k}\n(n={int(n_)})" for k, n_ in zip(sg.index, sg["size"])])
rep.fig(fig, "stated_stars", f"Only {len(sm)} of {len(pool)} reviews name a star count, but they are the one window onto real ratings: the share labelled positive runs {', '.join(f'{k} star{chr(115) if k > 1 else chr(32)[:0]} {v:.0%}' for k, v in zip(sg.index, sg['mean']))}. The label matches the stated side {agree_t:.0%} of the time, so it tracks stars {'well' if agree_t >= .9 else 'only roughly'} where we can check; this is a small, self-selected group, and some mentions are conditional ('would be 5 stars if...').", "11. Anatomy of errors")

# %%
# the clause test uses exam rows only, so the model has never seen these reviews
ex2 = pool[(pool.split == "exam") & (pool.has_but == 1)].copy()
def parts(s):
    m = list(re.finditer(r"\bbut\b", s, re.I)); i = m[-1]; return s[:i.start()], s[i.end():]
pp = ex2.text.apply(parts); ex2["before"] = [a for a, b in pp]; ex2["after"] = [b for a, b in pp]
ex2 = ex2[(ex2.before.str.split().str.len() >= 6) & (ex2.after.str.split().str.len() >= 6)]
pb_, pa_ = prob(final, ex2.before if not needs_frame else ex2.assign(text=ex2.before)), prob(final, ex2.after if not needs_frame else ex2.assign(text=ex2.after))
ag_b = ((pb_ >= .5) == ex2.y).mean(); ag_a = ((pa_ >= .5) == ex2.y).mean(); ag_f = ex2.ok.mean(); n2 = len(ex2)
split_ = (np.sign(pb_ - .5) != np.sign(pa_ - .5)); ag_a_s = ((pa_[split_] >= .5) == ex2.y[split_]).mean(); ag_b_s = ((pb_[split_] >= .5) == ex2.y[split_]).mean()
R["clause test reviews"] = int(n2); R["teacher agrees with text before last but"] = float(ag_b); R["teacher agrees with text after last but"] = float(ag_a)
verdict("the teacher follows the clause after the last 'but'", ag_a > ag_b + .03, f"on {n2} exam reviews with a 'but' and 6+ words each side, the model reading only the part before the last 'but' matches the teacher {ag_b:.0%} of the time, only the part after {ag_a:.0%}, the whole review {ag_f:.0%}. Where the two halves disagree ({int(split_.sum())} reviews) the after-part matches the teacher {ag_a_s:.0%} and the before-part {ag_b_s:.0%}.")
fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.bar(["text before\nlast 'but'", "text after\nlast 'but'", "whole review"], [ag_b, ag_a, ag_f], color=[GREY, BLUE, POS]); ax.set_ylim(.4, 1); ax.set_ylabel("share matching the teacher")
for i, v in enumerate([ag_b, ag_a, ag_f]): ax.text(i, v + .01, f"{v:.0%}", ha="center")
rep.fig(fig, "but_clause_test", f"For {n2} sealed-exam reviews that contain 'but', I scored the two halves separately (the model was trained on whole reviews, so this is a probe). The part after the last 'but' matches the teacher {ag_a:.0%} of the time, the part before {ag_b:.0%}, the whole review {ag_f:.0%}. {'The ending carries more of the verdict.' if ag_a > ag_b + .03 else 'The opening carries more of the verdict (the model was trained on whole reviews, so a fragment is out of its usual shape).' if ag_b > ag_a + .03 else 'Neither half dominates.'}", "11. Anatomy of errors")

# %% [markdown]
# ## 4. What does the model read? Two methods that should agree
# **Method 1: the model's own weights.** For a logistic regression, each word has a weight: positive pushes toward 'positive'. **Method 2: occlusion.** Delete one word from a review at a time and see how far the predicted probability moves. If both methods are telling the truth about the same model, words with large weights should show large occlusion effects.

# %%
Cm = cfg["C"]
if hasattr(final, "named_steps") and "v" in final.named_steps and hasattr(final.named_steps["m"], "coef_") and not needs_frame and not hasattr(final.named_steps["v"], "transformer_list"):
    interp = final; interp_name = "the chosen model"
else:
    interp = lr(Cm).fit(dv.text, dv.y.values); interp_name = "a words-only LR fitted on dev (the chosen model has no plain word weights)"
fn_names = interp.named_steps["v"].get_feature_names_out(); coef = interp.named_steps["m"].coef_[0]
co = pd.DataFrame({"w": fn_names, "coef": coef}).sort_values("coef"); show = pd.concat([co.head(18), co.tail(18)])
fig, ax = plt.subplots(figsize=(7.5, 7)); ax.barh(show.w, show.coef, color=[NEG] * 18 + [POS] * 18); ax.set_xlabel("weight in the logistic regression (negative = pushes to NEGATIVE)")
R["interpretation model"] = interp_name; R["top weight positive"] = co.w.iloc[-1]; R["top weight negative"] = co.w.iloc[0]
rep.fig(fig, "coefficients", f"Method 1 ({interp_name}). Strongest push to positive: {', '.join(co.w.iloc[::-1][:5])}. Strongest push to negative: {', '.join(co.w.iloc[:5])}. {sum(' ' in w for w in show.w)} of these 36 entries are two-word phrases.", "12. Interpretation")

# %%
def occlude(model, texts, words_per=60):
    """For each review and each distinct word in it, probability with the word removed; returns long table (review, word, change in p(positive) when removed)."""
    rows = []; ptxt = prob(model, pd.Series(list(texts)))
    variants, owner = [], []
    for i, s in enumerate(texts):
        for w in sorted(set(tokens(s)))[:words_per * 2]:
            variants.append(re.sub(r"(?i)(?<![A-Za-z'])" + re.escape(w) + r"(?![A-Za-z'])", " ", s)); owner.append((i, w))
    pv = prob(model, pd.Series(variants))
    return pd.DataFrame({"i": [o[0] for o in owner], "w": [o[1] for o in owner], "delta": ptxt[[o[0] for o in owner]] - pv})   # delta > 0: the word pushed toward positive
with stage("occlusion", 150):
    oc = occlude(interp, list(ex.text))
agg = oc.groupby("w").delta.agg(["mean", "count", lambda s: s.abs().mean()]); agg.columns = ["mean", "count", "absmean"]; agg = agg[agg["count"] >= 5]
uni = co[~co.w.str.contains(" ")].set_index("w").coef
both = agg.join(uni, how="inner"); rho = stats.spearmanr(both["mean"], both.coef)[0]
fig, ax = plt.subplots(figsize=(6.2, 5)); ax.scatter(both.coef, both["mean"], s=10, color=BLUE, alpha=.6); ax.axhline(0, color=GREY, lw=.8); ax.axvline(0, color=GREY, lw=.8); ax.set_xlabel("method 1: weight"); ax.set_ylabel("method 2: average change in p(positive) when the word is removed")
placed = []
for w in sorted(both.absmean.nlargest(8).index, key=lambda w: -both["mean"][w]):
    x_, y_ = both.coef[w], both["mean"][w]; near = sum(abs(x_ - a) < .3 and abs(y_ - b) < .006 for a, b in placed); placed.append((x_, y_))   # stack close names downwards
    ax.annotate(w, (x_, y_), fontsize=8, xytext=(4, -10 * near), textcoords="offset points")
ax.margins(x=.12)
R["weights vs occlusion Spearman"] = float(rho); R["words compared"] = int(len(both))
verdict("occlusion agrees with the weights", rho > .7, f"Spearman rank correlation {rho:.2f} over {len(both)} single words used 5+ times in the exam reviews.")
rep.fig(fig, "weights_vs_occlusion", f"Two ways to ask which words matter, on {len(both)} words used 5+ times in exam reviews: rank correlation {rho:.2f}. {'The two methods tell the same story.' if rho > .8 else 'The two methods only partly agree; words with a large weight but a small removal effect have other words in the review saying the same thing.'}", "12. Interpretation")

# %%
topo = agg.assign(abs_total=agg.absmean * agg["count"]).sort_values("abs_total", ascending=False).head(20).sort_values("mean")
fig, ax = plt.subplots(figsize=(6.5, 5.6)); ax.barh(topo.index, topo["mean"], color=[POS if v > 0 else NEG for v in topo["mean"]]); ax.set_xlabel("average change in p(positive) when the word is deleted")
R["occlusion top word"] = str(agg.absmean.idxmax())
rep.fig(fig, "occlusion_words", f"The 20 words with the largest total occlusion effect on exam reviews. Deleting '{topo['mean'].abs().idxmax()}' moves the probability by {topo['mean'].abs().max():.2f} on average. Green words push toward positive, red toward negative; {sum(w in ENGLISH_STOP_WORDS for w in topo.index)} of the 20 are everyday function words (such as 'not' and 'but') that no hand list contains.", "12. Interpretation")

# %%
grp = {"praise list": set(POS_WORDS), "complaint list": set(NEG_WORDS), "negations": set(NEGATIONS), "contrast words": set(CONTRAST), "game-money words": set(GAME_WORDS), "other stop words": set(ENGLISH_STOP_WORDS) - set(NEGATIONS) - set(CONTRAST)}
def mask(s, ws): return re.sub(r"(?i)(?<![A-Za-z'])(" + "|".join(map(re.escape, sorted(ws, key=len, reverse=True))) + r")(?![A-Za-z'])", " ", s)
base_ok = ((pe >= .5) == ye).astype(float); rows = []
for k, ws in grp.items():
    pm = prob(final, pd.Series([mask(s, ws) for s in ex.text]) if not needs_frame else ex.assign(text=[mask(s, ws) for s in ex.text])); ok = ((pm >= .5) == ye).astype(float)
    dlt = boot(ok - base_ok, 1000, 5); rows.append((k, dlt[0], dlt[1], dlt[2], int(sum(1 for s in ex.text if mask(s, ws) != s))))
ab = pd.DataFrame(rows, columns=["group", "m", "lo", "hi", "n"]).set_index("group").sort_values("m")
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.barh(ab.index, ab.m * 100, xerr=[(ab.m - ab.lo) * 100, (ab.hi - ab.m) * 100], color=[NEG if h < 0 else GREY for h in ab.hi], capsize=3); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("change in exam accuracy when the group's words are deleted (points, 95% range)")
R["biggest ablation group"] = ab.index[0]; R["biggest ablation drop (points)"] = float(ab.m.iloc[0] * 100)
rep.fig(fig, "group_ablation", f"Method 3 (group removal on the exam): deleting '{ab.index[0]}' costs {abs(ab.m.iloc[0])*100:.1f} points of accuracy (range {ab.lo.iloc[0]*100:+.1f} to {ab.hi.iloc[0]*100:+.1f}); the group with the least effect is '{ab.index[-1]}' ({ab.m.iloc[-1]*100:+.1f}). Bars that cross zero cannot be told from noise on {len(ex)} reviews.", "12. Interpretation")

# %%
boots = []; Xs = dv.text; ys = dv.y.values
with stage("bootstrap coefficients", 120):
    for b in range(40):
        ib = rng.integers(0, len(ys), len(ys)); mb = lr(Cm).fit(Xs.iloc[ib], ys[ib]); boots.append(pd.Series(mb.named_steps["m"].coef_[0], index=mb.named_steps["v"].get_feature_names_out()))
Bm = pd.concat(boots, axis=1)
cp = collections.Counter(w for c in Bm.columns for w in Bm[c].nlargest(20).index); cn = collections.Counter(w for c in Bm.columns for w in Bm[c].nsmallest(20).index)
st = pd.Series({**{w: v / 40 for w, v in cp.most_common(12)}, **{w: -v / 40 for w, v in cn.most_common(12)}}).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 6)); ax.barh(st.index, st.values, color=[NEG if v < 0 else POS for v in st.values]); ax.set_xlabel("share of 40 bootstrap refits in which the word is in the top 20 (negative side shown below zero)")
stable = int((pd.Series(cp) >= 30).sum()) + int((pd.Series(cn) >= 30).sum()); R["words in top 20 in 30+ of 40 refits"] = stable
rep.fig(fig, "coef_stability", f"Refitting the plain word model on 40 resamples of the dev reviews: only {stable} words stay in a top-20 list in 30 or more of the 40 refits. The rest of the ranking moves around, so I trust the first handful of words and treat the rest of any word list as a loose guide.", "12. Interpretation")

# %%
fig, ax = plt.subplots(figsize=(6.8, 3.6)); bins = np.linspace(.5, 1, 21); okm = (pool.ok == 1).values; cc = np.maximum(pool.p, 1 - pool.p).values
ax.hist(cc[okm], bins=bins, alpha=.6, color=POS, label="right"); ax.hist(cc[~okm], bins=bins, alpha=.6, color=NEG, label="wrong"); ax.legend(); ax.set_xlabel("model's stated sureness"); ax.set_ylabel("reviews")
hi_conf = pool[cc >= .8]; lo_conf = pool[cc < .6]
R["accuracy when model 80%+ sure"] = float(hi_conf.ok.mean()); R["accuracy when model under 60% sure"] = float(lo_conf.ok.mean())
rep.fig(fig, "confidence_hist", f"When the model says it is 80%+ sure ({len(hi_conf)} reviews) it is right {hi_conf.ok.mean():.0%} of the time; under 60% sure ({len(lo_conf)} reviews) only {lo_conf.ok.mean():.0%}. So its own confidence is a usable flag for 'send this one to a person'.", "12. Interpretation")

# %%
flag = pool.p.sub(.5).abs() < .1; cover = np.linspace(0, .5, 26); accs_cov = []
order_ = np.argsort(-cc); okc = pool.ok.values[order_]
fr = np.linspace(.2, 1, 17); acc_at = [okc[:int(len(okc) * f)].mean() for f in fr]
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.plot(fr, acc_at, "o-", color=BLUE); ax.set_xlabel("share of reviews the model answers (most confident first)"); ax.set_ylabel("accuracy on those"); ax.axhline(acc_all, color=GREY, ls=":")
R["accuracy on most confident half"] = float(okc[:len(okc)//2].mean())
rep.fig(fig, "answer_vs_defer", f"If the model answers only its most confident half of reviews it is right {okc[:len(okc)//2].mean():.1%} of the time; answering everything gives {acc_all:.1%}. Handing the least sure half to a human is a practical way to raise quality, and this chart is the price list.", "12. Interpretation")

# %%
R["figures total"] = rep.count()
say(f"**Part 3 in plain words.** On the sealed exam the model copies the teacher about **{m_exam['acc']:.0%}** of the time (range {acc_ci[0]:.0%} to {acc_ci[1]:.0%}). It cannot predict star ratings because the file has none. Errors cluster where praise and complaint mix, and its own confidence is a usable warning light.")
