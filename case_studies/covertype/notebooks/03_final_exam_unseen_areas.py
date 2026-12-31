# %% [markdown]
# # Forest cover, part 3: the final exam on unseen areas
#
# **What happens here.** The exam blocks, set aside in notebook 01, are opened **once**. The model chosen in notebook 02 (settings in `data/cache/best.json`) and four rivals are trained on development cells only, then scored on the exam. Nothing is changed after seeing the exam numbers.
#
# **What I check, in order.** (1) How good is it, with a range around the number? (2) Is the block-fold estimate from notebook 02 honest? (3) Which types and areas does it get wrong? (4) Can I trust the percentages it gives (calibration)? (5) What does the model lean on, seen by two different methods?
#
# **Words used in this notebook**
# * **Block bootstrap**: redraw the exam blocks with replacement 200 times and recompute the score each time. Blocks are redrawn whole, because cells inside a block are not independent. The spread of the 200 scores is the range.
# * **Calibration**: when the model says "80% sure", is it right about 80% of the time? **ECE** is the average gap between "how sure" and "how often right".
# * **Permutation importance**: shuffle one column among the exam cells and see how much the score drops. A big drop means the model leans on that column.
# * **SHAP**: for one cell and one type, how many points of the model's score each column added or removed. Averaging the size of those pushes over many cells gives a global importance that also shows direction.
# * **Partial dependence**: set one column to a value for every cell, ask the model, and average. Plotting that over a range of values shows what the model does as the column moves.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score, f1_score, accuracy_score
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from reportkit import Report, stage
from data import SMOKE, NJOBS, SEED, CLASSES, RAW_FEATS, FIT_ROWS, N_BOOT, N_SHAP, WILD_NAMES
from features import GROUPS
from models import cells_ratio, zoo, score, proba_full
from nbutil import OUT, CACHE, COLORS, say, load, confusion, heat, wilson
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT)
raw, df, ex, X = load()
cfg = json.loads((CACHE / "best.json").read_text()); feats = cfg["features"]
dev, exi = np.where(~ex)[0], np.where(ex)[0]
fit_idx = np.sort(np.random.RandomState(SEED).choice(dev, min(FIT_ROWS, len(dev)), replace=False))
Xtr, ytr = X.iloc[fit_idx][feats].reset_index(drop=True), df.y.values[fit_idx]
print(f"train on {len(fit_idx):,} development cells; exam holds {len(exi):,} cells in {df.block[ex].nunique()} blocks; features {len(feats)}; settings {cfg['params']}")

# %% [markdown]
# ## 1. Train everything on development cells only
# The final model gets many more cells than the tuning sample (notebook 02 showed the learning curve). Fitted models are saved to disk, so a re-run does not retrain.

# %%
def final_lgb(): return LGBMClassifier(**cfg["params"], class_weight=cfg["class_weight"], n_jobs=NJOBS, random_state=SEED, verbose=-1)
elev = make_pipeline(ColumnTransformer([("c", "passthrough", ["Elevation"])]), DecisionTreeClassifier(max_depth=6, min_samples_leaf=40, random_state=SEED))
rivals = {"Always the biggest type": DummyClassifier(strategy="prior"), "Elevation-only rule": elev, "Logistic regression": zoo()["Logistic regression"], "kNN (k=5)": zoo()["k nearest neighbours"], "Random forest": zoo()["Random forest"], "Final LightGBM": final_lgb()}
pk = CACHE / "final_models.joblib"
with stage("fit all", 2400 if not SMOKE else 600):
    if pk.exists():
        models = joblib.load(pk); print("loaded cached models")
    else:
        models = {}
        for n, m in rivals.items():
            t = time.time(); models[n] = m.fit(Xtr[RAW_FEATS] if n != "Final LightGBM" else Xtr, ytr); print(f"{n}: {time.time()-t:.1f}s")
        joblib.dump(models, pk)

# %% [markdown]
# ## 2. Open the exam (once)
# One cell predicts every exam cell with every model. A marker file records that this happened.

# %%
(CACHE / "exam_opened.txt").write_text(f"exam opened once at {time.ctime()} with {len(exi)} cells\n")
Xe_all = X.iloc[exi].reset_index(drop=True); ye = df.y.values[exi]; be = df.block.values[exi]; de = df.iloc[exi].reset_index(drop=True)
PE = {n: proba_full(m, Xe_all[RAW_FEATS] if n != "Final LightGBM" else Xe_all[feats]) for n, m in models.items()}
ex_scores = pd.DataFrame({n: score(ye, p) for n, p in PE.items()}).T
P = PE["Final LightGBM"]; pred = P.argmax(1)
ex_scores.round(3)

# %%
cvres = {k: rep.res.get(k) for k in ["block-fold accuracy, tuned (%)", "block-fold macro F1, tuned (%)", "accuracy elevation-only rule (%)", "accuracy always-biggest-type (%)"]}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)  # shared names, so value labels cannot run into the right panel
order_e = list(ex_scores.sort_values("accuracy").index)
for j, c in enumerate(["accuracy", "macro_f1"]):
    ax[j].barh(order_e, ex_scores.loc[order_e, c] * 100, color=["#f58518" if n == "Final LightGBM" else "#9aa5b1" for n in order_e]); ax[j].set_xlabel(f"{'accuracy' if c == 'accuracy' else 'macro F1'} on the exam (%)")
    for i, n in enumerate(order_e): ax[j].text(ex_scores.loc[n, c] * 100 + .5, i, f"{ex_scores.loc[n, c]*100:.1f}", va="center", fontsize=8)
    ax[j].set_xlim(0, ex_scores[c].max() * 100 * 1.15)
fig.tight_layout(w_pad=2)
ae, fe_ = ex_scores.loc["Final LightGBM", "accuracy"] * 100, ex_scores.loc["Final LightGBM", "macro_f1"] * 100
rival_best = ex_scores.drop("Final LightGBM").accuracy.idxmax()
rep.fig(fig, "exam_scoreboard", f"On the exam the final model gets {ae:.1f}% accuracy and {fe_:.1f}% macro F1. The best rival is {rival_best} at {ex_scores.loc[rival_best,'accuracy']*100:.1f}%. The elevation-only rule gets {ex_scores.loc['Elevation-only rule','accuracy']*100:.1f}% and always-the-biggest-type {ex_scores.loc['Always the biggest type','accuracy']*100:.1f}%.", "10. Final exam: how good is it")
rep.result("EXAM accuracy (%)", round(float(ae), 2)); rep.result("EXAM macro F1 (%)", round(float(fe_), 2)); rep.result("EXAM best rival", f"{rival_best} {ex_scores.loc[rival_best,'accuracy']*100:.1f}%")
rep.result("EXAM elevation-only rule accuracy (%)", round(float(ex_scores.loc["Elevation-only rule", "accuracy"] * 100), 2))

# %% [markdown]
# **Note 3.1.** The exam was opened in one cell and nothing was changed afterwards.
#
# ## 3. How sure am I of those numbers? Block bootstrap
# **How:** one 7x7 table of answers per exam block, redraw blocks 200 times (30 in a smoke run), add the tables up, recompute each score. The same redraws are used for every model so differences between models are paired.

# %%
ub = np.unique(be); bidx = {b: i for i, b in enumerate(ub)}; bi = np.array([bidx[b] for b in be])
def block_tables(p):
    t = np.zeros((len(ub), 7, 7)); np.add.at(t, (bi, ye, p.argmax(1)), 1); return t
BT = {n: block_tables(p) for n, p in PE.items()}
def m_acc(c): return np.trace(c) / c.sum()
def m_f1(c):
    tp = np.diag(c); pr = tp / np.maximum(c.sum(0), 1); rc = tp / np.maximum(c.sum(1), 1); return np.mean(2 * pr * rc / np.maximum(pr + rc, 1e-12))
rs = np.random.RandomState(SEED); draws = rs.randint(0, len(ub), (N_BOOT, len(ub)))
boot = {n: np.array([[m_acc(t[d].sum(0)), m_f1(t[d].sum(0))] for d in draws]) * 100 for n, t in BT.items()}
fb = boot["Final LightGBM"]; lo, hi = np.percentile(fb, [2.5, 97.5], axis=0)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
for j, (nm, c) in enumerate([("accuracy (%)", "#4c78a8"), ("macro F1 (%)", "#54a24b")]):
    ax[j].hist(fb[:, j], bins=25, color=c); ax[j].axvline(lo[j], c="k", ls="--"); ax[j].axvline(hi[j], c="k", ls="--"); ax[j].axvline([ae, fe_][j], c="r"); ax[j].set_xlabel(nm); ax[j].set_ylabel(f"redraws (of {N_BOOT})")
rep.fig(fig, "bootstrap_ranges", f"Over {N_BOOT} block redraws, accuracy ranges {lo[0]:.1f}% to {hi[0]:.1f}% (95% range around the exam value {ae:.1f}%) and macro F1 {lo[1]:.1f}% to {hi[1]:.1f}% (exam value {fe_:.1f}%). The macro range is wider by {(hi[1]-lo[1])-(hi[0]-lo[0]):+.1f} points because small types lean on few blocks.", "10. Final exam: how good is it")
rep.result("EXAM accuracy 95% range", f"{lo[0]:.1f} to {hi[0]:.1f}"); rep.result("EXAM macro F1 95% range", f"{lo[1]:.1f} to {hi[1]:.1f}")

# %%
riv = [n for n in PE if n not in ("Final LightGBM", "Always the biggest type")]
dif = {n: boot["Final LightGBM"] - boot[n] for n in riv}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for j, nm in enumerate(["accuracy", "macro F1"]):
    m_ = [dif[n][:, j].mean() for n in riv]; l_ = [np.percentile(dif[n][:, j], 2.5) for n in riv]; h_ = [np.percentile(dif[n][:, j], 97.5) for n in riv]
    ax[j].errorbar(m_, range(len(riv)), xerr=[np.array(m_) - l_, np.array(h_) - m_], fmt="o", capsize=4, color="#f58518"); ax[j].axvline(0, c="k", lw=1); ax[j].set_yticks(range(len(riv))); ax[j].set_yticklabels(riv); ax[j].set_xlabel(f"final model minus rival, {nm} (points)"); ax[j].invert_yaxis(); ax[j].set_xlim(min(ax[j].get_xlim()[0], 0) - 1, ax[j].get_xlim()[1] + 3)
    if j == 1: ax[j].set_yticklabels([])  # same order as the left panel
cl = [n for n in riv if np.percentile(dif[n][:, 0], 2.5) > 0]
rep.fig(fig, "paired_differences", f"The final model beats {len(cl)} of {len(riv)} rivals clearly on accuracy (the whole 95% range above zero): {', '.join(cl) or 'none'}. Against {riv[int(np.argmin([dif[n][:,0].mean() for n in riv]))]}, the closest rival, the average gap is {min(dif[n][:,0].mean() for n in riv):+.1f} points.", "10. Final exam: how good is it")

# %%
cvA, cvF = cvres["block-fold accuracy, tuned (%)"], cvres["block-fold macro F1, tuned (%)"]
assert cvA is not None, "run notebook 02 first"
fig, ax = plt.subplots(figsize=(7, 4)); xx = np.arange(2)
ax.bar(xx - .2, [cvA or 0, cvF or 0], .4, label="notebook 02: block folds on development cells", color="#4c78a8"); ax.bar(xx + .2, [ae, fe_], .4, yerr=[[ae - lo[0], fe_ - lo[1]], [hi[0] - ae, hi[1] - fe_]], capsize=4, label="exam on unseen blocks", color="#f58518")
ax.set_xticks(xx); ax.set_xticklabels(["accuracy", "macro F1"]); ax.set_ylabel("%"); ax.set_ylim(0, 110); ax.legend(fontsize=8, loc="upper center", ncol=1)
ratio = cells_ratio(len(fit_idx), int(rep.res.get("tuning sample size", len(fit_idx))))
rep.fig(fig, "cv_vs_exam", f"Block-fold estimate from notebook 02: accuracy {cvA}% and macro F1 {cvF}%. The exam gives {ae:.1f}% and {fe_:.1f}%. The final model trained on about {ratio:.0f} times as many cells as each tuning fold, which tends to lift the score, while the exam areas can be harder or easier than average, which moves it either way.", "10. Final exam: how good is it")

# %% [markdown]
# ## 4. Where are the mistakes? The multiclass view

# %%
cmc, cmn = confusion(ye, pred), confusion(ye, pred, normalize=True)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2)); heat(ax[0], cmn, CLASSES, ".2f", vmax=1); ax[0].set_title("Where each true type was sent (rows add to 1)"); heat(ax[1], cmc, CLASSES, ".0f", "Greens"); ax[1].set_title("Counts"); ax[1].set_yticks([]); ax[0].set_ylabel("true type"); ax[0].set_xlabel("model's answer")
off = cmc.copy(); np.fill_diagonal(off, 0); pairs = pd.Series({(i, j): off[i, j] + off[j, i] for i in range(7) for j in range(i + 1, 7)}).sort_values(ascending=False); nerr = int(off.sum())
rec = np.diag(cmn)
rep.fig(fig, "exam_confusion", f"{nerr:,} of {len(ye):,} exam cells are wrong. The biggest confusion pair is {CLASSES[pairs.index[0][0]]} with {CLASSES[pairs.index[0][1]]} ({pairs.iloc[0]/nerr*100:.0f}% of mistakes), then {CLASSES[pairs.index[1][0]]} with {CLASSES[pairs.index[1][1]]} ({pairs.iloc[1]/nerr*100:.0f}%). Recall runs from {rec.min()*100:.0f}% ({CLASSES[int(rec.argmin())]}) to {rec.max()*100:.0f}% ({CLASSES[int(rec.argmax())]}).", "11. Mistakes and per-type views")
rep.result("EXAM biggest confusion pair", f"{CLASSES[pairs.index[0][0]]} / {CLASSES[pairs.index[0][1]]} ({pairs.iloc[0]/nerr*100:.0f}% of mistakes)")

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4)); ap_, au_ = [], []
for k in range(7):
    yk = ye == k
    if yk.sum() == 0 or yk.all(): continue
    pr_, rc_, _ = precision_recall_curve(yk, P[:, k]); ap_.append((k, average_precision_score(yk, P[:, k]))); ax[0].plot(rc_, pr_, color=COLORS[k], label=f"{CLASSES[k]} ({ap_[-1][1]:.2f})")
    fp_, tp_, _ = roc_curve(yk, P[:, k]); au_.append((k, roc_auc_score(yk, P[:, k]))); ax[1].plot(fp_, tp_, color=COLORS[k], label=f"{CLASSES[k]} ({au_[-1][1]:.3f})")
ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].legend(fontsize=7, title="average precision"); ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_xlabel("false alarm rate"); ax[1].set_ylabel("true hit rate"); ax[1].legend(fontsize=7, title="AUC", loc="lower right")
wa_, wu_ = min(ap_, key=lambda t: t[1]), min(au_, key=lambda t: t[1])
rep.fig(fig, "one_vs_rest_curves", f"One type against all others. Lowest average precision: {CLASSES[wa_[0]]} ({wa_[1]:.2f}). Lowest AUC: {CLASSES[wu_[0]]} ({wu_[1]:.3f}). Macro-average AUC is {np.mean([a for _, a in au_]):.3f}.", "11. Mistakes and per-type views")
mac_w = f1_score(ye, pred, average="macro") * 100; wei_w = f1_score(ye, pred, average="weighted") * 100
rep.result("EXAM macro F1 vs weighted F1", f"{mac_w:.1f} vs {wei_w:.1f}")

# %%
rows_ = []
for n in PE: rows_.append({"model": n, "macro F1": f1_score(ye, PE[n].argmax(1), average="macro") * 100, "weighted F1": f1_score(ye, PE[n].argmax(1), average="weighted") * 100, "accuracy": accuracy_score(ye, PE[n].argmax(1)) * 100})
mw = pd.DataFrame(rows_).set_index("model").loc[order_e]
fig, ax = plt.subplots(figsize=(9, 4)); mw.plot.barh(ax=ax, width=.8); ax.set_xlabel("score on the exam (%)"); ax.legend(fontsize=8, loc="lower right")
gp = (mw["weighted F1"] - mw["macro F1"])
rep.fig(fig, "macro_vs_weighted", f"Weighted F1 sits close to accuracy for every model ({mw.loc['Final LightGBM','weighted F1']:.1f} against {mw.loc['Final LightGBM','accuracy']:.1f} for the final model), while macro F1 is {mw.loc['Final LightGBM','macro F1']:.1f}. The gap between weighted and macro is largest for {gp.idxmax()} ({gp.max():.1f} points) and smallest for {gp.idxmin()} ({gp.min():.1f}).", "11. Mistakes and per-type views")

# %% [markdown]
# ## 5. Can the percentages be trusted? Calibration
# **How:** for each exam cell take the model's highest probability (its confidence). Group cells into 10 confidence bands and compare the average confidence with how often the answer was right. A diagonal line is perfect.

# %%
conf, ok = P.max(1), pred == ye
bins = np.linspace(.3, 1, 11); bi_ = np.clip(np.digitize(conf, bins) - 1, 0, 9)
cal = pd.DataFrame({"n": np.bincount(bi_, minlength=10), "conf": [conf[bi_ == b].mean() if (bi_ == b).any() else np.nan for b in range(10)], "acc": [ok[bi_ == b].mean() if (bi_ == b).any() else np.nan for b in range(10)]})
ece = float(np.nansum(cal.n * (cal.conf - cal.acc).abs()) / cal.n.sum())
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2)); ax[0].plot([0, 1], [0, 1], "k:"); ax[0].plot(cal.conf, cal.acc, marker="o"); ax[0].set_xlabel("how sure the model is"); ax[0].set_ylabel("how often it is right"); ax[0].set_title(f"Reliability, ECE = {ece*100:.1f} points")
ax[1].bar(range(10), cal.n, color="#9aa5b1"); ax[1].set_xticks(range(10)); ax[1].set_xticklabels([f"{bins[i]:.2f}" for i in range(10)], rotation=45, fontsize=8); ax[1].set_xlabel("confidence band start"); ax[1].set_ylabel("exam cells")
over = (cal.conf - cal.acc).mean()
rep.fig(fig, "calibration_top_label", f"Average confidence is {conf.mean()*100:.1f}% while the model is right {ok.mean()*100:.1f}% of the time. ECE is {ece*100:.1f} points. In the top band ({bins[-2]:.2f}+), {cal.n.iloc[-1]:,} cells have {cal.acc.iloc[-1]*100:.1f}% accuracy. On average the model is {'over' if over > 0 else 'under'}confident in the bands that have cells ({over*100:+.1f} points).", "12. Calibration")
rep.result("EXAM calibration error ECE (points)", round(ece * 100, 2))

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 4)); sh = [0, 1, int(np.argmin(rec))]
for a_, k in zip(ax, dict.fromkeys(sh)):
    q = np.quantile(P[:, k], np.linspace(0, 1, 9)); q = np.unique(q)
    b_ = np.clip(np.digitize(P[:, k], q[1:-1]), 0, len(q) - 2); xs = [P[b_ == b, k].mean() for b in range(len(q) - 1)]; ys = [(ye[b_ == b] == k).mean() for b in range(len(q) - 1)]
    a_.plot([0, 1], [0, 1], "k:"); a_.plot(xs, ys, marker="o", color=COLORS[k]); a_.set_title(CLASSES[k], fontsize=10); a_.set_xlabel("predicted chance"); a_.set_ylabel("share that really are this type")
rep.fig(fig, "calibration_per_type", f"Per-type reliability for {', '.join(CLASSES[k] for k in dict.fromkeys(sh))}. Mean predicted chance of {CLASSES[sh[0]]} is {P[:, sh[0]].mean()*100:.1f}% against a real share of {(ye == sh[0]).mean()*100:.1f}% of exam cells. For {CLASSES[sh[2]]} it is {P[:, sh[2]].mean()*100:.1f}% against {(ye == sh[2]).mean()*100:.1f}%.", "12. Calibration")

# %%
th = np.linspace(.3, .99, 30); cov = [(conf >= t).mean() * 100 for t in th]; acc_t = [ok[conf >= t].mean() * 100 if (conf >= t).any() else np.nan for t in th]
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); ax[0].hist([conf[ok], conf[~ok]], bins=20, color=["#4c78a8", "#e45756"], label=["right", "wrong"], stacked=True); ax[0].set_xlabel("confidence"); ax[0].set_ylabel("cells"); ax[0].legend()
ax[1].plot(cov, acc_t, marker=".", color="#54a24b"); ax[1].set_xlabel("share of cells answered (%)"); ax[1].set_ylabel("accuracy on those cells (%)"); ax[1].invert_xaxis()
i90 = next((i for i, a in enumerate(acc_t) if a >= 95), None)
rep.fig(fig, "confidence_and_abstain", f"Wrong answers have mean confidence {conf[~ok].mean()*100:.0f}% against {conf[ok].mean()*100:.0f}% for right ones. " + (f"Answering only cells with confidence of at least {th[i90]:.2f} covers {cov[i90]:.0f}% of cells at {acc_t[i90]:.1f}% accuracy." if i90 is not None else f"Even at the strictest threshold tried the accuracy tops out at {np.nanmax(acc_t):.1f}%, short of 95%."), "12. Calibration")

# %% [markdown]
# ## 6. Subgroups: where is it good and where is it weak?

# %%
de["ok"] = ok; de["pred"] = pred
g1 = de.groupby("wilderness").ok.agg(["size", "sum"]); l1, h1 = wilson(g1["sum"], g1["size"])
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4))
ax[0].bar([WILD_NAMES[i - 1] for i in g1.index], g1["sum"] / g1["size"] * 100, yerr=[(g1["sum"] / g1["size"] - l1) * 100, (h1 - g1["sum"] / g1["size"]) * 100], capsize=4, color="#5c7c8a"); ax[0].axhline(ok.mean() * 100, ls="--", c="k"); ax[0].set_ylabel("accuracy (%)"); ax[0].set_title("By wilderness area"); plt.setp(ax[0].get_xticklabels(), rotation=15)
for i, (k_, n_) in enumerate(zip(g1.index, g1["size"])): ax[0].text(i, 2, f"n={n_:,}", ha="center", color="w", fontsize=8)
de["elev_band"] = pd.qcut(de.Elevation, 5, duplicates="drop"); g2 = de.groupby("elev_band", observed=True).ok.agg(["size", "sum"]); l2, h2 = wilson(g2["sum"], g2["size"])
ax[1].bar([f"{int(i.left)}-{int(i.right)}" for i in g2.index], g2["sum"] / g2["size"] * 100, yerr=[(g2["sum"] / g2["size"] - l2) * 100, (h2 - g2["sum"] / g2["size"]) * 100], capsize=4, color="#8a7c5c"); ax[1].axhline(ok.mean() * 100, ls="--", c="k"); ax[1].set_title("By elevation band (m), equal-sized groups"); plt.setp(ax[1].get_xticklabels(), rotation=20)
wa_acc = g1["sum"] / g1["size"] * 100; ea = g2["sum"] / g2["size"] * 100
rep.fig(fig, "subgroup_area_elevation", f"By area, accuracy runs from {wa_acc.min():.1f}% ({WILD_NAMES[int(wa_acc.idxmin())-1]}) to {wa_acc.max():.1f}% ({WILD_NAMES[int(wa_acc.idxmax())-1]}). By elevation band it runs from {ea.min():.1f}% to {ea.max():.1f}%, the weakest band being {ea.idxmin().left:.0f} to {ea.idxmin().right:.0f} m. Whiskers are 95% ranges. Overall is the dashed line.", "13. Subgroups")

# %%
bacc = de.groupby("block").ok.agg(["size", "mean"]); big = bacc[bacc["size"] >= 30]
cr = pd.crosstab(de.y, de.wilderness, values=de.ok, aggfunc="mean") * 100; cr.index = [CLASSES[i] for i in cr.index]; cr.columns = [WILD_NAMES[i - 1] for i in cr.columns]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); ax[0].hist(big["mean"] * 100, bins=15, color="#4c78a8"); ax[0].set_xlabel("accuracy inside one exam block (%), blocks with 30+ cells"); ax[0].set_ylabel("blocks")
sns.heatmap(cr, annot=True, fmt=".0f", cmap="RdYlGn", vmin=0, vmax=100, ax=ax[1], cbar=False, annot_kws={"size": 8}); ax[1].set_title("Recall (%) by true type and area"); plt.setp(ax[1].get_xticklabels(), rotation=15); ax[1].tick_params(axis="y", labelsize=8)
rep.fig(fig, "subgroup_blocks_types", f"Across {len(big)} exam blocks with 30+ cells, accuracy runs from {big['mean'].min()*100:.0f}% to {big['mean'].max()*100:.0f}% (median {big['mean'].median()*100:.0f}%). {int((big['mean'] < .5).sum())} blocks are under 50%. Right: where a type exists in an area, recall is shown, empty where it does not appear.", "13. Subgroups")
worst = bacc[bacc["size"] >= 30].sort_values("mean").head(5).assign(mean=lambda t: (t["mean"] * 100).round(1)).rename(columns={"size": "cells", "mean": "accuracy %"}); worst

# %% [markdown]
# ## 7. Mistake analysis: Spruce/Fir against Lodgepole Pine, and the confident misses
# **Why:** notebook 02 found that one pair holds most of the mistakes. I check where in the terrain the pair gets mixed up.

# %%
a_, b_ = pairs.index[0]; mask = np.isin(ye, [a_, b_])
wr = de[mask]; fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k, (q, nm) in enumerate([(a_, CLASSES[a_]), (b_, CLASSES[b_])]):
    ax[k].hist([wr.Elevation[(wr.y == q) & wr.ok], wr.Elevation[(wr.y == q) & ~wr.ok]], bins=25, stacked=True, color=["#4c78a8", "#e45756"], label=["right", "wrong"]); ax[k].set_title(f"True {nm}"); ax[k].set_xlabel("elevation (m)"); ax[k].legend(fontsize=8)
ax[2].scatter(wr.Elevation[wr.ok], wr.Horizontal_Distance_To_Hydrology[wr.ok], s=3, c="#4c78a8", alpha=.3, label="right"); ax[2].scatter(wr.Elevation[~wr.ok], wr.Horizontal_Distance_To_Hydrology[~wr.ok], s=5, c="#e45756", alpha=.7, label="wrong"); ax[2].set_xlabel("elevation (m)"); ax[2].set_ylabel("distance to water (m)"); ax[2].legend(markerscale=3, fontsize=8)
wl = wr[~wr.ok]
rep.fig(fig, "pair_mistakes_by_elevation", f"Among the {len(wr):,} exam cells that are truly {CLASSES[a_]} or {CLASSES[b_]}, {len(wl):,} ({len(wl)/len(wr)*100:.1f}%) are wrong. The wrong ones have median elevation {wl.Elevation.median():,.0f} m against {wr.Elevation[wr.ok].median():,.0f} m for the right ones.", "14. Mistake analysis")

# %%
srt = np.sort(P, 1); margin = srt[:, -1] - srt[:, -2]
de["margin"] = margin; de["wb"] = pd.qcut(de.Horizontal_Distance_To_Hydrology.rank(method="first"), 5, labels=["nearest", "near", "middle", "far", "farthest"]); de["slope_band"] = pd.qcut(de.Slope.rank(method="first"), 5, labels=["flattest", "flat", "middle", "steep", "steepest"])
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist([margin[ok], margin[~ok]], bins=20, stacked=True, color=["#4c78a8", "#e45756"], label=["right", "wrong"]); ax[0].set_xlabel("margin: top chance minus second chance"); ax[0].legend()
for a2, col, nm in [(ax[1], "wb", "distance to water"), (ax[2], "slope_band", "slope")]:
    t = (1 - de.groupby(col, observed=True).ok.mean()) * 100; a2.bar(t.index.astype(str), t.values, color="#b279a2"); a2.set_ylabel("error rate (%)"); a2.set_xlabel(nm + " (equal-sized bands)"); a2.axhline((1 - ok.mean()) * 100, ls="--", c="k")
tw, ts = (1 - de.groupby("wb", observed=True).ok.mean()) * 100, (1 - de.groupby("slope_band", observed=True).ok.mean()) * 100
rep.fig(fig, "error_by_margin_water_slope", f"{(margin < .2).mean()*100:.1f}% of exam cells have a margin under 0.2, and they hold {(~ok & (margin < .2)).sum()/max((~ok).sum(),1)*100:.0f}% of all mistakes. Error rate by water band runs {tw.min():.1f}% to {tw.max():.1f}% (highest: {tw.idxmax()}), by slope band {ts.min():.1f}% to {ts.max():.1f}% (highest: {ts.idxmax()}).", "14. Mistake analysis")

# %%
cw = de[~ok].assign(confidence=conf[~ok].round(3), true=lambda t: t.y.map(dict(enumerate(CLASSES))), said=lambda t: t.pred.map(dict(enumerate(CLASSES)))).sort_values("confidence", ascending=False)
cw[["true", "said", "confidence", "Elevation", "Slope", "Horizontal_Distance_To_Hydrology", "wilderness", "soil"]].head(8)

# %% [markdown]
# **Note 3.2.** The table lists the most confident wrong answers, to read as examples. A pattern worth checking is whether the same block or soil type shows up in several rows.
#
# ## 8. What does the model lean on? Two methods
# **Permutation importance** shuffles a column on exam cells and measures the drop in accuracy (a sample of exam cells for speed). **SHAP** asks the model how much each column pushed each answer, using TreeSHAP built into LightGBM. If both methods name the same columns the story is more believable.

# %%
fm = models["Final LightGBM"]; ni = min(len(exi), 3000 if not SMOKE else 800); si = np.random.RandomState(SEED).choice(len(exi), ni, replace=False)
Xs, ys_ = Xe_all.iloc[si][feats].reset_index(drop=True), ye[si]
base_acc = accuracy_score(ys_, fm.predict(Xs)); rr = np.random.RandomState(SEED)
def perm_drop(cols, reps=3):
    d = []
    for _ in range(reps):
        Z = Xs.copy(); p = rr.permutation(len(Z)); Z[cols] = Z[cols].values[p]; d.append(base_acc - accuracy_score(ys_, fm.predict(Z)))
    return np.mean(d) * 100, np.std(d) * 100
with stage("permutation", 900 if not SMOKE else 300):
    pi = pd.DataFrame({c: perm_drop([c], 3 if not SMOKE else 2) for c in feats}, index=["drop", "sd"]).T.sort_values("drop")
    pg = pd.DataFrame({g: perm_drop([c for c in cs if c in feats]) for g, cs in GROUPS.items()}, index=["drop", "sd"]).T.sort_values("drop")
top = pi.tail(15)
fig, ax = plt.subplots(figsize=(8, 5.2)); ax.barh(top.index, top["drop"], xerr=top.sd, color="#4c78a8", capsize=2); ax.set_xlabel("accuracy lost when this column is shuffled (points)")
rep.fig(fig, "permutation_single", f"Shuffling '{pi.index[-1]}' costs {pi['drop'].iloc[-1]:.1f} accuracy points, then '{pi.index[-2]}' {pi['drop'].iloc[-2]:.1f}. {int((pi['drop'] > .5).sum())} of {len(pi)} columns cost more than half a point. A column can cost little alone when another column repeats its message.", "15. What the model leans on")
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(pg.index, pg["drop"], xerr=pg.sd, color="#f58518", capsize=3); ax.set_xlabel("accuracy lost when the whole group is shuffled (points)")
rep.fig(fig, "permutation_grouped", f"Shuffling a whole group at once: '{pg.index[-1]}' costs {pg['drop'].iloc[-1]:.1f} points and '{pg.index[0]}' {pg['drop'].iloc[0]:.1f}. Groups reveal columns that cover for each other, which single-column shuffles understate.", "15. What the model leans on")
rep.result("top permutation column", pi.index[-1]); rep.result("top permutation group", pg.index[-1])

# %%
ns = min(N_SHAP, len(Xs) if SMOKE else len(exi)); sj = np.random.RandomState(SEED + 1).choice(len(exi), ns, replace=False)
Xsh = Xe_all.iloc[sj][feats].reset_index(drop=True)
with stage("shap", 900 if not SMOKE else 300):
    contrib = fm.predict(Xsh, pred_contrib=True).reshape(ns, 7, len(feats) + 1)
raw_score = fm.predict(Xsh, raw_score=True); check = float(np.abs(contrib.sum(2) - raw_score).max())
assert check < 1e-4, f"SHAP values must add up to the model's own scores, off by {check}"
sv = contrib[:, :, :len(feats)]
mean_abs = np.abs(sv).mean(0)                       # (type, column)
glob = pd.Series(mean_abs.sum(0), index=feats).sort_values()
tp = glob.tail(12).index
fig, ax = plt.subplots(figsize=(9, 5)); left = np.zeros(len(tp))
for k in range(7): v = pd.Series(mean_abs[k], index=feats)[tp].values; ax.barh(tp, v, left=left, color=COLORS[k], label=CLASSES[k]); left += v
ax.set_xlabel("mean absolute SHAP value, summed over the 7 types"); ax.legend(fontsize=7, loc="lower right")
rep.fig(fig, "shap_global", f"Over {ns:,} exam cells the biggest SHAP column is '{glob.index[-1]}' ({glob.iloc[-1]:.2f}), then '{glob.index[-2]}' ({glob.iloc[-2]:.2f}). SHAP values add up to the model's own scores (largest mismatch {check:.1e}). Colours show which types each column pushes on.", "15. What the model leans on")

# %%
import shap
kw = int(np.argmin(rec)) if (ye == int(np.argmin(rec))).sum() > 0 else 6
plt.figure(figsize=(8.5, 5.2)); shap.summary_plot(sv[:, kw, :], Xsh, show=False, max_display=12, plot_size=None); fig = plt.gcf(); plt.title(f"SHAP for the type with the lowest recall: {CLASSES[kw]}")
top_kw = pd.Series(np.abs(sv[:, kw, :]).mean(0), index=feats).sort_values(ascending=False)
rep.fig(fig, "shap_weakest_type", f"For {CLASSES[kw]} (recall {rec[kw]*100:.0f}% on the exam) the strongest push comes from '{top_kw.index[0]}' ({top_kw.iloc[0]:.2f}), then '{top_kw.index[1]}' ({top_kw.iloc[1]:.2f}). Each dot is a cell; right means the column raised the score for this type.", "15. What the model leans on")

# %%
k0 = 0; col = "Elevation"; j = feats.index(col)
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); 
for a2, k in zip(ax, [0, 1]): sc_ = a2.scatter(Xsh[col], sv[:, k, j], c=Xsh["Horizontal_Distance_To_Roadways"], s=4, cmap="viridis"); a2.set_xlabel("elevation (m)"); a2.set_ylabel(f"SHAP for {CLASSES[k]}"); a2.axhline(0, c="k", lw=.7)
plt.colorbar(sc_, ax=ax, label="distance to roads (m)")
cross = [np.sign(sv[:, k, j]) for k in (0, 1)]
rep.fig(fig, "shap_dependence_elevation", f"Elevation pushes {CLASSES[0]} up for {(sv[:, 0, j] > 0).mean()*100:.0f}% of cells and pushes {CLASSES[1]} up for {(sv[:, 1, j] > 0).mean()*100:.0f}%. The push for {CLASSES[0]} ranges {sv[:, 0, j].min():.1f} to {sv[:, 0, j].max():.1f} and changes sign near {Xsh[col][np.argsort(np.abs(sv[:, 0, j]))[:max(3, ns // 100)]].median():,.0f} m. Colour is distance to roads, so spread at one height shows interaction.", "15. What the model leans on")

# %%
perm_rank = pi["drop"].rank(); shap_rank = glob.rank(); common = [c for c in feats if c in pi.index and c in glob.index]
rho = pd.Series(perm_rank[common]).corr(pd.Series(shap_rank[common]), method="spearman")
fig, ax = plt.subplots(figsize=(6.4, 5.4)); ax.scatter(shap_rank[common], perm_rank[common], s=22, c="#4c78a8")
# the five strongest columns sit on top of each other, so their names are stacked in a column to the right with thin lines
for i_, c in enumerate(glob.tail(5).sort_values(ascending=False).index): ax.annotate(c.replace("Horizontal_Distance_To_", "H_").replace("Vertical_Distance_To_", "V_"), (shap_rank[c], perm_rank[c]), fontsize=7, xytext=(float(shap_rank[common].max()) + 4, float(perm_rank[common].max()) + 2 - 3.5 * i_), textcoords="data", ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=.5, color="#888"))
ax.set_xlim(right=float(shap_rank[common].max()) + 20); ax.set_ylim(top=float(perm_rank[common].max()) + 5)
ax.set_xlabel("rank by SHAP (high = strong)"); ax.set_ylabel("rank by permutation importance (high = strong)")
t5s, t5p = set(glob.tail(5).index), set(pi.tail(5).index)
rep.fig(fig, "two_methods_agree", f"The two methods have rank correlation {rho:.2f} across {len(common)} columns. Their top-5 lists share {len(t5s & t5p)} columns ({', '.join(sorted(t5s & t5p)) or 'none'}). A column can rank high in SHAP and low here when it has a repeating twin.", "15. What the model leans on")
rep.result("permutation vs SHAP rank correlation", round(float(rho), 3))

# %% [markdown]
# ## 9. What does the model do as a column moves? Partial dependence

# %%
pdn = min(len(Xs), 1500 if not SMOKE else 400); Xp = Xs.iloc[:pdn].copy()
grid = np.linspace(Xe_all.Elevation.quantile(.02), Xe_all.Elevation.quantile(.98), 25)
curves = np.zeros((len(grid), 7))
for i, g in enumerate(grid):
    Z = Xp.copy(); Z["Elevation"] = g
    if "Elev_minus_WaterV" in feats:
        Z["Elev_minus_WaterV"] = g - Z.Vertical_Distance_To_Hydrology; Z["Elev_minus_WaterH_x02"] = g - .2 * Z.Horizontal_Distance_To_Hydrology
    curves[i] = fm.predict_proba(Z[feats]).mean(0)
fig, ax = plt.subplots(figsize=(9.5, 4.4))
for k in range(7): ax.plot(grid, curves[:, k] * 100, color=COLORS[k], label=CLASSES[k], lw=2)
ax.set_xlabel("elevation set to this value for every cell (m)"); ax.set_ylabel("average chance given (%)"); ax.legend(fontsize=7, ncol=1, loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
top = [CLASSES[int(k)] for k in curves.argmax(1)]
dom = [c for i, c in enumerate(top) if i == 0 or c != top[i - 1]]
rep.fig(fig, "pdp_elevation", f"Moving elevation from {grid[0]:,.0f} to {grid[-1]:,.0f} m gives this order of top answers: {', '.join(dom)}. At the middle value the strongest type gets {curves[len(grid)//2].max()*100:.0f}% of the average chance. Derived columns that include elevation are moved with it.", "16. Partial dependence")

# %%
g1d = np.linspace(Xe_all.Elevation.quantile(.05), Xe_all.Elevation.quantile(.95), 14); g2d = np.linspace(0, Xe_all.Horizontal_Distance_To_Hydrology.quantile(.95), 14)
Xq = Xp.iloc[:min(len(Xp), 300)]; kk = int(np.argmax(curves[len(grid) // 2])); H = np.zeros((14, 14))
for i, e_ in enumerate(g1d):
    for j_, w_ in enumerate(g2d):
        Z = Xq.copy(); Z["Elevation"] = e_; Z["Horizontal_Distance_To_Hydrology"] = w_
        if "Elev_minus_WaterV" in feats:
            Z["Elev_minus_WaterV"] = e_ - Z.Vertical_Distance_To_Hydrology; Z["Elev_minus_WaterH_x02"] = e_ - .2 * w_
            Z["Dist_Water_Straight"] = np.sqrt(w_**2 + Z.Vertical_Distance_To_Hydrology**2); Z["Water_plus_Fire"] = w_ + Z.Horizontal_Distance_To_Fire_Points; Z["Water_minus_Fire"] = w_ - Z.Horizontal_Distance_To_Fire_Points
        H[i, j_] = fm.predict_proba(Z[feats])[:, kk].mean() * 100
fig, ax = plt.subplots(figsize=(7.5, 5.2)); im = ax.imshow(H, origin="lower", aspect="auto", cmap="magma", extent=[g2d[0], g2d[-1], g1d[0], g1d[-1]]); plt.colorbar(im, label=f"average chance of {CLASSES[kk]} (%)")
ax.set_xlabel("horizontal distance to water (m)"); ax.set_ylabel("elevation (m)")
rep.fig(fig, "pdp_elevation_by_water", f"Average chance of {CLASSES[kk]} across a grid of elevation and distance to water: from {H.min():.0f}% to {H.max():.0f}%. Moving along the water axis at fixed elevation changes it by up to {float((H.max(1) - H.min(1)).max()):.0f} points.", "16. Partial dependence")

# %% [markdown]
# ## 10. Limits
# * The blocks are my stand-in for map areas. Real map coordinates would give a tighter test. Exam blocks are similar in kind to development blocks, so the exam is optimistic about travelling to a different forest altogether.
# * This is one forest in Colorado. The file says nothing about other forests.
# * The soil and wilderness flags describe the place, so the model partly learns "where am I". That is fine for filling gaps inside this forest and risky anywhere else.
#
# The numbers for the README come from `reports/results.json`, written by the cells above.

# %%
print("figures:", rep.count()); print(json.dumps({k: v for k, v in rep.res.items() if k.startswith("EXAM")}, indent=1))
