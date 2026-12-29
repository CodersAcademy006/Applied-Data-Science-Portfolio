# %% [markdown]
# # Part 3: the sealed exam, then the real table
#
# The exam uses the regions no earlier step touched, fresh random numbers, one honest world never used in training (**WX**, closed places)
# and one kind of tampering never used in training (**careful**). The alarm level comes from the practice folds only and is not moved.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from reportkit import Report
from lib import *
from evalkit import *
rep = Report(PROJ)
S = "5. Sealed exam"
d = load(); W = Worlds(d)
dev = pd.read_parquet(PROJ / "data" / "examples_dev.parquet")
exam_regions = sorted(d.g[d.exam].unique())
t0 = time.time()
ex = region_examples(W, np.random.default_rng(20), ["W0", "W1", "W2", "W3", "WX"], ["stuff", "switch", "round", "careful"], 100, exam_regions)
print(f"{time.time() - t0:.0f}s", ex.shape)
y = ex.tampered.values
NAME = rep.res["chosen model"]
MK = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
      "random forest": None, "boosted trees": lambda: lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=.03, min_child_samples=40, n_jobs=1, verbose=-1, random_state=0)}
if MK[NAME] is None:
    from sklearn.ensemble import RandomForestClassifier
    MK[NAME] = lambda: RandomForestClassifier(150, min_samples_leaf=5, n_jobs=1, random_state=0)
p_dev = np.zeros(len(dev))
for tr, te in GroupKFold(3).split(dev, dev.tampered, dev.region):
    p_dev[te] = MK[NAME]().fit(dev[FEATURES].iloc[tr], dev.tampered.iloc[tr]).predict_proba(dev[FEATURES].iloc[te])[:, 1]
T = threshold(dev.tampered, p_dev)
model = MK[NAME]().fit(dev[FEATURES], dev.tampered)
p = model.predict_proba(ex[FEATURES])[:, 1]
single_thr = {k: threshold(dev.tampered, dev[k]) for k in NAMES}
best = max(NAMES, key=lambda k: det_at(dev.tampered, dev[k]))
flag = {f"{NAME} (all checks)": p > T, f"best single check: {DETECTORS[best][0]}": (ex[best] > single_thr[best]).values,
        "any textbook rule": fires(ex).any(axis=1).values}
familiar = (ex.world != "WX").values & (ex.kind != "careful").values

# %%
rows = [(k, float(f[y == 0].mean()), float(f[y == 1].mean()), float(f[familiar & (y == 1)].mean()), float(f[(ex.world == "WX").values & (y == 0)].mean()), float(f[(ex.kind == "careful").values].mean())) for k, f in flag.items()]
res = pd.DataFrame(rows, columns=["approach", "false alarm", "detection", "detection, familiar cases", "false alarm, unseen world", "detection, unseen tampering"]).set_index("approach")
res.T.round(3)

# %%
# bootstrap over whole regions, because rows from the same region are related
rs = np.random.default_rng(0)
idx_by_region = [np.flatnonzero(ex.region.values == g) for g in exam_regions]
boot = []
for _ in range(500):
    i = np.concatenate([idx_by_region[j] for j in rs.integers(0, len(idx_by_region), len(idx_by_region))])
    m = list(flag.values())[0][i]
    boot.append((m[y[i] == 1].mean(), m[y[i] == 0].mean(), roc_auc_score(y[i], p[i])))
boot = np.array(boot); lo, hi = np.quantile(boot, [.025, .975], axis=0)
for k_, i in (("detection", 0), ("false alarm", 1), ("AUC", 2)):
    rep.result(f"exam {k_} low", float(lo[i])); rep.result(f"exam {k_} high", float(hi[i]))
first = res.iloc[0]
rep.result("exam detection", float(first.detection)); rep.result("exam false alarm", float(first["false alarm"])); rep.result("exam AUC", float(roc_auc_score(y, p)))
rep.result("exam false alarm in unseen world", float(first["false alarm, unseen world"])); rep.result("exam detection of unseen tampering", float(first["detection, unseen tampering"]))
rep.result("exam any rule false alarm", float(res["false alarm"].iloc[2])); rep.result("exam best single detection", float(res.detection.iloc[1]))
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, v, i, title in zip(axs, boot.T, [0, 1, 2], ["detection rate", "false alarm rate", "AUC"]):
    ax.hist(v, bins=30, color="#3f6274"); ax.set_title(title); ax.axvline(lo[i], color="#c0504d", ls="--"); ax.axvline(hi[i], color="#c0504d", ls="--")
rep.fig(fig, "exam_bootstrap", f"Exam scores with 95% ranges from 500 resamples of whole regions: detection {first.detection:.0%} ({lo[0]:.0%} to {hi[0]:.0%}), false alarms {first['false alarm']:.1%} ({lo[1]:.1%} to {hi[1]:.1%}), AUC {roc_auc_score(y, p):.3f} ({lo[2]:.3f} to {hi[2]:.3f}).", S)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
cols = ["false alarm", "detection", "false alarm, unseen world", "detection, unseen tampering"]
x = np.arange(len(cols))
for i, (n, r) in enumerate(res[cols].iterrows()):
    ax.bar(x + (i - 1) * .27, r.values * 100, .27, label=n, color=["#3f6274", "#c9a45c", "#c0504d"][i])
ax.set_xticks(x); ax.set_xticklabels(cols, fontsize=8); ax.set_ylabel("%"); ax.legend(fontsize=7)
rep.fig(fig, "exam_scoreboard", f"On the sealed regions the combined model flags {first['false alarm']:.1%} of honest and {first.detection:.0%} of tampered regions; 'any textbook rule' flags {res['false alarm'].iloc[2]:.0%} and {res.detection.iloc[2]:.0%}. In the unseen honest world the combined model's false alarms are {first['false alarm, unseen world']:.0%}.", S)

# %%
bins = np.linspace(0, 1, 11); b = np.clip(np.digitize(p, bins) - 1, 0, 9)
cal = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").mean()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot([0, 1], [0, 1], color="grey", ls=":"); axs[0].plot(cal.p, cal.y, marker="o", color="#3f6274"); axs[0].set_xlabel("model score"); axs[0].set_ylabel("share really tampered")
axs[1].hist([p[y == 0], p[y == 1]], bins=bins, label=["honest", "tampered"], color=["#9db4c0", "#c0504d"]); axs[1].axvline(T, color="black", ls="--"); axs[1].legend(fontsize=8); axs[1].set_xlabel("model score (dashed: alarm level)")
ece = float(np.average(np.abs(cal.p - cal.y), weights=np.bincount(b, minlength=10)[cal.index]))
rep.result("exam calibration error", ece)
rep.fig(fig, "calibration", f"Scores are off from the true tampered share by {ece:.1%} points on average (weighted). This holds only for simulated data where half of regions are tampered; real elections have no such known mix.", S)

# %%
def bars(key, order, name, label, text):
    out = []
    for v in order:
        m = (ex[key] == v).values if not isinstance(v, tuple) else v[1]
        out.append((str(v if not isinstance(v, tuple) else v[0]), (p[m & (y == 0)] > T).mean() if (m & (y == 0)).any() else np.nan, (p[m & (y == 1)] > T).mean() if (m & (y == 1)).any() else np.nan))
    t = pd.DataFrame(out, columns=[label, "false alarm", "detection"]).set_index(label)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(t))
    if t["false alarm"].notna().any(): ax.bar(x - .2, t["false alarm"] * 100, .4, color="#c0504d", label="false alarm")
    ax.bar(x + .2, t.detection.fillna(0) * 100, .4, color="#3f6274", label="detection")
    ax.set_xticks(x); ax.set_xticklabels(t.index, fontsize=8); ax.set_ylabel("%"); ax.legend(fontsize=8); ax.set_xlabel(label)
    rep.fig(fig, name, text(t), S)
    return t
bars("world", ["W0", "W1", "W2", "W3", "WX"], "by_world", "honest world", lambda t: f"False alarms by world run from {t['false alarm'].min():.1%} ({t['false alarm'].idxmin()}) to {t['false alarm'].max():.1%} ({t['false alarm'].idxmax()}); detection from {t.detection.min():.0%} to {t.detection.max():.0%}.")
t = pd.Series({k: (p[(ex.kind == k).values] > T).mean() for k in ["stuff", "switch", "round", "careful"]})
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.bar(t.index, t * 100, color=["#3f6274"] * 3 + ["#c0504d"]); ax.set_ylabel("% of tampered regions flagged")
for i, v in enumerate(t): ax.text(i, v * 100, f"{v:.0%}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "by_tamper_kind", f"Detection by type: {', '.join(f'{k} {v:.0%}' for k, v in t.items())}. 'careful' (red) was never in training.", S)
q = pd.qcut(ex.stations, 4, labels=False, duplicates="drop")
bars("region", [(f"{int(ex.stations[q == i].min())}-{int(ex.stations[q == i].max())}", (q == i).values) for i in range(4)], "by_region_size", "stations in region", lambda t: f"Detection is {', '.join(f'{v:.0%}' for v in t.detection)} from the smallest quarter of regions to the largest ({'a steady rise' if t.detection.is_monotonic_increasing else 'no steady trend'}), with false alarms {t['false alarm'].iloc[0]:.1%} and {t['false alarm'].iloc[-1]:.1%}.")
q = pd.qcut(ex["size"], 4, labels=False, duplicates="drop")
bars("region", [(f"{int(ex['size'][q == i].min())}-{int(ex['size'][q == i].max())}", (q == i).values) for i in range(4)], "by_station_size", "median voters per station", lambda t: f"Where stations are small (first group) detection is {t.detection.iloc[0]:.0%} and false alarms {t['false alarm'].iloc[0]:.1%}; where they are large, {t.detection.iloc[-1]:.0%} and {t['false alarm'].iloc[-1]:.1%}.")
edges = [.05, .1, .2, .3, .4, .5]
bars("frac", [(f"{int(a*100)}-{int(b_*100)}%", ((ex.frac > a) & (ex.frac <= b_)).values) for a, b_ in zip(edges[:-1], edges[1:])], "by_fraction", "stations tampered", lambda t: f"The model catches {t.detection.iloc[0]:.0%} of regions with 5 to 10% of stations tampered and {t.detection.iloc[-1]:.0%} with 40 to 50%. Light tampering mostly passes.")

# %% [markdown]
# ## What the model leans on: two methods
# **Shuffle test**: scramble one input and see how much AUC drops. **Contributions**: how much each input pushed each score
# (tree contributions for boosted trees, coefficient times value for logistic regression).

# %%
S = "6. Reading the model"
pi = permutation_importance(model, ex[FEATURES], y, scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=1)
imp = pd.Series(pi.importances_mean, FEATURES).sort_values(ascending=False)
lab = lambda k: DETECTORS.get(k, (k,))[0]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh([lab(k) for k in imp.index], imp.values, color="#3f6274", xerr=pd.Series(pi.importances_std, FEATURES)[imp.index]); ax.invert_yaxis(); ax.set_xlabel("AUC lost when shuffled")
rep.fig(fig, "shuffle_importance", f"Shuffling {lab(imp.index[0])} costs {imp.iloc[0]:.3f} AUC and {lab(imp.index[1])} {imp.iloc[1]:.3f}; {int((imp < .005).sum())} inputs cost less than 0.005.", S)
sub = ex[FEATURES].sample(2000, random_state=0)
if NAME == "boosted trees":
    c = model.booster_.predict(sub, pred_contrib=True)[:, :-1]
elif NAME == "logistic regression":
    c = model[0].transform(sub) * model[1].coef_[0]
else:
    import shap
    c = shap.TreeExplainer(model).shap_values(sub)
    c = c[1] if isinstance(c, list) else c[..., 1]
con = pd.Series(np.abs(c).mean(0), FEATURES).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh([lab(k) for k in con.index], con.values, color="#6f8f9f"); ax.invert_yaxis(); ax.set_xlabel("average size of push on the score (2,000 exam rows)")
agree = float(con.rank().corr(imp.rank()))
rep.fig(fig, "contributions", f"Contributions put {lab(con.index[0])} first. Rank agreement between the two methods is {agree:.2f} (1 would be identical order).", S)
rep.result("top input by shuffle test", lab(imp.index[0])); rep.result("importance rank agreement", agree)
fig, axs = plt.subplots(2, 2, figsize=(10, 6))
for ax, k in zip(axs.ravel(), con.index[:4]):
    j = FEATURES.index(k); ax.scatter(sub[k], c[:, j], s=4, alpha=.4, color="#3f6274"); ax.set_xlabel(lab(k), fontsize=8); ax.set_ylabel("push on score"); ax.axhline(0, color="grey", lw=.8)
def thirds(k):
    v = pd.Series(c[:, FEATURES.index(k)]).groupby(pd.qcut(sub[k].rank(method="first").values, 3, labels=False)).mean()
    return " / ".join(f"{x:+.2f}" for x in v)
rep.fig(fig, "contribution_shapes", "Average push in the lowest / middle / highest third of each of the four strongest inputs: " + "; ".join(f"{lab(k)}: {thirds(k)}" for k in con.index[:4]) + ". The dots show the shapes are far from straight lines.", S)

# %% [markdown]
# ## The real table
# The same model reads the real regions. This says how unlike the honest simulations a region looks. It cannot say why.
# Regions are shown without names, and the study does not list them.

# %%
S = "7. The real table"
real = pd.read_parquet(PROJ / "data" / "real_reg.parquet")
G = d.g.max() + 1
real["stations"] = np.bincount(d.g, minlength=G); real["size"] = d.groupby("g").registered_voters.median().values
p_real = model.predict_proba(real[FEATURES])[:, 1]
honest = {w: model.predict_proba(ex[FEATURES][(y == 0) & (ex.world == w).values])[:, 1] for w in ["W0", "W1", "W2", "W3", "WX"]}
fig, ax = plt.subplots(figsize=(9, 4))
bins = np.linspace(0, 1, 26)
ax.hist(np.concatenate(list(honest.values())), bins=bins, density=True, alpha=.6, color="#9db4c0", label="honest simulated regions (exam)")
ax.hist(p_real, bins=bins, density=True, alpha=.6, color="#c0504d", label="real regions"); ax.axvline(T, color="black", ls="--"); ax.legend(fontsize=8); ax.set_xlabel("model score (dashed: alarm level)"); ax.set_ylabel("density")
rep.fig(fig, "real_scores", f"{(p_real > T).sum()} of {len(p_real)} real regions score above the alarm level, against {np.mean(np.concatenate(list(honest.values())) > T):.1%} of honest simulated ones. These regions look unlike the simulations; the score cannot say why.", S)
rep.result("real regions above alarm level", int((p_real > T).sum()))

# %%
cal = {w: float((p_real > np.quantile(v, .95)).sum()) for w, v in honest.items()}
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.barh([f"{w}: {Worlds.LABELS[w]}" for w in cal], list(cal.values()), color="#3f6274"); ax.invert_yaxis(); ax.tick_params(axis="y", labelsize=8); ax.set_xlabel("real regions above the 95th percentile of this world")
for i, v in enumerate(cal.values()): ax.text(v, i, f" {v:.0f}", va="center", fontsize=8)
rep.fig(fig, "real_by_assumption", f"The count of unusual real regions depends on which honest world is assumed: from {min(cal.values()):.0f} to {max(cal.values()):.0f} of {len(p_real)}. Quote it together with the assumption.", S)
rep.result("real unusual regions, lowest over worlds", int(min(cal.values()))); rep.result("real unusual regions, highest over worlds", int(max(cal.values())))

# %%
order = np.argsort(p_real)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.scatter(range(len(p_real)), p_real[order], s=np.sqrt(real.stations.values[order]) * 2, c=np.where(d.groupby("g").exam.first().values[order], "#c0504d", "#3f6274")); ax.axhline(T, color="black", ls="--"); ax.set_xlabel("real regions sorted by score, names hidden (red: exam regions)"); ax.set_ylabel("model score")
rep.fig(fig, "real_sorted", f"Scores of real regions cover the range from {p_real.min():.2f} to {p_real.max():.2f}, with a median of {np.median(p_real):.2f}. A score says how unlike the simulations a region looks and gives no cause.", S)

# %%
ft = fires(real)
nf = ft.sum(axis=1)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.scatter(nf + np.random.default_rng(0).uniform(-.15, .15, len(nf)), p_real, s=14, color="#3f6274"); ax.axhline(T, color="black", ls="--"); ax.set_xlabel("number of textbook rules firing on the real region"); ax.set_ylabel("model score")
rep.fig(fig, "flags_vs_model", f"{(nf >= 1).sum()} of {len(nf)} real regions fire at least one textbook rule, and only {((nf >= 1) & (p_real > T)).sum()} of those are also above the model's alarm level.", S)
rep.result("real regions with any textbook flag", int((nf >= 1).sum()))
