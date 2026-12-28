# %% [markdown]
# # Mexico COVID-19, part 2: baselines, a fair way to test, and five experiments
#
# **The job.** Build risk models for 14-day death, test them the way they would be used (train on the past, score the future), and measure what each of the two filters (the door and the clock) does to the scores.
#
# **Rules for this notebook.** Only development rows (symptoms started before 11 May 2020). Train and test sets are cut by **first-symptom date**: train up to a date, test on the next window. Only people who can be labelled for 14 days are used to train and to score (the others have weight 0); scores are weighted with the clock-fix weights from notebook 1.
#
# **Plain-word glossary.** **Brier skill** = how much better the predicted risks are than always guessing the average risk (0 = no better, 1 = perfect; it punishes confident wrong predictions). **AUC** = chance that a random person who died got a higher risk than a random person who did not. **Calibration** = do 10 predicted deaths in 100 similar people really turn into about 10? **Slope** = 1 when the spread of predictions is right, under 1 when the model is too confident.
#
# **Feature sets (kept the same through the study).** *People*: age, sex, pregnancy and ten illness flags. *Door*: People plus pneumonia, kept in hospital and days to the clinic. *Queue*: Door plus clinic type (sentinel or not), institution sector, state and the test result, i.e. the columns that describe how the person got into the file.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, rate_ci, wrate, auc, score, top_capture, calib_line, calib_slope, Results
from data import load_raw, prepare, split, censor_curves, y14, time_folds, PEOPLE, DOOR, QUEUE, H
from sklearn.model_selection import KFold
from models import Logit, GBM, points_score
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep); t0 = time.time()
plt.rcParams["figure.constrained_layout.use"] = True
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
dev, exam = split(prepare(load_raw())); dev = dev.reset_index(drop=True)
Gs = censor_curves(dev); dev["y"], dev["w"] = y14(dev, Gs)
AGEL = ["0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
dev["ageb"] = pd.cut(dev.EDAD, [-1, 17, 29, 39, 49, 59, 69, 79, 130], labels=AGEL)
FOLDS = time_folds(dev); FN = ["fold 1\n(test 1-15 Apr)", "fold 2\n(test 16-30 Apr)", "fold 3\n(test 1-10 May)"]
lab = dev.w > 0
def parts(tr_idx, te_idx):
    return dev.loc[tr_idx][lab.loc[tr_idx]], dev.loc[te_idx][lab.loc[te_idx]]
print("smoke run" if SMOKE else "full run", "| development", len(dev), "| labelled", int(lab.sum()), "| folds", [(len(a), len(b)) for _, a, b in FOLDS])

def run(model_fn, y_col="y", w_col="w", folds=FOLDS):
    """Fit on each training window, score on the test window with the 14-day weighted label. Returns a list of score dicts and the predictions."""
    res, preds = [], []
    for name, a, b in folds:
        tr, te = parts(a, b); m = model_fn().fit(tr, tr[y_col].values, tr[w_col].values if w_col else None); p = m.predict(te)
        s = score(te.y.values, p, te.w.values); s["top10"] = top_capture(te.y.values, p, te.w.values); s["slope"] = calib_slope(te.y.values, p, te.w.values)[0]; res.append(s); preds.append(p)
    return res, preds

# %% [markdown]
# ## 1. The simplest rules first
# **Why:** a complex model is only worth it if it beats something a nurse could apply from memory. Three rules, none of which is fitted to the data: *always the average*, *age 60 or over*, and a hand-made *points score* (one point per decade of age from 40, one point per serious illness, 2 for pneumonia, 2 for a hospital stay). The score is turned into a risk by counting, in the training window, the share that died at each number of points.

# %%
class Rule:
    def __init__(self, kind): self.kind = kind
    def fit(self, df, y, w=None):
        self.base = np.average(y, weights=w)
        if self.kind == "age60":
            old = df.EDAD.values >= 60; self.r = (np.average(y[old], weights=w[old]), np.average(y[~old], weights=w[~old]))
        if self.kind == "points":
            s = points_score(df); self.tab = pd.Series(y * w).groupby(s).sum() / pd.Series(w).groupby(s).sum()
        return self
    def predict(self, df):
        if self.kind == "const": return np.full(len(df), self.base)
        if self.kind == "age60": return np.where(df.EDAD.values >= 60, self.r[0], self.r[1])
        return pd.Series(points_score(df)).map(self.tab).fillna(self.base).values
rules = {}
for k, nm in [("const", "always the average"), ("age60", "age 60 or over"), ("points", "points score")]:
    rules[nm] = run(lambda k=k: Rule(k))[0]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8)); x = np.arange(3)
for j, (nm, col) in enumerate(zip(rules, [GREY, GOLD, BLUE])):
    axs[0].bar(x + (j - 1) * .26, [r["auc"] for r in rules[nm]], .26, color=col, label=nm); 
axs[0].set_xticks(x); axs[0].set_xticklabels(FN, fontsize=8); axs[0].set_ylim(.4, 1); axs[0].set_ylabel("AUC"); axs[0].legend(fontsize=8)
pt_ = rules["points score"]
axs[1].bar(x, [r["mean_pred"] for r in pt_], .35, color=BLUE, label="points score predicted"); axs[1].bar(x + .35, [r["observed"] for r in pt_], .35, color=RED, label="observed"); axs[1].set_xticks(x + .17); axs[1].set_xticklabels(FN, fontsize=8); axs[1].set_ylabel("14-day death share"); axs[1].legend(fontsize=8)
R["AUC age 60 rule fold means"] = float(np.mean([r["auc"] for r in rules["age 60 or over"]])); R["AUC points score fold mean"] = float(np.mean([r["auc"] for r in pt_]))
rep.fig(fig, "simple_rules", f"Mean AUC over the three folds: age-60 rule {R['AUC age 60 rule fold means']:.3f}, points score {R['AUC points score fold mean']:.3f}. The average-risk rule scores 0.5 by construction. The points score predicts {np.mean([r['mean_pred'] for r in pt_]):.2%} against {np.mean([r['observed'] for r in pt_]):.2%} observed.", "1. Simple rules")

# %% [markdown]
# ## 2. Models on three feature sets
# **Why:** a plain logistic model (a weighted sum of the inputs) and a boosted tree model (many small decision trees added together) are the two usual choices. Running both on the three feature sets shows whether the queue columns help, and whether the extra power of trees matters.

# %%
setups = {}
for fs_name, cols in [("People", PEOPLE), ("Door", DOOR), ("Queue", QUEUE)]:
    setups[("logistic", fs_name)] = run(lambda c=cols: Logit(c))
    setups[("boosted trees", fs_name)] = run(lambda c=cols: GBM(c))
tab = pd.DataFrame({k: {"AUC": np.mean([r["auc"] for r in v[0]]), "Brier skill": np.mean([r["brier_skill"] for r in v[0]]), "top 10% finds": np.mean([r["top10"] for r in v[0]]), "slope": np.mean([r["slope"] for r in v[0]])} for k, v in setups.items()}).T
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, c in zip(axs, ["AUC", "Brier skill", "top 10% finds"]):
    for j, (mdl, col) in enumerate([("logistic", GREY), ("boosted trees", BLUE)]):
        ax.bar(np.arange(3) + (j - .5) * .38, [tab.loc[(mdl, f), c] for f in ["People", "Door", "Queue"]], .38, color=col, label=mdl)
    ax.set_xticks(range(3)); ax.set_xticklabels(["People", "Door", "Queue"]); ax.set_ylabel(c + " (mean of 3 folds)")
axs[0].legend(fontsize=8); axs[0].set_ylim(.5, 1)
for (m, f), r_ in tab.iterrows(): R[f"{m} {f} AUC"] = float(r_.AUC); R[f"{m} {f} Brier skill"] = float(r_["Brier skill"])
bst = tab.loc[("boosted trees", "Queue")]; bd = tab.loc[("boosted trees", "Door")]; bp = tab.loc[("boosted trees", "People")]
rep.fig(fig, "models_by_feature_set", f"Boosted trees: AUC {bp.AUC:.3f} with People, {bd.AUC:.3f} with Door, {bst.AUC:.3f} with Queue. Logistic: {tab.loc[('logistic','People'),'AUC']:.3f}, {tab.loc[('logistic','Door'),'AUC']:.3f}, {tab.loc[('logistic','Queue'),'AUC']:.3f}. The riskiest 10% hold {bst['top 10% finds']:.0%} of all 14-day deaths (Queue, boosted).", "2. Models")
say("| model | features | AUC | Brier skill | top 10% finds | slope |\n|---|---|---|---|---|---|\n" + "\n".join(f"| {m} | {f} | {r_.AUC:.3f} | {r_['Brier skill']:.3f} | {r_['top 10% finds']:.1%} | {r_.slope:.2f} |" for (m, f), r_ in tab.iterrows()))
fig, ax = plt.subplots(figsize=(8, 3.8))
for (m, f), col, ls in [(("logistic", "Door"), GREY, "-"), (("boosted trees", "Door"), BLUE, "-"), (("boosted trees", "Queue"), RED, "--")]:
    ax.plot(range(3), [r["auc"] for r in setups[(m, f)][0]], "o" + ls, color=col, label=f"{m}, {f}")
ax.set_xticks(range(3)); ax.set_xticklabels(FN, fontsize=8); ax.set_ylabel("AUC"); ax.legend(fontsize=8)
sp = np.ptp([r["auc"] for r in setups[("boosted trees", "Queue")][0]])
rep.fig(fig, "auc_by_fold", f"The boosted Queue model's AUC moves by {sp:.3f} across the three folds ({min(r['auc'] for r in setups[('boosted trees','Queue')][0]):.3f} to {max(r['auc'] for r in setups[('boosted trees','Queue')][0]):.3f}). Folds are the length of the future the model has to cope with, so this spread is the honest uncertainty.", "2. Models")
R["fold spread of AUC, boosted Queue"] = float(sp)

# %% [markdown]
# ## 3. Experiment A: what does a random split pretend?
# **Why:** most public notebooks split rows at random. In this file rows from the same week, the same clinic and the same period sit next to each other. I fit the same boosted Door model with a random 5-fold split on the whole labelled development set, and compare with the time-ordered result.

# %%
L = dev[lab]; rs_scores = []
for a, b in KFold(5, shuffle=True, random_state=7).split(L):
    tr, te = L.iloc[a], L.iloc[b]; m = GBM(DOOR).fit(tr, tr.y.values, tr.w.values); p = m.predict(te); rs_scores.append(score(te.y.values, p, te.w.values))
rand_auc = np.mean([r["auc"] for r in rs_scores]); rand_bs = np.mean([r["brier_skill"] for r in rs_scores])
time_auc = tab.loc[("boosted trees", "Door"), "AUC"]; time_bs = tab.loc[("boosted trees", "Door"), "Brier skill"]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.6)); axs[0].bar(["random split", "time split"], [rand_auc, time_auc], color=[GREY, BLUE]); axs[0].set_ylim(.5, 1); axs[0].set_ylabel("AUC")
axs[1].bar(["random split", "time split"], [rand_bs, time_bs], color=[GREY, BLUE]); axs[1].set_ylabel("Brier skill")
R["random split AUC"] = float(rand_auc); R["time split AUC"] = float(time_auc); R["random split Brier skill"] = float(rand_bs); R["time split Brier skill"] = float(time_bs)
rep.fig(fig, "random_vs_time_split", f"Same model, same rows: AUC {rand_auc:.3f} with a random split against {time_auc:.3f} with the time split ({rand_auc-time_auc:+.3f}); Brier skill {rand_bs:.3f} against {time_bs:.3f} ({rand_bs-time_bs:+.3f}).", "3. Experiments")

# %% [markdown]
# ## 4. Experiment B: what does the clock do to a model?
# **Why:** the usual label is "has a death date". I train the same boosted Door model on that naive label (all rows, no weights) and on the 14-day weighted label. To keep the effect of time out of the comparison, both are trained and tested on a **random** 5-fold split of the development rows (time drift is measured separately in experiment E). Both are scored on the held-out people who can be labelled, against the weighted 14-day outcome. If the naive model predicts much less than what is observed, it learned the clock.

# %%
from sklearn.model_selection import KFold
rows = []
for a_, b_ in KFold(5, shuffle=True, random_state=11).split(dev):
    tr_all = dev.iloc[a_]; tr_l = tr_all[tr_all.w > 0]; te = dev.iloc[b_]; te = te[te.w > 0]
    pn = GBM(DOOR).fit(tr_all, tr_all.dead.values.astype(float)).predict(te); pw = GBM(DOOR).fit(tr_l, tr_l.y.values, tr_l.w.values).predict(te)
    rows.append({"observed": np.average(te.y, weights=te.w), "naive-trained": np.average(pn, weights=te.w), "weighted-trained": np.average(pw, weights=te.w), "auc naive": auc(te.y, pn, te.w), "auc weighted": auc(te.y, pw, te.w)})
cl = pd.DataFrame(rows); x = np.arange(len(cl))
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].bar(x - .27, cl["observed"], .27, color=RED, label="observed 14-day share"); axs[0].bar(x, cl["naive-trained"], .27, color=GREY, label="naive-trained, mean prediction"); axs[0].bar(x + .27, cl["weighted-trained"], .27, color=BLUE, label="14-day-trained, mean prediction"); axs[0].set_xticks(x); axs[0].set_xticklabels([f"split {i+1}" for i in x], fontsize=8); axs[0].set_ylabel("death share"); axs[0].set_ylim(0, cl[["observed", "naive-trained", "weighted-trained"]].values.max() * 1.35); axs[0].legend(fontsize=7, loc="upper left")
axs[1].bar(x - .2, cl["auc naive"], .4, color=GREY, label="naive-trained"); axs[1].bar(x + .2, cl["auc weighted"], .4, color=BLUE, label="14-day-trained"); axs[1].set_ylim(.5, 1); axs[1].set_xticks(x); axs[1].set_xticklabels([f"split {i+1}" for i in x], fontsize=8); axs[1].set_ylabel("AUC"); axs[1].legend(fontsize=8)
under = (cl["naive-trained"] / cl["observed"]).mean(); okw = (cl["weighted-trained"] / cl["observed"]).mean()
R["naive-trained mean prediction over observed (random split)"] = float(under); R["14-day-trained mean prediction over observed (random split)"] = float(okw); R["AUC gap naive vs weighted-trained"] = float((cl["auc weighted"] - cl["auc naive"]).mean())
rep.fig(fig, "clock_trained_models", f"On held-out people from the same period, a model trained on the naive label predicts on average {under:.0%} of the observed 14-day death share; the 14-day-trained model predicts {okw:.0%}. Mean AUC gap (14-day minus naive): {R['AUC gap naive vs weighted-trained']:+.3f}.", "3. Experiments")

# %% [markdown]
# ## 5. Experiment C: how much of the score is the queue?
# **Why:** columns that describe how a person got into the file (sentinel clinic, sector, state, test result) can carry risk for good reasons (a sicker person goes to a bigger hospital) or for reasons about the testing policy. I remove them in groups and watch the AUC move.

# %%
variants = {"all Queue columns": QUEUE, "drop test result": [c for c in QUEUE if c != "positive"], "drop sentinel": [c for c in QUEUE if c != "sentinel"], "drop sector and state": [c for c in QUEUE if c not in ("sector", "state")], "drop all four (Door)": DOOR, "drop Door extras (People)": PEOPLE}
va = {}
for nm, cols in variants.items(): va[nm] = np.mean([r["auc"] for r in run(lambda c=cols: GBM(c))[0]])
base = va["all Queue columns"]
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(list(va)[::-1], [va[k] - base for k in list(va)[::-1]], color=[RED if v < base else GREEN for v in [va[k] for k in list(va)[::-1]]]); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("change in mean AUC against the full Queue model")
for k, v in va.items(): R[f"AUC without: {k}"] = float(v)
rep.fig(fig, "queue_column_ablation", f"Full Queue model {base:.3f}. Dropping the test result changes AUC by {va['drop test result']-base:+.4f}, sentinel {va['drop sentinel']-base:+.4f}, sector and state {va['drop sector and state']-base:+.4f}; dropping all four {va['drop all four (Door)']-base:+.4f}. Removing the Door extras too gives {va['drop Door extras (People)']-base:+.3f}.", "3. Experiments")

# %% [markdown]
# ## 6. Experiment D: a negative control and a policy switch
# **Why (1).** If a model trained only on people who tested *negative* still ranks the *positives'* deaths well, then most of what it learned is general frailty, and a positive result adds a small extra on top.
# **Why (2).** Sentinel clinics and other clinics tested different kinds of people. I train on one kind and test on the other.

# %%
tr_l = lambda a: parts(a, a)[0]
cross = {}
for nm, a, b in FOLDS[1:]:
    tr, te = parts(a, b)
    for trn, mtr in [("trained on negatives", tr.positive == 0), ("trained on positives", tr.positive == 1), ("trained on both", tr.positive >= 0)]:
        m = GBM(PEOPLE + ["pneumonia", "hospitalized", "admit_delay"]).fit(tr[mtr], tr[mtr].y.values, tr[mtr].w.values); p = m.predict(te[te.positive == 1])
        cross.setdefault(trn, []).append(auc(te[te.positive == 1].y, p, te[te.positive == 1].w))
nc = {k: float(np.mean(v)) for k, v in cross.items()}
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar([k.replace("trained on ", "") for k in nc], list(nc.values()), color=[BLUE, RED, GREY]); ax.set_ylim(.5, 1); ax.set_xlabel("who the model learned from"); ax.set_ylabel("AUC on positive people (folds 2 and 3)")
for k, v in nc.items(): R[f"negative control AUC {k}"] = v
rep.fig(fig, "negative_control_transfer", f"On test-positive people, a model trained on negatives only scores AUC {nc['trained on negatives']:.3f}, one trained on positives only {nc['trained on positives']:.3f}, both together {nc['trained on both']:.3f}. The negatives-only model keeps {(nc['trained on negatives']-.5)/(nc['trained on positives']-.5):.0%} of the positives-only model's edge over a coin flip.", "3. Experiments")
sw = np.zeros((2, 2)); lab_names = ["other clinics", "sentinel"]
for i, trs in enumerate([0.0, 1.0]):
    for j, tes in enumerate([0.0, 1.0]):
        v = []
        for nm, a, b in FOLDS[1:]:
            tr, te = parts(a, b); tr, te = tr[tr.sentinel == trs], te[te.sentinel == tes]
            m = GBM(DOOR).fit(tr, tr.y.values, tr.w.values); v.append(auc(te.y, m.predict(te), te.w))
        sw[i, j] = np.mean(v)
fig, ax = plt.subplots(figsize=(5, 4)); im = ax.imshow(sw, cmap="Blues", vmin=.7, vmax=.95); ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(lab_names); ax.set_yticklabels(lab_names); ax.set_xlabel("tested on"); ax.set_ylabel("trained on")
for i in range(2):
    for j in range(2): ax.text(j, i, f"{sw[i,j]:.3f}", ha="center", va="center", color="k")
ax.grid(False); R["AUC trained sentinel tested other"] = float(sw[1, 0]); R["AUC trained other tested other"] = float(sw[0, 0])
rep.fig(fig, "sentinel_policy_switch", f"A Door model trained on sentinel clinics and tested on other clinics scores {sw[1,0]:.3f}, against {sw[0,0]:.3f} when trained on the other clinics themselves. Within sentinel: {sw[1,1]:.3f}; other-trained, sentinel-tested: {sw[0,1]:.3f}.", "3. Experiments")

# %% [markdown]
# ## 7. Experiment E: waves, drift and when to retrain
# **Why:** the file spans the rise of the first wave. A model trained on early weeks meets a different crowd later (older at first, then younger and more mild, as notebook 1 showed). I fit once on rows with symptoms up to 31 March and score week after week, then compare with two refit schedules: *growing* (refit every week on everything before it) and *recent 3 weeks* (refit every week on only the last three).

# %%
wks = pd.date_range("2020-04-06", "2020-05-04", freq="7D")
def weekly(sched):
    out = []
    for w0 in wks:
        te = dev[(dev.onset >= w0) & (dev.onset < w0 + pd.Timedelta(days=7)) & lab]
        if sched == "frozen": trm = dev.onset <= "2020-03-31"
        elif sched == "growing": trm = dev.onset < w0 - pd.Timedelta(days=0)
        else: trm = (dev.onset < w0) & (dev.onset >= w0 - pd.Timedelta(days=21))
        tr = dev[trm & lab]; m = GBM(DOOR, rounds=100).fit(tr, tr.y.values, tr.w.values); p = m.predict(te)
        s = score(te.y.values, p, te.w.values); out.append((w0, s["auc"], s["brier_skill"], s["mean_pred"] / s["observed"]))
    return pd.DataFrame(out, columns=["week", "auc", "bs", "ratio"])
wk_res = {s: weekly(s) for s in ["frozen", "growing", "recent 3 weeks"]}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for s, col in zip(wk_res, [RED, BLUE, GREEN]):
    for ax, c in zip(axs, ["auc", "bs", "ratio"]): ax.plot(wk_res[s].week, wk_res[s][c], "o-", color=col, label=s)
axs[0].set_ylabel("AUC"); axs[1].set_ylabel("Brier skill"); axs[2].set_ylabel("mean predicted / observed"); axs[2].axhline(1, color=GREY, ls="--"); axs[0].legend(fontsize=8)
for ax in axs: ax.tick_params(axis="x", rotation=35, labelsize=8)
fz, gr = wk_res["frozen"], wk_res["growing"]
R["frozen model AUC last test week"] = float(fz.auc.iloc[-1]); R["growing model AUC last test week"] = float(gr.auc.iloc[-1]); R["frozen model mean predicted over observed last week"] = float(fz.ratio.iloc[-1]); R["growing model mean predicted over observed last week"] = float(gr.ratio.iloc[-1])
rep.fig(fig, "drift_and_retraining", f"A model frozen at 31 March ends at AUC {fz.auc.iloc[-1]:.3f} and predicts {fz.ratio.iloc[-1]:.2f} times the observed risk in the week of {fz.week.iloc[-1]:%d %b}; the growing refit ends at {gr.auc.iloc[-1]:.3f} and {gr.ratio.iloc[-1]:.2f}; the 3-week refit at {wk_res['recent 3 weeks'].auc.iloc[-1]:.3f} and {wk_res['recent 3 weeks'].ratio.iloc[-1]:.2f}.", "3. Experiments")
# how far did the crowd move?
def psi(a, b, bins):
    pa = np.histogram(a, bins)[0] / len(a) + 1e-6; pb = np.histogram(b, bins)[0] / len(b) + 1e-6; return float(np.sum((pa - pb) * np.log(pa / pb)))
early = dev[dev.onset <= "2020-03-31"]; late = dev[dev.onset >= "2020-05-01"]
ps = {"age": psi(early.EDAD, late.EDAD, [0, 18, 30, 40, 50, 60, 70, 80, 130]), "kept in hospital": psi(early.hospitalized, late.hospitalized, [-.5, .5, 1.5]), "sentinel": psi(early.sentinel, late.sentinel, [-.5, .5, 1.5]), "test positive": psi(early.positive, late.positive, [-.5, .5, 1.5]), "pneumonia": psi(early.pneumonia.fillna(0), late.pneumonia.fillna(0), [-.5, .5, 1.5]), "days to clinic": psi(early.admit_delay, late.admit_delay, [-.5, .5, 1.5, 3.5, 7.5, 31]), "diabetes": psi(early.DIABETES.fillna(0), late.DIABETES.fillna(0), [-.5, .5, 1.5])}
ps = pd.Series(ps).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.barh(ps.index, ps.values, color=[RED if v > .1 else BLUE for v in ps.values]); ax.axvline(.1, color=GREY, ls="--"); ax.set_xlabel("population stability index, up to 31 Mar against from 1 May (above 0.1 = a visible shift)")
R["largest population shift column"] = str(ps.index[-1]); R["largest population shift value"] = float(ps.iloc[-1])
rep.fig(fig, "population_shift", f"The biggest shift between the early and the late crowd is in {ps.index[-1]} (index {ps.iloc[-1]:.2f}), then {ps.index[-2]} ({ps.iloc[-2]:.2f}). {int((ps > .1).sum())} of {len(ps)} checked columns are above the 0.1 mark.", "3. Experiments")

# %% [markdown]
# ## 8. Tuning (on the first two folds, grid of six)
# **Why:** the boosted trees have settings (number of leaves per tree, number of trees). I try a small grid on folds 1 and 2 and keep fold 3 and the exam out of the choice. A **spread** between the best and worst settings much larger than the fold-to-fold spread means the settings matter.

# %%
grid = [(l, r) for l in (4, 15, 31) for r in (80, 200)]; gs = {}
for l, r in grid: gs[(l, r)] = np.mean([x["brier_skill"] for x in run(lambda l=l, r=r: GBM(QUEUE, leaves=l, rounds=r), folds=FOLDS[:2])[0]])
best = max(gs, key=gs.get); span = max(gs.values()) - min(gs.values())
fig, ax = plt.subplots(figsize=(6, 3.8)); M = np.array([[gs[(l, r)] for r in (80, 200)] for l in (4, 15, 31)]); im = ax.imshow(M, cmap="Blues"); ax.set_xticks([0, 1]); ax.set_xticklabels(["80", "200"]); ax.set_yticks(range(3)); ax.set_yticklabels(["4", "15", "31"]); ax.set_xlabel("trees"); ax.set_ylabel("leaves per tree"); ax.grid(False)
for i in range(3):
    for j in range(2): ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center")
R["chosen leaves"] = int(best[0]); R["chosen rounds"] = int(best[1]); R["tuning grid span (Brier skill)"] = float(span)
fs = [x["brier_skill"] for x in run(lambda: GBM(QUEUE), folds=FOLDS[:2])[0]]
rep.fig(fig, "tuning_grid", f"Best setting: {best[0]} leaves, {best[1]} trees (Brier skill {gs[best]:.3f})" + (" at the edge of the grid, so a wider grid might do better." if best[0] == 4 or best[1] == 200 else ".") + f" The grid spans {span:.3f}, the two folds differ by {abs(fs[0]-fs[1]):.3f}.", "3. Experiments")

# %% [markdown]
# ## 9. Where do the models go wrong?
# **Why:** an average score hides groups where the risk is far off. I look at the last fold (symptoms 1 to 10 May) with the Queue boosted model, by age band and by kept-in-hospital, as predicted against observed.

# %%
nm, a, b = FOLDS[2]; tr, te = parts(a, b); mq = GBM(QUEUE, leaves=best[0], rounds=best[1]).fit(tr, tr.y.values, tr.w.values); te = te.assign(p=mq.predict(te))
g = te.groupby("ageb", observed=True).apply(lambda g: pd.Series({"obs": wrate(g.y, g.w)[0], "lo": wrate(g.y, g.w)[1], "hi": wrate(g.y, g.w)[2], "pred": np.average(g.p, weights=g.w)}))
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.errorbar(range(8), g.obs, yerr=[g.obs - g.lo, g.hi - g.obs], fmt="o", color=RED, capsize=3, label="observed (95% range)"); ax.plot(range(8), g.pred, "s-", color=BLUE, label="predicted"); ax.set_yscale("log"); ax.set_xticks(range(8)); ax.set_xticklabels(AGEL); ax.set_xlabel("age band"); ax.set_ylabel("14-day death share (log scale)"); ax.legend(fontsize=8)
miss = int(((g.pred < g.lo) | (g.pred > g.hi)).sum()); R["age bands where prediction misses the range (fold 3)"] = miss
rep.fig(fig, "error_by_age_fold3", f"In the last fold the predicted risk sits outside the observed 95% range in {miss} of 8 age bands. The 80+ band: predicted {g.pred.iloc[-1]:.1%}, observed {g.obs.iloc[-1]:.1%}.", "3. Experiments")
hh = te.groupby("hospitalized").apply(lambda g: pd.Series({"obs": wrate(g.y, g.w)[0], "pred": np.average(g.p, weights=g.w)}))
fig, ax = plt.subplots(figsize=(5.5, 3.6)); ax.bar(np.arange(2) - .2, hh.obs, .4, color=RED, label="observed"); ax.bar(np.arange(2) + .2, hh.pred, .4, color=BLUE, label="predicted"); ax.set_xticks([0, 1]); ax.set_xticklabels(["sent home", "kept in hospital"]); ax.set_ylabel("14-day death share"); ax.legend()
rep.fig(fig, "error_by_stay_fold3", f"Kept in hospital: observed {hh.obs.loc[1.0]:.1%}, predicted {hh.pred.loc[1.0]:.1%}. Sent home: observed {hh.obs.loc[0.0]:.2%}, predicted {hh.pred.loc[0.0]:.2%}.", "3. Experiments")

# %% [markdown]
# ## 10. A second outcome: death or ICU among people kept in hospital
# **Why:** the task also asks about intensive care. ICU is only recorded for people kept in hospital, and it is a care decision as much as a sign of illness, so I use it only as a second target and only among hospitalised people. The label is "died within 14 days, or went to ICU" with the same weights.

# %%
H_ = dev[(dev.hospitalized == 1) & lab].copy(); H_["y2"] = ((H_.y == 1) | (H_.icu == 1)).astype(float)
f2 = []
for nm, a, b in FOLDS:
    tr = H_[H_.index.isin(a)]; te = H_[H_.index.isin(b)]
    r_ = []
    for yc in ["y", "y2"]:
        m = GBM(DOOR).fit(tr, tr[yc].values, tr.w.values); r_.append(auc(te[yc], m.predict(te), te.w))
    f2.append(r_)
f2 = np.array(f2)
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar(np.arange(3) - .2, f2[:, 0], .4, color=RED, label="death within 14 days"); ax.bar(np.arange(3) + .2, f2[:, 1], .4, color=BLUE, label="death or ICU"); ax.set_ylim(.5, 1); ax.set_xticks(range(3)); ax.set_xticklabels(FN, fontsize=8); ax.set_ylabel("AUC (people kept in hospital)"); ax.legend(fontsize=8)
R["AUC hospitalised death"] = float(f2[:, 0].mean()); R["AUC hospitalised death or ICU"] = float(f2[:, 1].mean()); R["ICU share among labelled hospitalised"] = float(np.average(H_.icu.fillna(0), weights=H_.w))
rep.fig(fig, "hospital_death_or_icu", f"Among hospitalised people the same model scores AUC {f2[:,0].mean():.3f} for death within 14 days and {f2[:,1].mean():.3f} for death or ICU. {R['ICU share among labelled hospitalised']:.1%} of labelled hospital stays include an ICU stay.", "3. Experiments")
R["chosen model"] = "boosted trees, Queue columns"; R["notebook 2 seconds"] = float(time.time() - t0)
say(f"**Choice carried to the exam:** boosted trees with {best[0]} leaves and {best[1]} trees on the Queue columns, plus the Door model and a logistic model as comparisons. Notebook 3 refits them on all development rows and opens the exam once.")
