# %% [markdown]
# # Mexico COVID-19, part 3: the sealed exam
#
# **The job.** Open the exam once: everyone whose symptoms started on or after 11 May 2020, a period no earlier notebook looked at. Models are refit on all development rows with the settings frozen in notebook 2, and scored with 95% bootstrap ranges (resample people with replacement 300 times).
#
# **A limit the exam shows plainly.** The file ends on 3 June 2020. A person whose symptoms started on 20 May has at most 14 days of follow-up, so for most exam rows the 14-day outcome is unknown. I score the models on the people whose symptoms started **11 to 16 May** (a one-week cohort, 35,831 people). They have 18 to 23 days between onset and the end of the file, but each row was written on its own day, and the weights from notebook 1 again count the labelled people for those who dropped out of view (this time with censoring curves fitted on the exam cohort itself, because the exam rows were written sooner after onset than the development rows). Everything past 16 May stays unscored except in section 7, which shows the clock at work.
#
# Plain-word glossary: **Bootstrap range** = the middle 95% of a score when the exam people are drawn again and again with replacement. **Decision curve** = for each risk cut-off, the net number of useful flags per person after charging every wrong flag at the odds implied by the cut-off.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from reportkit import Report
from nbutil import SMOKE, paths, say, verdict, wrate, auc, score, top_capture, calib_line, calib_slope, boot_paired, rng95, Results
from data import load_raw, prepare, split, censor_curves, y14, PEOPLE, DOOR, QUEUE
from models import Logit, GBM, points_score
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep); t0 = time.time()
plt.rcParams["figure.constrained_layout.use"] = True
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
dev, exam = split(prepare(load_raw())); dev = dev.reset_index(drop=True); exam = exam.reset_index(drop=True)
Gs = censor_curves(dev); dev["y"], dev["w"] = y14(dev, Gs); lab = dev.w > 0; L = dev[lab]
leaves, rounds = int(R.get("chosen leaves", 15)), int(R.get("chosen rounds", 150))
(OUT / "reports").mkdir(exist_ok=True, parents=True)
marker = OUT / "reports" / "EXAM_OPENED.txt"
if marker.exists() and not SMOKE: print("exam marker exists: this notebook has run before; a rerun reproduces the same numbers")
marker.write_text(f"Exam opened by notebook 03 with boosted leaves {leaves}, rounds {rounds}. Exam rows {len(exam)}.\n")
COHORT_END = pd.Timestamp("2020-05-16")
coh = exam[exam.onset <= COHORT_END].reset_index(drop=True)
coh["y"], coh["w"] = y14(coh, censor_curves(coh)); C = coh[coh.w > 0].reset_index(drop=True)
AGEL = ["0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
C["ageb"] = pd.cut(C.EDAD, [-1, 17, 29, 39, 49, 59, 69, 79, 130], labels=AGEL)
R["exam rows"] = len(exam); R["exam cohort rows (symptoms 11-16 May)"] = len(coh); R["exam cohort labelled"] = len(C); R["exam cohort 14-day deaths (unweighted count)"] = int(C.y.sum())
R["exam cohort 14-day death share (weighted)"] = wrate(C.y, C.w)[0]
print("smoke run" if SMOKE else "full run", "| exam", len(exam), "| cohort", len(coh), "| labelled", len(C), "| deaths", int(C.y.sum()), "| settings", leaves, rounds)

# %% [markdown]
# ## 1. Refit on all development rows, predict the exam cohort
# **Why:** the exam models use every labelled development person (notebook 2 used time windows). Seven competitors: the average, the age-60 flag, the hand points score, logistic regression on Door, and boosted trees on People, Door and Queue columns. Frozen settings are printed in the line above.

# %%
yv, wv = C.y.values, C.w.values
base = np.average(L.y, weights=L.w); tab_pts = pd.Series(L.y.values * L.w.values).groupby(points_score(L)).sum() / pd.Series(L.w.values).groupby(points_score(L)).sum()
P = {"average": np.full(len(C), base), "age 60 or over": np.where(C.EDAD.values >= 60, np.average(L.y[L.EDAD >= 60], weights=L.w[L.EDAD >= 60]), np.average(L.y[L.EDAD < 60], weights=L.w[L.EDAD < 60])), "points score": pd.Series(points_score(C)).map(tab_pts).fillna(base).values}
P["logistic, Door"] = Logit(DOOR).fit(L, L.y.values, L.w.values).predict(C)
P["boosted, People"] = GBM(PEOPLE, leaves=leaves, rounds=rounds).fit(L, L.y.values, L.w.values).predict(C)
P["boosted, Door"] = GBM(DOOR, leaves=leaves, rounds=rounds).fit(L, L.y.values, L.w.values).predict(C)
mq = GBM(QUEUE, leaves=leaves, rounds=rounds).fit(L, L.y.values, L.w.values); P["boosted, Queue"] = mq.predict(C)
names = list(P)
def stat(idx):
    o = []
    for k in names:
        p = P[k][idx]; o += [auc(yv[idx], p, wv[idx]) if k != "average" else .5]
    for k in names: o.append(score(yv[idx], P[k][idx], wv[idx])["brier_skill"])
    return o
pt, bs_ = boot_paired(stat, len(C), B=300 if not SMOKE else 50); lo, hi = rng95(bs_); k = len(names)
fig, axs = plt.subplots(1, 2, figsize=(12, 4)); cols = [GREY, GOLD, GOLD, GREEN, BLUE, BLUE, RED]
for ax, off, t in zip(axs, [0, k], ["AUC", "Brier skill (0 = no better than the average)"]):
    ax.barh(names[::-1], pt[off:off + k][::-1], color=cols[::-1], xerr=[(pt - lo)[off:off + k][::-1], (hi - pt)[off:off + k][::-1]], capsize=3); ax.set_xlabel(t)
axs[0].set_xlim(.4, 1)
for i, n_ in enumerate(names): R[f"EXAM {n_} AUC"] = float(pt[i]); R[f"EXAM {n_} AUC low"] = float(lo[i]); R[f"EXAM {n_} AUC high"] = float(hi[i]); R[f"EXAM {n_} Brier skill"] = float(pt[k + i]); R[f"EXAM {n_} Brier skill low"] = float(lo[k + i]); R[f"EXAM {n_} Brier skill high"] = float(hi[k + i])
i_q = names.index("boosted, Queue")
rep.fig(fig, "exam_scores", f"Exam (symptoms 11-16 May, {len(C):,} labelled people, {int(C.y.sum())} 14-day deaths): boosted Queue AUC {pt[i_q]:.3f} (range {lo[i_q]:.3f} to {hi[i_q]:.3f}), boosted Door {pt[names.index('boosted, Door')]:.3f}, logistic Door {pt[names.index('logistic, Door')]:.3f}, points score {pt[names.index('points score')]:.3f}, age-60 rule {pt[names.index('age 60 or over')]:.3f}.", "1. Exam")
say("| model | AUC (95% range) | Brier skill (95% range) |\n|---|---|---|\n" + "\n".join(f"| {n_} | {pt[i]:.3f} ({lo[i]:.3f} to {hi[i]:.3f}) | {pt[k+i]:.3f} ({lo[k+i]:.3f} to {hi[k+i]:.3f}) |" for i, n_ in enumerate(names)))

# %% [markdown]
# ## 2. Is the boosted model really better than the simple rules? (paired ranges)
# **Why:** two overlapping ranges can still hide a clear gap, because both are scored on the same people. The paired bootstrap resamples once and scores both models on it.

# %%
def pair(i, j, off): return pt[off + i] - pt[off + j], rng95(bs_[:, off + i] - bs_[:, off + j])
cmp_ = [("boosted Queue minus points score", "boosted, Queue", "points score"), ("boosted Queue minus logistic Door", "boosted, Queue", "logistic, Door"), ("boosted Door minus logistic Door", "boosted, Door", "logistic, Door"), ("boosted Queue minus boosted Door", "boosted, Queue", "boosted, Door"), ("boosted Door minus boosted People", "boosted, Door", "boosted, People")]
rows = []
for nm, a, b in cmp_:
    d_, (l_, h_) = pair(names.index(a), names.index(b), 0); rows.append((nm, d_, l_, h_))
fig, ax = plt.subplots(figsize=(8, 3.8)); y_ = np.arange(len(rows))[::-1]
for yy, (nm, d_, l_, h_) in zip(y_, rows): ax.errorbar(d_, yy, xerr=[[d_ - l_], [h_ - d_]], fmt="o", color=RED if l_ > 0 else GREY, capsize=4)
ax.axvline(0, color="k", lw=.8); ax.set_yticks(y_); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel("difference in AUC, paired 95% range")
for nm, d_, l_, h_ in rows: R[f"EXAM paired AUC difference: {nm}"] = float(d_)
clear = [r[0] for r in rows if r[2] > 0]
rep.fig(fig, "exam_paired_differences", "Paired AUC differences: " + "; ".join(f"{nm} {d_:+.3f} ({l_:+.3f} to {h_:+.3f})" for nm, d_, l_, h_ in rows) + f". {len(clear)} of {len(rows)} ranges stay above zero.", "1. Exam")

# %%
fig, ax = plt.subplots(figsize=(6, 5))
for n_, col in [("age 60 or over", GOLD), ("points score", GREEN), ("logistic, Door", GREY), ("boosted, Queue", RED)]:
    f_, t_, _ = roc_curve(yv, P[n_], sample_weight=wv); ax.plot(f_, t_, color=col, label=f"{n_} ({pt[names.index(n_)]:.3f})")
ax.plot([0, 1], [0, 1], color="k", lw=.6); ax.set_xlabel("share of survivors flagged"); ax.set_ylabel("share of deaths flagged"); ax.legend(fontsize=8)
f_, t_, _ = roc_curve(yv, P["boosted, Queue"], sample_weight=wv); at10 = float(np.interp(.1, f_, t_))
R["EXAM share of deaths flagged when 10% of survivors flagged"] = at10
rep.fig(fig, "exam_roc", f"Flagging the riskiest people until 10% of survivors are flagged catches {at10:.0%} of the 14-day deaths with the boosted Queue model. Numbers in the legend are AUC.", "1. Exam")

# %% [markdown]
# ## 3. Calibration: do predicted risks match what happened?
# **Why:** a ranking can be good while the numbers are off. Notebook 2 saw the level drift from window to window, so this is the check that matters if the number will be quoted to a doctor.

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for n_, col in [("logistic, Door", GREY), ("boosted, Queue", RED)]:
    px, oy = calib_line(yv, P[n_], wv, bins=10); axs[0].plot(px, oy, "o-", color=col, label=n_)
mx = max(axs[0].get_xlim()[1], axs[0].get_ylim()[1]); axs[0].plot([0, mx], [0, mx], color="k", lw=.7); axs[0].set_xscale("symlog", linthresh=.003); axs[0].set_yscale("symlog", linthresh=.003); axs[0].set_xlabel("predicted 14-day risk"); axs[0].set_ylabel("observed 14-day share"); axs[0].legend(fontsize=8)
ratio = {n_: np.average(P[n_], weights=wv) / np.average(yv, weights=wv) for n_ in ["points score", "logistic, Door", "boosted, Door", "boosted, Queue"]}
sl = {n_: calib_slope(yv, P[n_], wv) for n_ in ["logistic, Door", "boosted, Door", "boosted, Queue"]}
axs[1].bar([n_.replace(", ", "\n") for n_ in ratio], list(ratio.values()), color=[GOLD, GREY, BLUE, RED]); axs[1].axhline(1, color="k", ls="--"); axs[1].set_ylabel("mean predicted / observed")
for n_, v in ratio.items(): R[f"EXAM mean predicted over observed, {n_}"] = float(v)
for n_, v in sl.items(): R[f"EXAM calibration slope, {n_}"] = v[0]
rep.fig(fig, "exam_calibration", f"Overall the boosted Queue model predicts {ratio['boosted, Queue']:.2f} times the observed share (observed {np.average(yv, weights=wv):.2%}); logistic {ratio['logistic, Door']:.2f}, points score {ratio['points score']:.2f}. Recalibration slope for boosted Queue is {sl['boosted, Queue'][0]:.2f} (1 means the spread of predictions is right).", "2. Calibration")
tops = pd.DataFrame({"p": P["boosted, Queue"], "y": yv, "w": wv}); tops["dec"] = pd.qcut(tops.p.rank(method="first"), 10, labels=False)
dd = tops.groupby("dec").apply(lambda g: pd.Series({"pred": np.average(g.p, weights=g.w), "obs": wrate(g.y, g.w)[0], "lo": wrate(g.y, g.w)[1], "hi": wrate(g.y, g.w)[2]}))
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.errorbar(range(10), dd.obs, yerr=[dd.obs - dd.lo, dd.hi - dd.obs], fmt="o", color=RED, capsize=3, label="observed (95% range)"); ax.plot(range(10), dd.pred, "s-", color=BLUE, label="predicted"); ax.set_yscale("symlog", linthresh=.003); ax.set_xlabel("risk tenth (0 = lowest)"); ax.set_ylabel("14-day death share"); ax.legend(fontsize=8)
miss = int(((dd.pred < dd.lo) | (dd.pred > dd.hi)).sum()); R["EXAM risk tenths where prediction misses the range"] = miss
rep.fig(fig, "exam_calibration_tenths", f"In {miss} of 10 risk tenths the predicted risk lies outside the observed 95% range. Top tenth: predicted {dd.pred.iloc[-1]:.1%}, observed {dd.obs.iloc[-1]:.1%}; bottom tenth: predicted {dd.pred.iloc[0]:.2%}, observed {dd.obs.iloc[0]:.2%}.", "2. Calibration")

# %% [markdown]
# ## 4. The usual exam against the clock-aware exam
# **Why:** this is the centre of the study. A reader who copies the usual recipe would score the model on every exam row against "has a death date". I score the same boosted Queue model that way on all exam rows, and compare with the clock-aware score above. The usual recipe also gets a random split on the development rows (notebook 2).

# %%
allx = exam.copy(); pn = mq.predict(allx); yd = allx.dead.values.astype(float)
usual = auc(yd, pn); ptu, bsu = boot_paired(lambda idx: [auc(yd[idx], pn[idx])], len(allx), B=100 if not SMOKE else 20); lou, hiu = rng95(bsu)
aw = pt[i_q]; awlo, awhi = lo[i_q], hi[i_q]
from sklearn.model_selection import KFold
rsa = []
for a_, b_ in KFold(5, shuffle=True, random_state=7).split(L):
    tr_, te_ = L.iloc[a_], L.iloc[b_]; rsa.append(auc(te_.y.values, GBM(QUEUE, leaves=leaves, rounds=rounds).fit(tr_, tr_.y.values, tr_.w.values).predict(te_), te_.w.values))
rnd = float(np.mean(rsa)); mean_naive = pn.mean(); lvl_naive = mean_naive / yd.mean(); lvl_aware = np.average(P["boosted, Queue"], weights=wv) / np.average(yv, weights=wv)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9)); vals = [rnd, usual, aw]; errs = [[0, usual - lou[0], aw - awlo], [0, hiu[0] - usual, awhi - aw]]
axs[0].bar(["usual recipe:\nrandom split,\nnaive label", "usual exam:\nlater rows,\nnaive label", "clock-aware exam:\nlater rows,\n14-day label"], vals, color=[GREY, GOLD, RED], yerr=errs, capsize=4); axs[0].set_ylim(.5, 1); axs[0].set_ylabel("AUC (boosted Queue model)")
axs[1].bar(["usual exam:\nnaive label", "clock-aware exam:\n14-day label"], [lvl_naive, lvl_aware], color=[GOLD, RED]); axs[1].axhline(1, color="k", ls="--"); axs[1].set_ylabel("mean predicted risk / observed share")
R["random split AUC, boosted Queue (14-day label)"] = rnd; R["usual exam AUC (naive label, all exam rows)"] = float(usual); R["usual exam AUC low"] = float(lou[0]); R["usual exam AUC high"] = float(hiu[0]); R["clock-aware exam AUC gap against usual exam"] = float(aw - usual)
R["EXAM predicted over observed, naive label"] = float(lvl_naive); R["EXAM predicted over observed, 14-day label"] = float(lvl_aware)
rep.fig(fig, "three_ways_to_report", f"Same boosted Queue model. AUC: {rnd:.3f} on a random development split, {usual:.3f} (range {lou[0]:.3f} to {hiu[0]:.3f}) on all later rows against the naive label, {aw:.3f} (range {awlo:.3f} to {awhi:.3f}) on the one-week cohort against the 14-day label. Level: predicted / observed is {lvl_naive:.2f} against the naive label and {lvl_aware:.2f} against the 14-day label.", "3. The usual way against the clock")
R["EXAM naive death share (all exam rows)"] = float(yd.mean()); R["EXAM mean prediction all exam rows"] = float(mean_naive)
say(f"On all {len(allx):,} exam rows the model predicts a 14-day risk of {mean_naive:.2%} on average, while {yd.mean():.2%} of these rows have a death date. A reader who trusts the naive label would call the model **over-confident by a factor of {mean_naive/yd.mean():.1f}**. On the labelled cohort, the 14-day death share is {np.average(yv, weights=wv):.2%} and the model predicts {np.average(P['boosted, Queue'], weights=wv):.2%}.")

# %% [markdown]
# ## 5. Who is it wrong for? Subgroups
# **Why:** an average hides groups. For each group I report AUC (ranking inside the group) and predicted over observed (level). The ranges use 200 bootstrap draws; groups with fewer than 8 deaths are skipped.

# %%
def sub_stats(mask, B=200):
    idx0 = np.where(mask)[0]
    if yv[idx0].sum() < 8 or (1 - yv[idx0]).sum() < 8: return None
    def f(ii):
        j = idx0[ii]; p = P["boosted, Queue"][j]; return [auc(yv[j], p, wv[j]) if 0 < yv[j].sum() < len(j) else np.nan, np.average(p, weights=wv[j]) / max(np.average(yv[j], weights=wv[j]), 1e-9)]
    pt_, bb = boot_paired(f, len(idx0), B=B if not SMOKE else 30); l_, h_ = np.nanpercentile(bb, [2.5, 97.5], axis=0); return pt_, l_, h_, len(idx0), int(yv[idx0].sum())
groups = [("age " + a, (C.ageb == a).values) for a in AGEL[2:]] + [("women", (C.male == 0).values), ("men", (C.male == 1).values), ("sent home", (C.hospitalized == 0).values), ("kept in hospital", (C.hospitalized == 1).values), ("sentinel clinic", (C.sentinel == 1).values), ("other clinics", (C.sentinel == 0).values), ("tested positive", (C.positive == 1).values), ("tested negative", (C.positive == 0).values), ("diabetes", (C.DIABETES == 1).values), ("high blood pressure", (C.HIPERTENSION == 1).values)]
top_states = C.state_name.value_counts().head(4).index
groups += [(s, (C.state_name == s).values) for s in top_states]
ss = {n_: sub_stats(m) for n_, m in groups}; ss = {k_: v for k_, v in ss.items() if v is not None}
fig, axs = plt.subplots(1, 2, figsize=(12, 6.2)); ys = np.arange(len(ss))[::-1]
for j, (ax, t) in enumerate(zip(axs, ["AUC inside the group", "predicted / observed (1 = right level)"])):
    for yy, (n_, v) in zip(ys, ss.items()): ax.errorbar(v[0][j], yy, xerr=[[max(v[0][j] - v[1][j], 0)], [max(v[2][j] - v[0][j], 0)]], fmt="o", color=BLUE, capsize=3)
    ax.set_yticks(ys); ax.set_yticklabels([f"{n_} ({v[3]:,}, {v[4]} deaths)" for n_, v in ss.items()], fontsize=7); ax.set_xlabel(t)
axs[1].axvline(1, color="k", ls="--"); axs[1].set_yticklabels([])
off = [n_ for n_, v in ss.items() if v[1][1] > 1 or v[2][1] < 1]; R["EXAM subgroups whose level range misses 1"] = len(off); R["EXAM subgroups scored"] = len(ss)
worst = min(ss.items(), key=lambda kv: kv[1][0][0])
rep.fig(fig, "exam_subgroups", f"{len(off)} of {len(ss)} scored groups have a predicted/observed range that misses 1 ({', '.join(off[:5])}{'...' if len(off) > 5 else ''}). Lowest ranking score inside a group: {worst[0]} with AUC {worst[1][0][0]:.3f}.", "4. Subgroups")

# %%
pos_auc = {}
for nm, m in [("positives", C.positive == 1), ("negatives", C.positive == 0)]:
    mm = m.values; pos_auc[nm] = [auc(yv[mm], P[k_][mm], wv[mm]) for k_ in ["points score", "logistic, Door", "boosted, Queue"]]
Ln = L[L.positive == 0]; mneg = GBM(PEOPLE + ["pneumonia", "hospitalized", "admit_delay"], leaves=leaves, rounds=rounds).fit(Ln, Ln.y.values, Ln.w.values)
pneg = mneg.predict(C); m1 = (C.positive == 1).values; nc_auc = auc(yv[m1], pneg[m1], wv[m1])
fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(3)
ax.bar(x - .2, pos_auc["positives"], .4, color=RED, label="people who tested positive"); ax.bar(x + .2, pos_auc["negatives"], .4, color=BLUE, label="people who tested negative"); ax.set_xticks(x); ax.set_xticklabels(["points score", "logistic, Door", "boosted, Queue"]); ax.set_ylim(.5, 1); ax.set_ylabel("AUC"); ax.legend(fontsize=8)
R["EXAM AUC boosted Queue on positives"] = float(pos_auc["positives"][2]); R["EXAM AUC boosted Queue on negatives"] = float(pos_auc["negatives"][2]); R["EXAM negative-control AUC (trained on negatives, scored on positives)"] = float(nc_auc)
rep.fig(fig, "exam_by_test_result", f"Boosted Queue scores AUC {pos_auc['positives'][2]:.3f} on positives and {pos_auc['negatives'][2]:.3f} on negatives. A model trained only on negatives and scored on exam positives reaches {nc_auc:.3f}, so most of the ranking skill carries over to people with the other test result.", "4. Subgroups")

# %% [markdown]
# ## 6. Use of the score: who should get a bed or a call?
# **Why:** a risk score is only worth something if it changes a decision. Two views, with the assumptions written out: (a) *capture curve*: if only a share of people can get close follow-up, what share of deaths is among them; (b) *decision curve*: for a flag at risk cut-off t, net benefit = (true flags - false flags x t/(1-t)) / people. The cut-off t is how many wrong flags one right flag is worth (t = 0.05 means one right flag is worth 19 wrong ones). Flag-everyone and flag-nobody are the comparison lines.

# %%
fig, ax = plt.subplots(figsize=(7, 4.5)); fr = np.linspace(.01, 1, 100)
for n_, col in [("age 60 or over", GOLD), ("points score", GREEN), ("logistic, Door", GREY), ("boosted, Queue", RED)]:
    ax.plot(fr, [top_capture(yv, P[n_] + 1e-9 * np.random.RandomState(0).rand(len(yv)), wv, f) for f in fr], color=col, label=n_)
ax.plot([0, 1], [0, 1], color="k", lw=.6, label="random"); ax.set_xlabel("share of people given close follow-up (highest scores first)"); ax.set_ylabel("share of 14-day deaths among them"); ax.legend(fontsize=8)
cap = {f: top_capture(yv, P["boosted, Queue"] + 1e-9 * np.random.RandomState(0).rand(len(yv)), wv, f) for f in (.05, .1, .2)}
for f, v in cap.items(): R[f"EXAM share of deaths in riskiest {int(f*100)}%"] = float(v)
rep.fig(fig, "exam_capture_curve", f"The riskiest 5% hold {cap[.05]:.0%} of 14-day deaths, the riskiest 10% hold {cap[.1]:.0%} and the riskiest 20% hold {cap[.2]:.0%} with the boosted Queue model.", "5. Using the score")
def net_benefit(p, t):
    flag = p >= t; tp = np.sum(wv * yv * flag) / wv.sum(); fp = np.sum(wv * (1 - yv) * flag) / wv.sum(); return tp - fp * t / (1 - t)
ts = np.linspace(.005, .30, 60); prev = np.average(yv, weights=wv)
fig, ax = plt.subplots(figsize=(7.5, 4.3))
for n_, col in [("age 60 or over", GOLD), ("points score", GREEN), ("boosted, Queue", RED)]:
    p_ = P[n_] if n_ != "age 60 or over" else np.where(C.EDAD.values >= 60, np.average(yv[C.EDAD.values >= 60], weights=wv[C.EDAD.values >= 60]), np.average(yv[C.EDAD.values < 60], weights=wv[C.EDAD.values < 60]))
    ax.plot(ts, [net_benefit(p_, t) for t in ts], color=col, label=n_)
ax.plot(ts, [prev - (1 - prev) * t / (1 - t) for t in ts], color=GREY, ls="--", label="flag everyone"); ax.axhline(0, color="k", lw=.8, label="flag nobody"); ax.set_ylim(-.005, prev * 1.1); ax.set_xlabel("risk cut-off t"); ax.set_ylabel("net benefit per person"); ax.legend(fontsize=8)
nbq = np.array([net_benefit(P["boosted, Queue"], t) for t in ts]); nbp = np.array([net_benefit(P["points score"], t) for t in ts]); win = float(np.mean(nbq > nbp))
R["EXAM share of cut-offs where boosted Queue beats points score in net benefit"] = win
rep.fig(fig, "exam_decision_curve", f"Across cut-offs from {ts[0]:.1%} to {ts[-1]:.0%}, the boosted Queue model has higher net benefit than the points score at {win:.0%} of the cut-offs. At t = 5% its net benefit is {net_benefit(P['boosted, Queue'], .05):.4f} per person against {net_benefit(P['points score'], .05):.4f}.", "5. Using the score")

# %% [markdown]
# ## 7. The clock in the exam: what the naive label shows for late rows
# **Why:** this section scores nothing. It shows by symptom day what share of exam rows have a death date, which is what a naive evaluation would use for the whole exam.

# %%
byday = exam.groupby("onset").agg(n=("dead", "size"), dead=("dead", "mean"), fu=("fu", "median"), pred=("onset", lambda s: 0)); byday["pred"] = pd.Series(pn, index=exam.index).groupby(exam.onset).mean()
byday = byday[byday.n >= 300]
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(byday.index, byday.dead, "o-", color=RED, label="share with a death date"); ax.plot(byday.index, byday.pred, "s-", color=BLUE, label="model's mean 14-day risk"); ax.axvline(COHORT_END, color="k", ls="--", lw=.8); ax.set_ylabel("share of people"); ax.legend(fontsize=8); ax.tick_params(axis="x", rotation=30)
first, last = byday.dead.iloc[0], byday.dead.iloc[-1]; R["exam naive death share first exam day"] = float(first); R["exam naive death share last scored day"] = float(last)
rep.fig(fig, "exam_death_dates_by_onset_day", f"From {byday.index[0]:%d %b} to {byday.index[-1]:%d %b} the share with a death date falls from {first:.2%} to {last:.2%} while the model's mean 14-day risk goes from {byday.pred.iloc[0]:.2%} to {byday.pred.iloc[-1]:.2%} (the crowd changes a little as well). Each later day has had less time to collect deaths. Dashed line: end of the scored cohort.", "3. The usual way against the clock")
fu_ = exam.groupby("onset").fu.median().loc[byday.index]
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.plot(fu_.index, fu_.values, "o-", color=GOLD); ax.axhline(14, color=GREY, ls="--"); ax.set_ylabel("median days between onset and record day"); ax.tick_params(axis="x", rotation=30)
R["exam median follow-up first day"] = float(fu_.iloc[0]); R["exam median follow-up last day"] = float(fu_.iloc[-1])
rep.fig(fig, "exam_follow_up_by_onset_day", f"Median follow-up goes from {fu_.iloc[0]:.0f} days (symptoms on {fu_.index[0]:%d %b}) to {fu_.iloc[-1]:.0f} days ({fu_.index[-1]:%d %b}); the dashed line is the 14-day horizon.", "3. The usual way against the clock")

# %% [markdown]
# ## 8. What does the model use? Two methods
# **Why:** one method can mislead, so I use two. (1) **Permutation importance**: shuffle one column among exam people and see how far the AUC falls. (2) **Partial-dependence range**: slide one column across its values for everybody and see how much the average predicted risk moves (largest minus smallest).

# %%
rs = np.random.RandomState(3); cols = QUEUE; base_auc = auc(yv, P["boosted, Queue"], wv); perm = {}
for c in cols:
    v = []
    for r_ in range(5 if not SMOKE else 2):
        X = C.copy(); X[c] = rs.permutation(X[c].values); v.append(base_auc - auc(yv, mq.predict(X), wv))
    perm[c] = np.mean(v)
sub = C.sample(min(2500, len(C)), random_state=0); pdr = {}
for c in cols:
    if c in ("sector", "state"): vals = sorted(sub[c].dropna().unique())[:15]
    elif c in ("EDAD",): vals = list(range(5, 100, 10))
    elif c == "admit_delay": vals = [0, 1, 2, 4, 7]
    else: vals = [0.0, 1.0]
    m_ = []
    for v_ in vals:
        X = sub.copy(); X[c] = v_; m_.append(np.average(mq.predict(X), weights=sub.w))
    pdr[c] = max(m_) - min(m_)
nm_ = {"EDAD": "age", "male": "male", "pregnant": "pregnant", "pneumonia": "pneumonia", "hospitalized": "kept in hospital", "admit_delay": "days to clinic", "sentinel": "sentinel clinic", "sector": "sector", "state": "state", "positive": "test positive", "DIABETES": "diabetes", "EPOC": "COPD", "ASMA": "asthma", "INMUSUPR": "immune suppression", "HIPERTENSION": "high blood pressure", "OTRA_COM": "other illness", "CARDIOVASCULAR": "heart and vessels", "OBESIDAD": "obesity", "RENAL_CRONICA": "chronic kidney", "TABAQUISMO": "smoking"}
pm = pd.Series(perm).sort_values(); pd_ = pd.Series(pdr).reindex(pm.index)
fig, axs = plt.subplots(1, 2, figsize=(11, 5.5)); axs[0].barh([nm_[c] for c in pm.index], pm.values, color=BLUE); axs[0].set_xlabel("AUC lost when the column is shuffled"); axs[1].barh([nm_[c] for c in pm.index], pd_.values, color=GREEN); axs[1].set_xlabel("range of average predicted risk across the column's values"); axs[1].set_yticklabels([])
from scipy.stats import spearmanr
rho = spearmanr(pm.values, pd_.values).correlation; R["importance rank correlation between the two methods"] = float(rho)
for c in cols: R[f"permutation AUC loss: {nm_[c]}"] = float(perm[c])
top3p = [nm_[c] for c in pm.index[::-1][:3]]; top3d = [nm_[c] for c in pd_.sort_values().index[::-1][:3]]
rep.fig(fig, "exam_importance_two_methods", f"Shuffling ranks {', '.join(top3p)} first; the partial-dependence range ranks {', '.join(top3d)} first. Rank correlation between the two methods is {rho:.2f}. The test result is worth {perm['positive']:+.4f} AUC when shuffled.", "6. Interpretation")
lg = Logit(DOOR).fit(L, L.y.values, L.w.values); cf = lg.coef(); cf = cf.drop("age2", errors="ignore")
orr = np.exp(cf).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 5)); ax.barh([nm_.get(c, c) for c in orr.index], orr.values - 1, left=1, color=[RED if v > 1 else BLUE for v in orr.values]); ax.axvline(1, color="k", lw=.8); ax.set_xlabel("odds multiplier per one standard deviation of the column (logistic Door)")
R["odds multiplier per SD, age"] = float(orr.get("EDAD", np.nan)); R["odds multiplier per SD, hospital"] = float(orr.get("hospitalized", np.nan))
rep.fig(fig, "exam_logistic_odds", f"In the logistic Door model one standard deviation more age multiplies the odds of death by {orr.get('EDAD', np.nan):.2f} (a separate square term bends the curve), being kept in hospital by {orr.get('hospitalized', np.nan):.2f} and pneumonia by {orr.get('pneumonia', np.nan):.2f}.", "6. Interpretation")
R["notebook 3 seconds"] = float(time.time() - t0)
