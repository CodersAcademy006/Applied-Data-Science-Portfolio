# %% [markdown]
# # ACS PUMS, part 3: the final exam, fairness slices and what the model learned
#
# **The exam.** About 20% of households were set aside before any plot or model saw them. Models from notebook 2 were frozen and cached. This notebook scores them on the exam households once. No setting changes after this point.
#
# **Error bars.** Every number gets two kinds of range: the 80 replicate weights (how much the answer would move with a different survey sample) and a 200-draw household bootstrap (how much it moves if households are redrawn). They should roughly agree.
#
# **Fairness slices.** For each group of workers I report the typical miss (MAE) and the average signed miss (bias: actual minus predicted, so a negative number means the model guesses too high). Ranges come from the replicate weights, and groups with fewer than 40 exam rows are skipped with a note.
#
# **Interpretation.** Two independent methods: permutation importance (shuffle a block of columns and watch the error grow) and SHAP (each column's push on each prediction). If both rank the blocks alike, I trust the ranking more. Partial dependence is done by hand: set one column to each value on a grid and average the predictions.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from scipy.stats import spearmanr
from reportkit import Report, stage
from data import load_raw, split_exam, SMOKE
import survey as S
from plots import errbar
from features import prepare, wage_workers, GROUPS, EDUC_NAMES
from models import wmetrics
rep = Report("/tmp/acs_smoke" if SMOKE else PROJ)
bundle = joblib.load(rep.dir / "cache" / "models.joblib")
final, ridge, base = bundle["final"], bundle["ridge"], bundle["baseline"]; cols = bundle["cols"]
w_all, _, _ = wage_workers(prepare(load_raw()))
_dev_unused, ex = split_exam(w_all); ex = ex.reset_index(drop=True); del _dev_unused
y, wt = ex.y.to_numpy(), ex.PWGTP.to_numpy(float); Wx = S.weights_matrix(ex); HH = ex.SERIALNO.to_numpy()
NB = 200; SEC = "Final exam"
print(f"exam workers {len(ex):,} in {ex.SERIALNO.nunique():,} households; model uses {len(cols)} columns; sex and race inside the model: {bundle['aware']}")

# %% [markdown]
# ## 1. The exam score, opened once

# %%
P = {"best one-line rule": base.predict(ex), "Ridge": ridge.predict(ex), "Boosting (final)": final.predict(ex[cols])}
def vec_explained(e, W):
    ybar = (y @ W) / W.sum(0); var = (((y[:, None] - ybar) ** 2) * W).sum(0) / W.sum(0); mse = ((e ** 2) @ W) / W.sum(0); return 1 - mse / var
def vec_mae(e, W): return (np.abs(e) @ W) / W.sum(0)
ex_res = {}
for k, p in P.items():
    e = y - p; ex_res[k] = {"explained": vec_explained(e, Wx), "mae": vec_mae(e, Wx)}
tab = pd.DataFrame({k: {"explained": S.summ(v["explained"])[0], "lo": S.summ(v["explained"])[2], "hi": S.summ(v["explained"])[3], "mae": S.summ(v["mae"])[0], "mae_lo": S.summ(v["mae"])[2], "mae_hi": S.summ(v["mae"])[3]} for k, v in ex_res.items()}).T
print(tab.round(4))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), layout="constrained"); cl = ["#bab0ac", "#72b7b2", "#4c78a8"]
ax[0].barh(tab.index, tab.explained, xerr=[np.clip(tab.explained - tab.lo, 0, None), np.clip(tab.hi - tab.explained, 0, None)], color=cl, capsize=3); ax[0].set_xlabel("share of pay spread explained (90% range)")
ax[1].barh(tab.index, tab.mae, xerr=[np.clip(tab.mae - tab.mae_lo, 0, None), np.clip(tab.mae_hi - tab.mae, 0, None)], color=cl, capsize=3); ax[1].set_xlabel("typical miss, log points (90% range)")
fm = tab.loc["Boosting (final)"]; bl = tab.loc["best one-line rule"]
rep.fig(fig, "exam_scores", f"On the exam the final model explains {fm.explained:.3f} of the spread (90% range {fm.lo:.3f} to {fm.hi:.3f}) with a typical miss of {fm.mae:.3f} log points, against {bl.explained:.3f} and {bl.mae:.3f} for '{bundle['baseline_name']}'. The ranges {'do not overlap' if fm.lo > bl.hi else 'overlap'}.", SEC)
for k in ("explained", "mae"): rep.result(f"EXAM {k}, final model", float(tab.loc["Boosting (final)", k]))
rep.result("EXAM explained, best baseline rule", float(bl.explained)); rep.result("EXAM explained, final model range low", float(fm.lo)); rep.result("EXAM explained, final model range high", float(fm.hi))
rep.result("exam workers", len(ex))

# %%
# household bootstrap of the gain over the baseline
codes = np.unique(HH, return_inverse=True)[1]; k = codes.max() + 1; rng = np.random.default_rng(0)
agg = lambda v: np.bincount(codes, weights=v, minlength=k)
sw, swy, swy2 = agg(wt), agg(wt * y), agg(wt * y * y); e_f, e_b = y - P["Boosting (final)"], y - P["best one-line rule"]; sf, sb = agg(wt * e_f ** 2), agg(wt * e_b ** 2)
dr = rng.integers(0, k, size=(NB, k)); T = lambda a: a[dr].sum(1)
var_b = T(swy2) / T(sw) - (T(swy) / T(sw)) ** 2
gain = (1 - (T(sf) / T(sw)) / var_b) - (1 - (T(sb) / T(sw)) / var_b)
gain_rep = ex_res["Boosting (final)"]["explained"] - ex_res["best one-line rule"]["explained"]; gr = S.summ(gain_rep)
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.hist(gain, bins=30, color="#4c78a8"); ax.axvline(gain_rep[0], color="#e45756", lw=2, label="exam gain"); ax.set_xlabel("gain in share explained over the baseline"); ax.set_ylabel("household redraws"); ax.legend(); ax.set_title("200 household redraws of the exam")
rep.fig(fig, "exam_gain_bootstrap", f"The gain over the one-line rule is {gain_rep[0]:.3f}. Household redraws give a 5th to 95th percentile of {np.percentile(gain, 5):.3f} to {np.percentile(gain, 95):.3f}; the replicate-weight range is {gr[2]:.3f} to {gr[3]:.3f}. The gain stays {'above' if np.percentile(gain, 5) > 0 else 'near'} zero in the bootstrap.", SEC)
rep.result("EXAM gain over baseline, bootstrap 5th pct", float(np.percentile(gain, 5)))

# %%
pred = P["Boosting (final)"]; e = y - pred; ae = np.abs(e)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4)); hb = ax[0].hexbin(pred, y, gridsize=40, cmap="Blues", mincnt=1); lim = [min(pred.min(), y.min()), max(pred.max(), y.max())]; ax[0].plot(lim, lim, "--", color="red"); ax[0].set_xlabel("predicted log wage"); ax[0].set_ylabel("actual log wage"); ax[0].set_title("Exam: predicted against actual"); ax[0].grid(False)
ax[1].hist(e, bins=60, weights=wt, color="#72b7b2"); ax[1].axvline(0, color="black"); ax[1].set_xlabel("actual minus predicted"); ax[1].set_title("Exam residuals")
within = np.average(ae < np.log(1.25), weights=wt) * 100
rep.fig(fig, "exam_pred_vs_actual", f"{within:.0f}% of weighted workers are predicted within 25% of their actual hourly pay. Among the 1% of workers with the largest misses, {(e[ae >= np.quantile(ae, .99)] > 0).mean() * 100:.0f}% are under-predicted (actual above predicted). The largest positive residual is {e.max():.2f} log points and the largest negative is {e.min():.2f}.", SEC)
rep.result("EXAM share within 25% of true hourly pay (%)", float(within))

# %%
wvu = {"weighted (whole state)": float(np.average(ae, weights=wt)), "unweighted (rows as sampled)": float(ae.mean())}
rr = S.summ(vec_mae(e, Wx))
fig, ax = plt.subplots(figsize=(6.5, 3.2)); ax.barh(list(wvu), list(wvu.values()), color=["#4c78a8", "#f58518"]); ax.set_xlabel("typical miss on the exam, log points"); ax.set_title("Same model, two ways of counting")
rep.fig(fig, "weighted_vs_unweighted_exam", f"The typical miss is {wvu['weighted (whole state)']:.4f} when counting people as the survey weights say and {wvu['unweighted (rows as sampled)']:.4f} when counting rows. The difference is {abs(wvu['weighted (whole state)'] - wvu['unweighted (rows as sampled)']):.4f}, against a weighted standard error of {rr[1]:.4f}.", SEC)

# %% [markdown]
# ## 2. Fairness slices
# For every grouping I show the typical miss and the bias with 90% ranges. A group whose bias range excludes zero is a group where the model is systematically too high or too low.

# %%
def slice_fig(label_col, name, title, order=None, min_n=40, figsize=(10.5, 3.6)):
    lab = ex[label_col].astype(str).to_numpy()
    a = S.group_stat(ae, lab, Wx, "mean", min_n=min_n); b = S.group_stat(e, lab, Wx, "mean", min_n=min_n)
    if order: a = sorted(a, key=lambda r: order.index(r["group"]) if r["group"] in order else 99); b = sorted(b, key=lambda r: order.index(r["group"]) if r["group"] in order else 99)
    fig, ax = plt.subplots(1, 2, figsize=figsize, layout="constrained"); errbar(ax[0], [f"{r['group']} (n={r['n']:,})" for r in a], a, color="#f58518"); ax[0].set_xlabel("typical miss (MAE)"); ax[0].set_title("How big are the misses?")
    errbar(ax[1], [r["group"] for r in b], b, color="#4c78a8"); ax[1].axvline(0, color="black", lw=.8); ax[1].set_xlabel("bias: actual minus predicted"); ax[1].set_title("Which way do they lean?"); fig.suptitle(title, fontweight="bold")
    return fig, a, b
fig, a, b = slice_fig("sex", "sex", "Exam errors by sex", figsize=(10.5, 2.8))
bm_ = {r["group"]: r for r in b}; am_ = {r["group"]: r for r in a}
rep.fig(fig, "fairness_sex", f"Typical miss: men {am_['Men']['est']:.3f}, women {am_['Women']['est']:.3f}. Bias (negative means the model guesses too high): men {bm_['Men']['est']:+.3f} (range {bm_['Men']['lo']:+.3f} to {bm_['Men']['hi']:+.3f}), women {bm_['Women']['est']:+.3f} (range {bm_['Women']['lo']:+.3f} to {bm_['Women']['hi']:+.3f}). {'Both bias ranges include zero.' if all(r['lo'] <= 0 <= r['hi'] for r in b) else 'At least one bias range excludes zero.'}", "Fairness")
# difference of bias between women and men, with a range
isf = (ex.sex == "Women").to_numpy(); bw = (e @ (Wx * isf[:, None])) / (Wx * isf[:, None]).sum(0); bmn = (e @ (Wx * ~isf[:, None])) / (Wx * ~isf[:, None]).sum(0); dsum = S.summ(bw - bmn)
rep.result("EXAM bias women minus men (log points)", float(dsum[0])); rep.result("EXAM bias women minus men, range low", float(dsum[2])); rep.result("EXAM bias women minus men, range high", float(dsum[3]))
mae_w = (ae @ (Wx * isf[:, None])) / (Wx * isf[:, None]).sum(0); mae_m = (ae @ (Wx * ~isf[:, None])) / (Wx * ~isf[:, None]).sum(0); dmae = S.summ(mae_w - mae_m)
fig, ax = plt.subplots(figsize=(6, 2.8)); ax.errorbar([dsum[0], dmae[0]], [1, 0], xerr=[[max(dsum[0] - dsum[2], 0), max(dmae[0] - dmae[2], 0)], [max(dsum[3] - dsum[0], 0), max(dmae[3] - dmae[0], 0)]], fmt="o", color="#e45756", capsize=4); ax.axvline(0, color="black", lw=.8); ax.set_yticks([1, 0]); ax.set_yticklabels(["bias gap", "miss-size gap"]); ax.set_xlabel("women minus men, 90% range"); ax.set_title("Is the model worse for women?")
rep.fig(fig, "fairness_sex_gap", f"The bias is {dsum[0]:+.3f} for women relative to men (range {dsum[2]:+.3f} to {dsum[3]:+.3f}) and the typical miss differs by {dmae[0]:+.3f} (range {dmae[2]:+.3f} to {dmae[3]:+.3f}). {'Both ranges include zero, so the data show no sex difference larger than sampling noise.' if dsum[2] <= 0 <= dsum[3] and dmae[2] <= 0 <= dmae[3] else 'At least one range excludes zero, so there is a difference larger than sampling noise.'}", "Fairness")

# %%
fig, a, b = slice_fig("race_eth", "race", "Exam errors by race and ethnicity", figsize=(11, 3.4))
bm_ = {r["group"]: r for r in b}; flagged = [g for g, r in bm_.items() if r["lo"] > 0 or r["hi"] < 0]
rep.fig(fig, "fairness_race", f"Typical miss runs from {min(r['est'] for r in a):.3f} to {max(r['est'] for r in a):.3f} across {len(a)} groups. Bias ranges exclude zero for: {', '.join(flagged) if flagged else 'no group'}. " + "; ".join(f"{g} {r['est']:+.3f}" for g, r in bm_.items()) + ".", "Fairness")
ref = "White"; ref_v = None
if ref in set(ex.race_eth.astype(str)):
    mref = (ex.race_eth.astype(str) == ref).to_numpy(); bref = (e @ (Wx * mref[:, None])) / (Wx * mref[:, None]).sum(0); rows = []
    for g in sorted(set(ex.race_eth.astype(str)) - {ref}):
        mk = (ex.race_eth.astype(str) == g).to_numpy()
        if mk.sum() < 40: print("  skipped", g, "only", int(mk.sum()), "rows"); continue
        bg = (e @ (Wx * mk[:, None])) / (Wx * mk[:, None]).sum(0); est, s_, lo, hi = S.summ(bg - bref); rows.append({"group": g, "est": est, "lo": lo, "hi": hi})
    fig, ax = plt.subplots(figsize=(6.5, 3)); errbar(ax, [r["group"] for r in rows], rows, color="#e45756"); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("bias difference from White workers, 90% range"); ax.set_title("Bias gap against White workers")
    far = [r["group"] for r in rows if r["lo"] > 0 or r["hi"] < 0]
    rep.fig(fig, "fairness_race_gap", ("; ".join(f"{r['group']} {r['est']:+.3f} (range {r['lo']:+.3f} to {r['hi']:+.3f})" for r in rows) if rows else "No other race group had 40 exam rows") + f". Ranges excluding zero: {', '.join(far) if far else 'none'}.", "Fairness")
    rep.result("EXAM groups with bias different from White workers", ", ".join(far) if far else "none")

# %%
cell = (ex.sex.astype(str) + " | " + ex.race_eth.astype(str)).to_numpy(); bc = sorted(S.group_stat(e, cell, Wx, "mean", min_n=40), key=lambda r: r["est"])
fig, ax = plt.subplots(figsize=(8, 4.2)); errbar(ax, [f"{r['group']} (n={r['n']})" for r in bc], bc, color="#b279a2"); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("bias: actual minus predicted, 90% range"); ax.set_title("Intersection slices: sex and race together")
rep.fig(fig, "fairness_intersection", f"Across {len(bc)} sex-by-race cells with at least 40 exam workers, bias runs from {bc[0]['est']:+.3f} ({bc[0]['group']}) to {bc[-1]['est']:+.3f} ({bc[-1]['group']}). {sum(r['lo'] > 0 or r['hi'] < 0 for r in bc)} cells have a range that excludes zero; with {len(bc)} cells, about {len(bc) * 0.1:.1f} would do so by chance alone.", "Fairness")
fig, ax = plt.subplots(figsize=(6.5, 3.8)); cal_s = {}
for sxn, col in (("Men", "#4c78a8"), ("Women", "#e45756")):
    mk = (ex.sex == sxn).to_numpy(); pb = pd.qcut(pred[mk], 8, labels=False, duplicates="drop")
    cal_s[sxn] = np.array([(np.average(pred[mk][pb == q], weights=wt[mk][pb == q]), np.average(y[mk][pb == q], weights=wt[mk][pb == q])) for q in sorted(set(pb))])
    ax.plot(cal_s[sxn][:, 0], cal_s[sxn][:, 1], "o-", color=col, label=sxn)
lim = ax.get_xlim(); ax.plot(lim, lim, "--", color="grey"); ax.set_xlabel("average predicted log wage (octile of prediction)"); ax.set_ylabel("average actual log wage"); ax.legend(); ax.set_title("Calibration by sex")
off = {s: np.abs(v[:, 1] - v[:, 0]).max() for s, v in cal_s.items()}
rep.fig(fig, "calibration_by_sex", f"The largest distance from the diagonal is {off['Men']:.3f} log points for men and {off['Women']:.3f} for women, so the model is {'about equally' if abs(off['Men'] - off['Women']) < 0.03 else 'unequally'} well calibrated for the two groups.", "Fairness")

# %%
act = {s: np.average(y[(ex.sex == s).to_numpy()], weights=wt[(ex.sex == s).to_numpy()]) for s in ("Men", "Women")}
prd = {s: np.average(pred[(ex.sex == s).to_numpy()], weights=wt[(ex.sex == s).to_numpy()]) for s in ("Men", "Women")}
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.bar(["actual gap", "predicted gap"], [(act["Women"] - act["Men"]) * 100, (prd["Women"] - prd["Men"]) * 100], color=["#bab0ac", "#4c78a8"]); ax.set_ylabel("women minus men, average log wage x100"); ax.set_title("Does the model reproduce the pay gap?")
ga, gp = act["Women"] - act["Men"], prd["Women"] - prd["Men"]
rep.fig(fig, "predicted_vs_actual_gap", f"On the exam the actual average gap is {ga * 100:.1f} log points and the model predicts {gp * 100:.1f}, which is {gp / ga * 100:.0f}% of the actual gap. {'The model reproduces most of the gap using job and hours columns alone.' if bundle['aware'] is False and gp / ga > .5 else 'The model reproduces part of the gap.'}", "Fairness")
rep.result("EXAM predicted share of actual sex gap (%)", float(gp / ga * 100))

# %%
for col_, name, order in (("age_band", "age", ["25-34", "35-44", "45-54", "55-64"]),):
    fig, a, b = slice_fig(col_, name, "Exam errors by age band", order=order, figsize=(10.5, 2.8))
    rep.fig(fig, "errors_by_age", f"The typical miss is {min(r['est'] for r in a):.3f} to {max(r['est'] for r in a):.3f} across age bands. Bias ranges exclude zero for: {', '.join(r['group'] for r in b if r['lo'] > 0 or r['hi'] < 0) or 'none'}.", "Fairness")
ex["educ_name"] = [EDUC_NAMES[int(i)] for i in ex.educ]
fig, a, b = slice_fig("educ_name", "educ", "Exam errors by education", order=EDUC_NAMES, figsize=(11, 3.8))
rep.fig(fig, "errors_by_education", f"The typical miss runs from {min(r['est'] for r in a):.3f} to {max(r['est'] for r in a):.3f} across education groups; bias (actual minus predicted) runs from {min(r['est'] for r in b):+.3f} ({min(b, key=lambda r: r['est'])['group']}) to {max(r['est'] for r in b):+.3f} ({max(b, key=lambda r: r['est'])['group']}); negative means the model guesses too high.", "Fairness")
fig, a, b = slice_fig("occ_group", "occ", "Exam errors by occupation group", figsize=(11, 6.5))
rep.fig(fig, "errors_by_occupation", f"Hardest occupation group: {max(a, key=lambda r: r['est'])['group']} (miss {max(r['est'] for r in a):.3f}); easiest: {min(a, key=lambda r: r['est'])['group']} ({min(r['est'] for r in a):.3f}). {sum(r['lo'] > 0 or r['hi'] < 0 for r in b)} of {len(b)} groups have a bias range that excludes zero.", "Fairness")

# %% [markdown]
# ## 3. What did the model learn?
# Both methods use a random 2,000 exam rows to stay quick. Blocks of columns that carry the same information (age and age squared) move together.

# %%
rng = np.random.default_rng(1); sub = ex.iloc[rng.choice(len(ex), min(2000, len(ex)), replace=False)].reset_index(drop=True); ys, ws = sub.y.to_numpy(), sub.PWGTP.to_numpy(float)
blocks = {g: [c for c in cs if c in cols] for g, cs in GROUPS.items()}; blocks = {g: cs for g, cs in blocks.items() if cs}
base_mae = np.average(np.abs(ys - final.predict(sub[cols])), weights=ws); perm = {}
with stage("permutation importance", 300):
    for g, cs in blocks.items():
        inc = []
        for r in range(3):
            Xp = sub[cols].copy(); idx = np.random.default_rng(10 + r).permutation(len(sub)); shuf = sub[cs].iloc[idx].reset_index(drop=True)
            for c in cs: Xp[c] = shuf[c]
            inc.append(np.average(np.abs(ys - final.predict(Xp)), weights=ws) - base_mae)
        perm[g] = (np.mean(inc), np.std(inc))
pdf = pd.DataFrame(perm, index=["m", "sd"]).T.sort_values("m")
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.barh(pdf.index, pdf.m, xerr=pdf.sd, color="#4c78a8", capsize=3); ax.set_xlabel("increase in typical miss when the block is shuffled (3 repeats)"); ax.set_title("Permutation importance by block")
rep.fig(fig, "permutation_importance", f"Shuffling '{pdf.index[-1]}' raises the typical miss by {pdf.m.iloc[-1]:.3f}, the most of any block; '{pdf.index[-2]}' is next at {pdf.m.iloc[-2]:.3f}. The least important block is '{pdf.index[0]}' at {pdf.m.iloc[0]:+.3f}.", "Interpretation")

# %%
import shap
with stage("shap", 300):
    expl = shap.TreeExplainer(final.m_); sv = expl.shap_values(sub[cols])
shap_block = pd.Series({g: np.abs(sv[:, [cols.index(c) for c in cs]]).mean(0).sum() for g, cs in blocks.items()}).sort_values()
plt.figure(figsize=(8, 5)); shap.summary_plot(sv, sub[cols], show=False, max_display=12, plot_size=None); fig = plt.gcf(); fig.suptitle("SHAP summary: push of each column on the log wage prediction", y=1.0, fontweight="bold")
top_col = cols[int(np.abs(sv).mean(0).argmax())]
rep.fig(fig, "shap_summary", f"The column with the largest average push is '{top_col}' ({np.abs(sv).mean(0).max():.3f} log points on average). Each dot is one worker: colour shows the column value, position shows whether it pushes the prediction up or down.", "Interpretation")
common = [g for g in pdf.index if g in shap_block.index]; rho = spearmanr(pdf.loc[common, "m"], shap_block[common]).statistic
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.barh(shap_block.index, shap_block.values, color="#54a24b"); ax.set_xlabel("sum of mean absolute SHAP over the block's columns"); ax.set_title("SHAP importance by block")
rep.fig(fig, "shap_blocks", f"SHAP ranks '{shap_block.index[-1]}' first and '{shap_block.index[0]}' last. The ranking of blocks agrees with permutation importance at Spearman correlation {rho:.2f} over {len(common)} blocks; the top block is {'the same' if shap_block.index[-1] == pdf.index[-1] else 'different'} in the two methods.", "Interpretation")
rep.result("importance agreement, permutation vs SHAP (Spearman)", float(rho))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6)); colr = np.where(sub.sex == "Women", "#e45756", "#4c78a8")
for a_, c in zip(ax, ("AGEP", "WKHP")): a_.scatter(sub[c], sv[:, cols.index(c)], c=colr, s=6, alpha=.6); a_.axhline(0, color="black", lw=.6); a_.set_xlabel(c); a_.set_ylabel("SHAP value (log points)")
ax[0].set_title("Age (red = women, blue = men)"); ax[1].set_title("Usual weekly hours")
ia = sv[:, cols.index("AGEP")]; ag = sub.AGEP.to_numpy()
rep.fig(fig, "shap_dependence", f"The age push is {ia[ag <= 30].mean():+.3f} on average for people 30 or younger and {ia[(ag >= 45) & (ag <= 55)].mean():+.3f} for ages 45 to 55 (log points). Hours show a step near full-time: average push {sv[:, cols.index('WKHP')][sub.WKHP.to_numpy() >= 35].mean():+.3f} at 35 or more hours against {sv[:, cols.index('WKHP')][sub.WKHP.to_numpy() < 35].mean():+.3f} below.", "Interpretation")

# %% [markdown]
# ## 4. Partial dependence, by hand
# For each grid value I set the column to that value for every worker in the 2,000-row sample, predict, and take the weighted average. Men and women are averaged separately so the lines can be compared.

# %%
def pdp(col, grid, mask, extra=None):
    out = []
    for v in grid:
        X = sub.loc[mask, cols].copy(); X[col] = v
        if extra: X[extra[0]] = extra[1](v)
        out.append(np.average(final.predict(X), weights=ws[mask]))
    return np.array(out)
mm, ff = (sub.sex == "Men").to_numpy(), (sub.sex == "Women").to_numpy(); fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ga_ = np.arange(25, 65, 3); pa = {s: pdp("AGEP", ga_, m, ("AGE2", lambda v: v ** 2 / 100)) for s, m in (("Men", mm), ("Women", ff))}
ge_ = np.arange(0, 7); pe = {s: pdp("educ", ge_, m) for s, m in (("Men", mm), ("Women", ff))}
gh_ = np.arange(10, 61, 5); ph = {s: pdp("WKHP", gh_, m) for s, m in (("Men", mm), ("Women", ff))}
for a_, g_, pp, t in ((ax[0], ga_, pa, "Age"), (ax[1], ge_, pe, "Education level (0 = below high school)"), (ax[2], gh_, ph, "Usual weekly hours")):
    for s, col in (("Men", "#4c78a8"), ("Women", "#e45756")): a_.plot(g_, np.exp(pp[s]), "o-", color=col, label=s)
    a_.set_xlabel(t); a_.set_ylabel("predicted hourly wage, $"); a_.legend()
pk = ga_[np.argmax(pa["Men"] + pa["Women"])]
rep.fig(fig, "partial_dependence", f"Predicted pay peaks near age {pk} (men ${np.exp(pa['Men']).max():.2f}, women ${np.exp(pa['Women']).max():.2f}). Each education step raises the prediction: from level 0 to level 6 men go from ${np.exp(pe['Men'][0]):.2f} to ${np.exp(pe['Men'][-1]):.2f} and women from ${np.exp(pe['Women'][0]):.2f} to ${np.exp(pe['Women'][-1]):.2f}. A 40-hour week is predicted to pay {np.exp(ph['Men'][6] - ph['Men'][0]):.2f} times the hourly pay of a 10-hour week for men.", "Interpretation")
fig, ax = plt.subplots(figsize=(7.5, 3.6)); gaps_ = (np.exp(pa["Men"]) - np.exp(pa["Women"])); ax.plot(ga_, gaps_, "o-", color="#b279a2"); ax.axhline(0, color="black", lw=.6); ax.set_xlabel("age"); ax.set_ylabel("predicted dollar gap, men minus women"); ax.set_title("Gap between the two partial-dependence lines for age")
rep.fig(fig, "pdp_age_gap", f"With all other columns averaged within each sex, the predicted men-minus-women gap is ${gaps_[0]:.2f} at age {ga_[0]} and ${gaps_[-1]:.2f} at age {ga_[-1]}, peaking at ${gaps_.max():.2f} at age {ga_[gaps_.argmax()]}. This gap reflects the different job mix and hours of the two groups in the sample, which the model has learned.", "Interpretation")

# %% [markdown]
# ## 5. What did not work, and limits
# * The exam is one split of one state and one year. The ranges above show survey noise but a different state could behave differently.
# * Wages exclude tips and self-employment income, and some answers were filled in by the Census (notebook 0).
# * The model predicts pay from job and hours. It describes the labour market as it is and says nothing about what pay should be.

# %%
print("figures:", rep.count())
