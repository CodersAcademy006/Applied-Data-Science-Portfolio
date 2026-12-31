# ---
# jupyter:
#   kernelspec:
#     display_name: adsp
#     language: python
#     name: adsp
# ---

# %% [markdown]
# # 03. The exam, and what a missing column would have to do
#
# The sealed 20% is opened here once. After the score, the notebook turns to the question the file cannot
# answer directly: how strong would an unrecorded trait need to be to explain the gap that is left?

# %%
import sys, pathlib, warnings
HERE = pathlib.Path.cwd().parent
sys.path[:0] = [str(HERE / "src"), str(HERE.parents[1])]
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import hmda
from plots import *
from reportkit import Report
rep = Report(HERE)
GROUPS = hmda.GROUPS

# %%
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.inspection import permutation_importance
import shap
from models import features, lgbm

full_d = hmda.load("all")
X = features(full_d)
dev, ex = np.flatnonzero(~full_d.exam.to_numpy()), np.flatnonzero(full_d.exam.to_numpy())
y = full_d.denied.to_numpy()
r = rep.res
model = lgbm(num_leaves=int(r["best leaves"]), learning_rate=float(r["best learning rate"])).fit(X.iloc[dev], y[dev])
p = model.predict_proba(X.iloc[ex])[:, 1]
e = full_d.iloc[ex].reset_index(drop=True)
ye = y[ex]
auc = roc_auc_score(ye, p)
rep.result("exam rows", int(len(ex))); rep.result("exam auc", float(auc)); rep.result("exam log loss", float(log_loss(ye, p))); rep.result("exam brier", float(brier_score_loss(ye, p)))

# %%
rng = np.random.default_rng(5)
boot = []
for _ in range(100):
    i = rng.integers(0, len(ye), len(ye)); boot.append(roc_auc_score(ye[i], p[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
rep.result("exam auc low", float(lo)); rep.result("exam auc high", float(hi))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(boot, bins=20, color=BLUE); ax.axvline(r["cv auc random folds"], color=RED, label="3-fold practice score"); ax.legend(); ax.set_xlabel("AUC on resampled exam"); ax.set_title("Exam score")
rep.fig(fig, "exam_auc", f"Exam AUC {auc:.3f} (95% range {lo:.3f} to {hi:.3f}); practice folds gave {r['cv auc random folds']:.3f} on a smaller training set.", "10. Final exam")

# %%
def calib(mask, label, ax, color):
    b = pd.qcut(p[mask], 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"p": p[mask], "y": ye[mask], "b": b}).groupby("b").mean()
    ax.plot(100 * t.p, 100 * t.y, marker="o", label=label, color=color)
fig, ax = plt.subplots(figsize=(6, 5))
calib(np.ones(len(p), bool), "all", ax, "black")
ax.plot([0, 70], [0, 70], color=GREY, ls="--"); ax.set_xlabel("predicted denial (%)"); ax.set_ylabel("actual (%)"); ax.legend(); ax.set_title("Calibration")
rep.fig(fig, "calibration", f"Average prediction {100*p.mean():.1f}% against an actual {100*ye.mean():.1f}% on the exam.", "10. Final exam")

# %%
fig, ax = plt.subplots(figsize=(6, 5))
for g, c in [("White", "black"), ("Black", RED), ("Hispanic", ORANGE), ("Asian", BLUE)]:
    calib((e.group == g).to_numpy(), g, ax, c)
ax.plot([0, 70], [0, 70], color=GREY, ls="--"); ax.set_xlabel("predicted denial (%)"); ax.set_ylabel("actual (%)"); ax.legend(); ax.set_title("Calibration by group (race is not an input)")
t = e.assign(p=p).groupby("group")[["denied", "p"]].mean()
left = 100 * (t.denied - t.p)
rep.fig(fig, "calibration_group", f"The model never sees race, yet actual denial minus predicted is {left['Black']:+.1f} points for Black, {left['Hispanic']:+.1f} for Hispanic and {left['White']:+.1f} for White applicants.", "10. Final exam")
rep.fig(barh(left.sort_values(ascending=False), "actual minus predicted (points)", "What the model leaves unexplained, by group", ORANGE, "{:+.1f}"), "model_residual",
        f"Positive means denied more often than the file suggests; the largest is {left.idxmax()} at {left.max():+.1f} points.", "10. Final exam")
rep.result("exam residual Black (points)", float(left["Black"])); rep.result("exam residual Hispanic (points)", float(left["Hispanic"]))

# %%
def by(col, title, name):
    t = e.assign(p=p).groupby(col).apply(lambda s: pd.Series({"auc": roc_auc_score(s.denied, s.p) if s.denied.nunique() > 1 else np.nan, "n": len(s)}), include_groups=False).query("n>=300").auc.sort_values(ascending=False)
    rep.fig(barh(t, "AUC", title, BLUE, "{:.3f}"), name, f"AUC ranges from {t.min():.3f} ({t.idxmin()}) to {t.max():.3f} ({t.idxmax()}).", "11. Where the model is weak")
by("group", "Exam AUC by group", "auc_group"); by("purpose", "Exam AUC by purpose", "auc_purpose"); by("loan_type", "Exam AUC by loan type", "auc_type"); by("county", "Exam AUC by county (300+ rows)", "auc_county")

# %% [markdown]
# ## Interpretation, two methods

# %%
s = rng.choice(len(ex), 8000, replace=False)
pi = permutation_importance(model, X.iloc[ex].iloc[s], ye[s], scoring="roc_auc", n_repeats=3, random_state=0)
pi = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
rep.fig(barh(pi, "AUC lost when shuffled", "Permutation importance", BLUE, "{:.3f}"), "permutation", f"Top three: {', '.join(pi.index[:3])}.", "12. What the model uses")
S = X.iloc[ex].iloc[s[:2000]]
sv = shap.TreeExplainer(model).shap_values(S)
sv = sv[1] if isinstance(sv, list) else sv
sm = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
rep.fig(barh(sm, "mean absolute SHAP (log-odds)", "SHAP", ORANGE, "{:.3f}"), "shap", f"Top three by SHAP: {', '.join(sm.index[:3])}. They share {len(set(sm.index[:3]) & set(pi.index[:3]))} of 3 with the shuffle test.", "12. What the model uses")
for col in ["lti", "income"]:
    j = list(X.columns).index(col)
    v = S[col].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.scatter(v, sv[:, j], s=6, alpha=.3, color=BLUE); ax.set_xlim(0, np.nanpercentile(v, 99)); ax.axhline(0, color="black", lw=.8); ax.set_xlabel(col); ax.set_ylabel("push towards denial"); ax.set_title(f"SHAP against {col}")
    med = np.nanmedian(v)
    rep.fig(fig, f"shap_{col}", f"{col}: average push {np.nanmean(sv[v<=med, j]):+.2f} below the median of {med:.1f} and {np.nanmean(sv[v>med, j]):+.2f} above it.", "12. What the model uses")

# %% [markdown]
# ## Does the ladder hold on the exam, and how wide is the uncertainty?
# The ranges resample whole lenders, since applications from one lender rise and fall together.

# %%
steps = [s_ for s_, _ in hmda.LADDER]
last = len(steps) - 1
dv = full_d.iloc[dev].reset_index(drop=True)
Ld = hmda.ladder(dv); Le = hmda.ladder(e)
a = 100 * Ld.query("rung==@last").set_index("group").gap; b = 100 * Le.query("rung==@last").set_index("group").gap
T = pd.DataFrame({"development 80%": a, "exam 20%": b}).loc[GROUPS]
ec = hmda.cells(e, hmda.rung_cols(last)); ew = (e.group == "White").to_numpy()
eci = {g: [] for g in GROUPS}
for w in hmda.cluster_weights(pd.factorize(e.lender)[0], 200, seed=12):
    for g in GROUPS:
        eci[g].append(100 * hmda.matched(ec, e.denied.to_numpy(float), (e.group == g).to_numpy(), ew, w)[2])
eci = {g: np.nanpercentile(v, [2.5, 97.5]) for g, v in eci.items()}
ax = T.plot.barh(figsize=(8, 4.2), color=[GREY, BLUE]); ax.invert_yaxis(); ax.set_xlabel("matched gap (points); line: exam 95% range over lenders"); ax.set_title("Matched gap on the sealed exam rows")
for i, g in enumerate(GROUPS):
    ax.plot(eci[g], [i + .13] * 2, color="black")
rep.fig(ax.figure, "exam_ladder", f"Exam matched gaps: Black {b['Black']:.1f} (range {eci['Black'][0]:.1f} to {eci['Black'][1]:.1f}; development {a['Black']:.1f}), Hispanic {b['Hispanic']:.1f} (range {eci['Hispanic'][0]:.1f} to {eci['Hispanic'][1]:.1f}; development {a['Hispanic']:.1f}).", "13. The gap, checked and bounded")
for g in ["Black", "Hispanic"]:
    rep.result(f"exam matched gap {g} (points)", float(b[g])); rep.result(f"exam matched gap {g} low", float(eci[g][0])); rep.result(f"exam matched gap {g} high", float(eci[g][1]))
    rep.result(f"development matched gap {g} (points)", float(a[g]))

# %% [markdown]
# The exam answer is smaller. The exam is also a fifth of the data, so fewer people find a twin, and those
# who do sit in the biggest cells. Two checks: how the gap and the coverage move along the ladder on all
# rows, and how the last rung moves when random slices of the data are matched on their own.

# %%
La = hmda.ladder(full_d)
fig, ax = plt.subplots(figsize=(8, 4.6))
for g, c in [("Black", RED), ("Hispanic", ORANGE), ("Asian", BLUE)]:
    t = La[La.group == g]
    ax.plot(100 * t.share, 100 * t.gap, marker="o", label=g, color=c)
    for _, row in t.iterrows():
        if row.rung in (0, 4, 5, 6):
            ax.annotate(int(row.rung), (100 * row.share, 100 * row.gap), fontsize=8, xytext=(3, 3), textcoords="offset points")
ax.invert_xaxis(); ax.set_xlabel("% of group still matched (numbers are rungs 0 to 6)"); ax.set_ylabel("gap (points)"); ax.legend(); ax.set_title("Gap against coverage, all rows")
ta = La.set_index(["group", "rung"])
rep.fig(fig, "gap_vs_coverage", f"Black: {100*ta.gap['Black', 4]:.1f} points at county level with {100*ta.share['Black', 4]:.0f}% matched, {100*ta.gap['Black', last]:.1f} at the last rung with {100*ta.share['Black', last]:.0f}%. Lower rungs cover more people and control less.", "13. The gap, checked and bounded")
for g in GROUPS:
    rep.result(f"county rung gap {g} (points)", float(100 * ta.gap[g, 4])); rep.result(f"county rung share {g}", float(ta.share[g, 4]))

# %% [markdown]
# ## How stable is the strictest rung?
# It keeps about one applicant in five, so it gets its own stress test before anything is claimed from it.
# Three checks: match 200 random slices of the rows on their own (80%, 50% and 20%, a new random seed each
# time), redo the match on all rows with 36 choices of band width, and shuffle the group labels inside every
# matched cell to see how big a gap luck alone would give. Band edges stay fixed while the rows are sliced.

# %%
yf = full_d.denied.to_numpy(float)
cell_full = hmda.cells(full_d, hmda.rung_cols(last))
cell_county = hmda.cells(full_d, hmda.rung_cols(4))
cell_no_lender = hmda.cells(full_d, [c for c in hmda.rung_cols(last) if c not in hmda.BLOCKS["+ lender"]])
cell_no_income = hmda.cells(full_d, [c for c in hmda.rung_cols(last) if c not in hmda.BLOCKS["+ income"]])
is_w = (full_d.group == "White").to_numpy()
ig_ = {g: (full_d.group == g).to_numpy() for g in GROUPS}
female, male = (full_d.sex == "Female").to_numpy(), (full_d.sex == "Male").to_numpy()
purchase, refi = [(full_d.purpose == p).to_numpy().astype(float) for p in ["Home purchase", "Refinancing"]]
denied_for = {k: ((yf == 1) & (full_d.reason == k).to_numpy()).astype(float) for k in ["No reason given", "Credit history"]}

def gap(cell, g, w=None, y=yf):
    return 100 * hmda.matched(cell, y, ig_[g], is_w, w)[2]

def one_slice(w):
    """Every quantity a claim rests on, for one set of rows (w is 1 for rows in the slice)."""
    o = {g: gap(cell_full, g, w) for g in GROUPS}
    for g in ["Black", "Hispanic"]:
        o["county " + g] = gap(cell_county, g, w)
        o["no lender " + g] = gap(cell_no_lender, g, w)
    o["no income Black"] = gap(cell_no_income, "Black", w)
    rg, rr, _, _ = hmda.matched(cell_full, yf, ig_["Black"], is_w, w)
    o["E Black"] = hmda.e_value(rg / rr)
    o["raw Black"] = gap(np.zeros(len(full_d), dtype=np.int64), "Black", w)
    o["purchase"], o["refi"] = gap(cell_full, "Black", w * purchase), gap(cell_full, "Black", w * refi)
    o["female"] = 100 * hmda.matched(cell_full, yf, female, male, w)[2]
    for k, v in denied_for.items():
        o[k] = gap(cell_full, "Black", w, v)
    return o

# The claims, each written as a yes or no that can be asked of any slice
CLAIMS = {
    "Black gap stays above zero": lambda s: s["Black"] > 0,
    "Hispanic gap stays above zero": lambda s: s["Hispanic"] > 0,
    "adding neighbourhood and lender lowers the Black county gap": lambda s: s["Black"] < s["county Black"],
    "matching removes less than half of the Black gap": lambda s: s["Black"] > s["raw Black"] / 2,
    "leaving out lender moves the Black gap more than leaving out income": lambda s: (s["no lender Black"] - s["Black"]).abs() > (s["no income Black"] - s["Black"]).abs(),
    "blank reasons carry more of the Black gap than credit history": lambda s: s["No reason given"] > s["Credit history"],
    "Black gap is bigger for refinancing than for purchase": lambda s: s["refi"] > s["purchase"],
    "Black E-value is 2 or more": lambda s: s["E Black"] >= 2,
    "women and men are within 2 points": lambda s: s["female"].abs() < 2,
}
srng = np.random.default_rng(21)
SL = {f: pd.DataFrame([one_slice((srng.permutation(len(full_d)) < f * len(full_d)).astype(float)) for _ in range(200)]) for f in [.8, .5, .2]}
holds = pd.DataFrame({f: {k: 100 * fn(s).mean() for k, fn in CLAIMS.items()} for f, s in SL.items()})
holds

# %%
whole = {g: gap(cell_full, g) for g in GROUPS}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, g, c in zip(axes, ["Black", "Hispanic"], [RED, ORANGE]):
    ax.boxplot([SL[f][g] for f in [.2, .5, .8]], tick_labels=["20%", "50%", "80%"], whis=(2.5, 97.5), showfliers=False)
    ax.axhline(whole[g], color=c, label="all rows, last rung"); ax.axhline(gap(cell_county, g), color=GREY, ls="--", label="all rows, county rung")
    ax.axhline(0, color="black", lw=.8); ax.set_title(g); ax.set_xlabel("share of rows in each slice"); ax.legend(fontsize=8)
axes[0].set_ylabel("last rung gap (points)")
rng95 = {(f, g): np.percentile(SL[f][g], [2.5, 97.5]) for f in SL for g in ["Black", "Hispanic"]}
rep.fig(fig, "gap_vs_size", "200 random slices of each size, middle 95% of the last rung gap: " + "; ".join(f"{g} {rng95[.8, g][0]:.1f} to {rng95[.8, g][1]:.1f} on 80% of rows and {rng95[.2, g][0]:.1f} to {rng95[.2, g][1]:.1f} on 20%" for g in ["Black", "Hispanic"]) + ". The exact size of this number is soft.", "13. The gap, checked and bounded")
for f in SL:
    for g in ["Black", "Hispanic"]:
        k = f"last rung {g}, {int(100*f)}% slices"
        rep.result(k + " mean", float(SL[f][g].mean())); rep.result(k + " low", float(rng95[f, g][0])); rep.result(k + " high", float(rng95[f, g][1]))
for k in CLAIMS:
    for f in SL:
        rep.result(f"holds in % of {int(100*f)}% slices: {k}", float(holds.loc[k, f]))

# %%
band = []
for qi in [5, 8, 10, 12, 15, 20]:
    for qa in [4, 6, 8, 10, 12, 16]:
        v = full_d.assign(income_band=hmda.qband(full_d.income, qi), amount_band=hmda.qband(full_d.amount, qa), lti_band=hmda.qband(full_d.lti, qa))
        c = hmda.cells(v, hmda.rung_cols(last))
        band.append({g: gap(c, g) for g in ["Black", "Hispanic"]})
band = pd.DataFrame(band)
p_luck = {}
for g in ["Black", "Hispanic"]:
    null = 100 * hmda.shuffle_null(cell_full, yf, ig_[g], is_w, draws=5000, seed=31)
    p_luck[g] = (1 + (np.abs(null) >= abs(whole[g])).sum()) / (1 + len(null))
    rep.result(f"shuffle test p-value, last rung {g}", float(p_luck[g]))
    rep.result(f"shuffle test largest luck gap {g} (points)", float(np.abs(null).max()))
    rep.result(f"band choices {g} low", float(band[g].min())); rep.result(f"band choices {g} high", float(band[g].max()))
print(band.describe(), p_luck)

# %% [markdown]
# For the headline numbers all decided applications are used.

# %%
codes = pd.factorize(full_d.lender)[0]
zero = np.zeros(len(full_d), dtype=np.int64)
point, draws, ratios = {}, {g: [] for g in GROUPS}, {g: [] for g in GROUPS}
for g in GROUPS:
    ig = (full_d.group == g).to_numpy()
    point[g] = {"raw": hmda.matched(zero, yf, ig, is_w), "matched": hmda.matched(cell_full, yf, ig, is_w)}
for w in hmda.cluster_weights(codes, 200, seed=11):
    for g in GROUPS:
        ig = (full_d.group == g).to_numpy()
        rg, rr_, gp, _ = hmda.matched(cell_full, yf, ig, is_w, w)
        draws[g].append((100 * hmda.matched(zero, yf, ig, is_w, w)[2], 100 * gp))
        ratios[g].append(rg / rr_)
ci = {g: np.nanpercentile(np.array(draws[g]), [2.5, 97.5], axis=0) for g in GROUPS}
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for i, g in enumerate(GROUPS):
    for k, (kind, c, off) in enumerate([("raw", GREY, -.15), ("matched", BLUE, .15)]):
        v = 100 * point[g][kind][2]
        ax.errorbar(v, i + off, xerr=[[v - ci[g][0, k]], [ci[g][1, k] - v]], fmt="o", color=c, label=kind if i == 0 else None)
ax.set_yticks(range(len(GROUPS)), GROUPS); ax.invert_yaxis(); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("gap to White (points), 95% range over lenders"); ax.legend(); ax.set_title("Raw and matched gap with ranges")
for g in GROUPS:
    rep.result(f"matched gap {g} (points)", float(100 * point[g]["matched"][2]))
    rep.result(f"matched gap {g} low", float(ci[g][0, 1])); rep.result(f"matched gap {g} high", float(ci[g][1, 1]))
    rep.result(f"matched share {g}", float(point[g]["matched"][3]))
    rep.result(f"raw gap all rows {g} (points)", float(100 * point[g]["raw"][2]))
rep.fig(fig, "gap_ranges", "Matched gap with 95% range: " + "; ".join(f"{g} {100*point[g]['matched'][2]:.1f} ({ci[g][0,1]:.1f} to {ci[g][1,1]:.1f})" for g in GROUPS) + ".", "13. The gap, checked and bounded")

# %%
# a share of a gap that is close to zero means nothing, so groups with a raw gap under 2 points are left out
big = [g for g in GROUPS if 100 * point[g]["raw"][2] >= 2]
kept = pd.Series({g: 100 * point[g]["matched"][2] / point[g]["raw"][2] for g in big})
rep.fig(barh(kept, "% of the raw gap still there after matching", "How much of each gap survives", BLUE, "{:.0f}%"), "survives",
        "Share of the raw gap left after matching: " + ", ".join(f"{g} {v:.0f}%" for g, v in kept.items()) + f". Asian applicants go the other way, from {100*point['Asian']['raw'][2]:.1f} to {100*point['Asian']['matched'][2]:.1f} points.", "13. The gap, checked and bounded")
for g in big:
    rep.result(f"share of gap surviving {g}", float(kept[g] / 100))

# %% [markdown]
# Where is the leftover gap? The same matching, inside one segment at a time.

# %%
def segment(col, g):
    out = {}
    for v in full_d[col].value_counts().index:
        m = (full_d[col] == v).to_numpy()
        ig = (full_d.group.to_numpy() == g) & m
        if ig.sum() >= 150:
            res_ = hmda.matched(cell_full, yf, ig, is_w & m)
            out[v] = 100 * res_[2]
    return pd.Series(out)
for col, name, title in [("purpose", "gap_purpose", "purpose"), ("loan_type", "gap_type", "loan type")]:
    t = pd.DataFrame({g: segment(col, g) for g in ["Black", "Hispanic", "Asian"]})
    ax = t.plot.barh(figsize=(8, 4), color=[RED, ORANGE, BLUE]); ax.invert_yaxis(); ax.set_xlabel("matched gap (points)"); ax.set_title(f"Matched gap by {title}")
    rep.fig(ax.figure, name, f"Black matched gap by {title}: " + ", ".join(f"{i} {v:.1f}" for i, v in t.Black.dropna().items()) + ".", "14. Where the leftover sits")
    if col == "purpose":
        h4 = t.Black
rep.result("H4 Black gap home purchase", float(h4["Home purchase"])); rep.result("H4 Black gap refinancing", float(h4["Refinancing"]))

# %% [markdown]
# The stated reason splits the leftover gap exactly: for each reason, how much more often group members were
# denied for it than their White twins. The reason is the lender's own entry and is often blank.

# %%
reason = full_d.reason.to_numpy()
den = yf == 1
R = pd.DataFrame({g: {v: 100 * hmda.matched(cell_full, (den & (reason == v)).astype(float), (full_d.group == g).to_numpy(), is_w)[2] for v in pd.unique(reason[den])} for g in GROUPS})
R = R.sort_values("Black", ascending=False)
rep.fig(heat(R, "Matched gap split by first denial reason (points)", "{:+.2f}", "RdBu_r", center=True), "gap_by_reason",
        f"Largest stated reason in the Black gap: '{R.Black.drop('No reason given').idxmax()}' ({R.Black.drop('No reason given').max():+.1f}). Largest part overall: '{R.Black.idxmax()}' ({R.Black.max():+.1f} of {R.Black.sum():.1f} points). For Hispanic applicants: '{R.Hispanic.idxmax()}' ({R.Hispanic.max():+.1f} of {R.Hispanic.sum():.1f}).", "14. Where the leftover sits")
rep.result("H3 top reason Black", str(R.Black.idxmax())); rep.result("H3 top reason Black points", float(R.Black.max()))
rep.result("credit history part Black (points)", float(R.Black["Credit history"])); rep.result("credit history part Hispanic (points)", float(R.Hispanic["Credit history"]))

# %%
sex_ref = (full_d.sex == "Male").to_numpy(); fem = (full_d.sex == "Female").to_numpy()
sx = [100 * hmda.matched(hmda.cells(full_d, hmda.rung_cols(i)), yf, fem, sex_ref)[2] for i in range(len(steps))]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(range(len(steps)), sx, marker="o", color=BLUE); ax.axhline(0, color="black", lw=.8); ax.set_xticks(range(len(steps)), steps, rotation=25, ha="right"); ax.set_ylabel("female minus male (points)"); ax.set_title("The same ladder for sex")
rep.fig(fig, "sex_ladder", f"Female minus male: {sx[0]:+.1f} points raw, {sx[-1]:+.1f} after the full match.", "14. Where the leftover sits")
rep.result("H6 matched gap female (points)", float(sx[-1]))

# %% [markdown]
# Files closed as incomplete were left out. If they are counted as denials, and if withdrawn files are too,
# do the gaps change much?

# %%
raw = hmda.raw()
variants = {"decided only": [], "+ incomplete as denied": ["File closed for incompleteness"], "+ withdrawn as denied too": ["File closed for incompleteness", "Application withdrawn by applicant"]}
B = {}
for k, extra in variants.items():
    v = hmda.prepare(raw, denied=hmda.DENIED + extra)
    c = hmda.cells(v, hmda.rung_cols(last))
    B[k] = {g: 100 * hmda.matched(c, v.denied.to_numpy(float), (v.group == g).to_numpy(), (v.group == "White").to_numpy())[2] for g in GROUPS}
B = pd.DataFrame(B).T
rep.fig(heat(B, "Matched gap under three outcome definitions", "{:.1f}"), "outcome_bounds",
        f"Black matched gap across definitions: {B.Black.min():.1f} to {B.Black.max():.1f} points; Hispanic {B.Hispanic.min():.1f} to {B.Hispanic.max():.1f}.", "15. Testing my own choices")

# %% [markdown]
# ## A missing column: how strong would it have to be?
# Think of one unrecorded yes or no trait, say "weak credit record". It produces a gap of
# (how much more common it is in the group) times (how much it raises the chance of denial).
# Every pair on the curve below would account for the whole matched gap. The dots are recorded columns compared
# across all applicants with nothing matched. They only give a feel for what sizes are ordinary: they are not shares
# of the leftover gap (some, like co-applicant, are already held fixed by the match). Reading a dot against the curve
# assumes the missing trait is as separate from the matched columns as the curve needs, and acts the same in both groups.

# %%
def trait(mask, g):
    """Extra share of the group with the trait (points) and denial rise it goes with among White applicants."""
    ig = (full_d.group == g).to_numpy()
    return 100 * (mask[ig].mean() - mask[is_w].mean()), 100 * (yf[is_w & mask].mean() - yf[is_w & ~mask].mean())
traits = {"income in lowest 30%": ((full_d.income_band >= 0) & (full_d.income_band < 3)).to_numpy(),
          "loan/income in top quarter": (full_d.lti_band >= 6).to_numpy(),
          "FHA loan": (full_d.loan_type == "FHA-insured").to_numpy(),
          "no co-applicant": (full_d.coapp == 0).to_numpy(),
          "manufactured home": (full_d.property == "Manufactured housing").to_numpy()}
for g in ["Black", "Hispanic"]:
    target = 100 * point[g]["matched"][2]
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.linspace(2, 60, 100)
    ax.plot(xs, 100 * target / xs, color=RED, lw=2, label=f"explains all {target:.1f} points")
    ax.plot(xs, 50 * target / xs, color=RED, ls="--", label="explains half")
    pts = {k: trait(m, g) for k, m in traits.items()}
    for (k, (dx, dy)), c, mk in zip(pts.items(), [BLUE, ORANGE, GREEN, "black", GREY], "osD^v"):
        if dx > 0 and dy > 0:
            ax.scatter(dx, dy, color=c, marker=mk, label=k, zorder=3)
    ax.set_xlim(0, 60); ax.set_ylim(0, 60); ax.set_xlabel(f"how much more common among {g} applicants (points)"); ax.set_ylabel("higher denial chance that goes with it (points)"); ax.legend(title="dots: recorded traits, unadjusted", fontsize=8, title_fontsize=8); ax.set_title(f"What a missing trait must do, {g}")
    best = max(pts.items(), key=lambda kv: max(kv[1][0], 0) * max(kv[1][1], 0))
    strength = max(best[1][0], 0) * max(best[1][1], 0) / 100
    need_at = target / 0.20
    rep.fig(fig, f"sensitivity_{g}", f"To explain {target:.1f} points, a trait that raises denial by 20 points must be {need_at:.0f} points more common among {g} applicants. For scale only, the largest recorded trait compared with nothing matched, {best[0]}, comes to {strength:.1f} points.", "16. The missing column")
    rep.result(f"need extra share at effect 20 ({g}, points)", float(need_at))
    rep.result(f"strongest unadjusted yardstick ({g})", f"{best[0]}: {strength:.1f} points")
    rep.result(f"times the strongest unadjusted yardstick ({g})", float(target / strength) if strength > 0 else float("nan"))

# %% [markdown]
# The E-value says the same thing with ratios, with no guess about the trait: the smallest risk ratio it
# would need both with the group and with denial.

# %%
ev = {}
for g in GROUPS:
    rg, rr_, gp, _ = point[g]["matched"]
    low = np.nanpercentile(ratios[g], 2.5)      # both rates move when lenders are resampled, so take the interval of the ratio
    ev[g] = (rg / rr_, hmda.e_value(rg / rr_), hmda.e_value(max(1.0, low)))
    rep.result(f"risk ratio low end {g}", float(low)); rep.result(f"E-value low end {g}", float(ev[g][2]))
E = pd.DataFrame(ev, index=["risk ratio", "E-value", "E-value at low end"]).T
ax = E[["E-value", "E-value at low end"]].plot.barh(figsize=(8, 4), color=[BLUE, GREY]); ax.invert_yaxis(); ax.axvline(1, color="black", lw=.8); ax.set_xlabel("E-value (1 means nothing needed)"); ax.set_title("Strength needed to remove each matched gap")
rep.fig(ax.figure, "e_values", ", ".join(f"{g} {v:.2f}" for g, v in E["E-value"].items()) + " (E-values of the matched risk ratios).", "16. The missing column")
for g in GROUPS:
    rep.result(f"matched risk ratio {g}", float(E.loc[g, "risk ratio"])); rep.result(f"E-value {g}", float(E.loc[g, "E-value"]))

# %%
xs = np.linspace(0, 40, 81); ys = np.linspace(0, 40, 81)
Xg, Yg = np.meshgrid(xs, ys)
target = 100 * point["Black"]["matched"][2]
left = target - Xg * Yg / 100
fig, ax = plt.subplots(figsize=(7.5, 5.4))
m = max(abs(left.min()), abs(left.max()))
cs = ax.contourf(Xg, Yg, left, levels=np.linspace(-m, m, 21), cmap="RdBu_r"); fig.colorbar(cs, ax=ax, label="Black gap left (points)")
ax.contour(Xg, Yg, left, levels=[0], colors="black"); ax.grid(False); ax.set_xlabel("extra share with the trait (points)"); ax.set_ylabel("rise in denial chance (points)"); ax.set_title("Gap left after an imagined trait")
rep.fig(fig, "contour", f"The black line is where the Black gap reaches zero. With 10 points extra share and a 10 point effect, {target-1:.1f} of {target:.1f} points remain.", "16. The missing column")

# %% [markdown]
# A rehearsal: hide a column we do have and see how far the gap moves. If hiding income barely moves it, a
# column of income's strength would not change the story much.

# %%
hide = {"income and loan/income": ["income_band", "lti_band"], "loan amount": ["amount_band"], "loan type": ["loan_type"], "lender": ["lender"], "county and tract": ["county", "tract_income_band", "tract_minority_band"]}
H = {}
for k, cols in hide.items():
    c = hmda.cells(full_d, [x for x in hmda.rung_cols(last) if x not in cols])
    H[k] = {g: 100 * (hmda.matched(c, yf, (full_d.group == g).to_numpy(), is_w)[2] - point[g]["matched"][2]) for g in GROUPS}
H = pd.DataFrame(H).T
rep.fig(heat(H, "Gap change when a recorded column is hidden (points)", "{:+.1f}", "RdBu_r", center=True), "hide_a_column",
        f"Hiding one recorded block changes the Black gap by at most {H.Black.abs().max():.1f} points and the Hispanic gap by at most {H.Hispanic.abs().max():.1f}.", "16. The missing column")

# %% [markdown]
# ## Verdicts

# %%
raw_b = r["raw gap all rows Black (points)"]; mat_b = r["matched gap Black (points)"]
V = {"H1 matching removes over half of the Black gap": (mat_b < raw_b / 2, f"{raw_b:.1f} to {mat_b:.1f} points"),
     "H2 lender moves the gap more than income": (abs(r["H2 lender moves gap (points, Black, leave out)"]) > abs(r["H2 income moves gap (points, Black, leave out)"]), f"leaving out lender {r['H2 lender moves gap (points, Black, leave out)']:+.1f}, income {r['H2 income moves gap (points, Black, leave out)']:+.1f}"),
     "H3 credit history carries the largest part": (r["H3 top reason Black"] == "Credit history", f"largest is {r['H3 top reason Black']} ({r['H3 top reason Black points']:+.1f})"),
     "H4 bigger for purchase than refinancing": (r["H4 Black gap home purchase"] > r["H4 Black gap refinancing"], f"purchase {r['H4 Black gap home purchase']:.1f}, refinancing {r['H4 Black gap refinancing']:.1f}"),
     "H5 E-value of 2 or more": (r["E-value Black"] >= 2, f"E-value {r['E-value Black']:.2f}"),
     "H6 women and men within 2 points": (abs(r["H6 matched gap female (points)"]) < 2, f"{r['H6 matched gap female (points)']:+.1f} points")}
# share of 80% slices giving the same answer as all rows; under 95 counts as unstable
SAME = dict(zip(V, ["matching removes less than half of the Black gap", "leaving out lender moves the Black gap more than leaving out income",
                    "blank reasons carry more of the Black gap than credit history", "Black gap is bigger for refinancing than for purchase",
                    "Black E-value is 2 or more", "women and men are within 2 points"]))
same = {}
for k, (ok, why) in V.items():
    h = holds.loc[SAME[k], .8]
    positive = k[:2] in ("H2", "H5", "H6")   # for these the claim being true means the guess held
    same[k] = h if ok == positive else 100 - h
    if k[:2] == "H3":   # the guess failed; the slices ask whether blank reasons still beat credit history
        same[k] = h
    rep.result("verdict " + k[:2], ("held" if ok else "failed") + (", unstable" if same[k] < 95 else "") + ": " + why)
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(list(V), [1] * len(V), color=[ORANGE if same[k] < 95 else GREEN if ok else RED for k, (ok, _) in V.items()]); ax.invert_yaxis(); ax.set_xticks([]); ax.grid(False)
for i, (k, (ok, why)) in enumerate(V.items()):
    ax.text(.5, i, ("held: " if ok else "failed: ") + why + f" (same answer in {same[k]:.0f}% of slices)", ha="center", va="center", color="white", fontsize=8)
ax.set_title("Guesses written in notebook 01 (orange: the answer flips between slices)")
shaky = [k[:2] for k in V if same[k] < 95]
rep.fig(fig, "verdicts", f"On all rows {sum(ok for ok, _ in V.values())} of {len(V)} guesses held. Unstable across random 80% slices (same answer in under 95%): {', '.join(shaky) or 'none'}.", "17. Summary")
rep.result("unstable verdicts", ", ".join(shaky) or "none")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4))
for i, g in enumerate(GROUPS):
    a_, b_ = 100 * point[g]["raw"][2], 100 * point[g]["matched"][2]
    ax.plot([a_, b_], [i, i], color=GREY); ax.scatter(a_, i, color=GREY, label="raw" if i == 0 else None); ax.scatter(b_, i, color=BLUE, label="matched" if i == 0 else None)
ax.set_yticks(range(len(GROUPS)), GROUPS); ax.invert_yaxis(); ax.axvline(0, color="black", lw=.8); ax.legend(); ax.set_xlabel("gap to White (points)"); ax.set_title("Raw and matched, side by side")
rep.fig(fig, "summary", "From raw to matched: " + ", ".join(f"{g} {100*point[g]['raw'][2]:.1f} to {100*point[g]['matched'][2]:.1f}" for g in GROUPS) + ".", "17. Summary")
