# %% [markdown]
# # US hospital patient ratings, part 1: audit, clean and look for patterns
#
# **The job.** Find out what drives the percent of patients giving a 9 or 10 (`top`), and how much of what we see is sampling luck. I write each **guess down before testing it**, then print a verdict computed from the data, so a wrong guess shows as wrong.
#
# **Rule.** Only the development part is used (80% of hospitals, years 2016 to 2019). The sealed hospitals and the 2020 file stay locked until notebook 3.
#
# Plain-word glossary: **top** = percent of patients giving 9 or 10 out of 10. **Standard deviation (sd)** = typical distance from the average. **Noise** = random difference that comes only from which patients happened to answer. **Binomial range** = the swing you would expect from noise alone if every patient were an independent coin flip with the hospital's own chance (this is a lower bound on noise, because real surveys also have weighting and clusters).

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, Results
import hc
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9962b"
d_all = hc.load()
dev, sealed, exam = hc.split(d_all)
t = dev.dropna(subset=["top", "n"]).copy()          # rows that have a score
mu = t.top.mean()
print("development rows with a score:", len(t), "| hospitals:", t.fid.nunique(), "| mean top:", round(mu, 2))

# %% [markdown]
# ## 1. My guesses, written before any test
# | # | Guess |
# |---|---|
# | H1 | Hospitals with few surveys swing more: the sd of `top` among hospital-years with under 150 surveys is at least 1.5 times the sd among those with over 1,500. |
# | H2 | Real differences exist: even among hospitals with over 3,000 surveys the sd of `top` is at least 1.5 times what pure sampling noise would give. |
# | H3 | Critical access hospitals (small rural ones) score at least 3 points higher than acute care hospitals. |
# | H4 | Government hospitals score at least 2 points lower than non-profit ones. |
# | H5 | State matters: the best state average is at least 8 points above the worst (states with 15+ hospitals). |
# | H6 | A higher survey response rate goes with a higher `top` (correlation above 0.10). |
# | H7 | A hospital's `top` in 2017 and 2018 (windows that share no patients) correlates above 0.80. |
# | H8 | Windows that share patients inflate the match between two files: the pair 2016 and 2017 (3 months of the same patients) correlates at least 0.03 higher than the pair 2017 and 2018 (no shared patients). |
# | H9 | The nurse-communication item ("nurses always communicated well") tracks `top` with correlation above 0.80. |
# | H10 | Of the nine questions, "quiet at night" tracks `top` least. |
# | H11 | CMS clinical comparisons (mortality, readmission, safety and more) barely relate to what patients say: the gap in average `top` between hospitals rated above and below national average is under 2 points for each. |
# | H12 | The average `top` did not drift by more than 1 point between 2016 and 2019. |
# | H13 | Bigger hospitals (more surveys) score lower: correlation between log surveys and `top` is below -0.10. |

# %% [markdown]
# ## 2. Few answers means a wobbly percentage (H1, H2)
# A **funnel plot** draws each hospital's score against how many patients answered. If only luck mattered, the dots would sit inside a funnel that narrows as answers grow. Dots outside the funnel mean real differences.

# %%
S = "1. Noise and size"
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.scatter(t.n, t.top, s=3, alpha=.25, color=BLUE)
xs = np.logspace(np.log10(25), np.log10(t.n.max()), 80)
hw = hc.funnel(mu, xs)
ax.plot(xs, mu + hw, color=RED, lw=1.4, label="95% range from sampling luck alone"); ax.plot(xs, mu - hw, color=RED, lw=1.4)
ax.axhline(mu, color=GREY, ls="--", lw=1); ax.set_xscale("log"); ax.set_xlabel("completed surveys (log scale)"); ax.set_ylabel("top: % giving 9 or 10"); ax.legend(frameon=False)
out_share = float((np.abs(t.top - mu) > hc.funnel(mu, t.n)).mean())
R["share of hospital-years outside the luck-only funnel"] = out_share
rep.fig(fig, "funnel_plot", f"{out_share*100:.0f}% of hospital-years fall outside the range that sampling luck alone would give around the national average ({mu:.1f}%), so hospitals really differ, and the funnel narrows from +-{hc.funnel(mu,50):.0f} points at 50 surveys to +-{hc.funnel(mu,3000):.1f} at 3,000.", S)

# %%
bands = pd.cut(t.n, [0, 150, 400, 1000, 1500, 3000, 1e6], labels=["<150", "150-400", "400-1000", "1000-1500", "1500-3000", ">3000"])
sd_obs = t.groupby(bands, observed=True).top.std()
noise_sd = t.groupby(bands, observed=True).apply(lambda g: np.sqrt((hc.funnel(g.top.fillna(mu), g.n) / 1.96) ** 2).pipe(lambda s: np.sqrt((s ** 2).mean())))
fig, ax = plt.subplots(figsize=(7.5, 3.8)); x = np.arange(len(sd_obs))
ax.bar(x - .2, sd_obs.values, .4, color=BLUE, label="observed sd of top"); ax.bar(x + .2, noise_sd.values, .4, color=RED, label="sd from sampling luck alone")
ax.set_xticks(x); ax.set_xticklabels(sd_obs.index); ax.set_xlabel("completed surveys behind the score"); ax.set_ylabel("percentage points"); ax.legend(frameon=False)
ratio_small = sd_obs["<150"] / t[t.n > 1500].top.std()
ratio_big = t[t.n > 3000].top.std() / noise_sd[">3000"]
R["sd ratio small vs large hospitals"] = float(ratio_small); R["sd ratio observed vs luck-only, over 3000 surveys"] = float(ratio_big)
rep.fig(fig, "sd_by_size", f"Hospitals with under 150 surveys have an sd of {sd_obs['<150']:.1f} points, those over 3,000 only {sd_obs['>3000']:.1f}; luck alone would give {noise_sd['>3000']:.1f} for the biggest group.", S)
verdict("H1 small hospitals swing at least 1.5x more than large ones", ratio_small >= 1.5, f"sd under 150 surveys = {sd_obs['<150']:.2f}, over 1,500 = {t[t.n>1500].top.std():.2f}, ratio {ratio_small:.2f}.")
verdict("H2 big hospitals still differ at least 1.5x more than luck alone gives", ratio_big >= 1.5, f"observed sd {t[t.n>3000].top.std():.2f} against {noise_sd['>3000']:.2f} from luck, ratio {ratio_big:.2f}.")

# %% [markdown]
# ## 3. Type, owner and place (H3, H4, H5)
# Averages with a 95% range (mean plus or minus 1.96 times the standard error, where the standard error treats each hospital once by averaging its years first).

# %%
S = "2. Type, owner and place"
hm = t.groupby("fid").agg(top=("top", "mean"), htype=("htype", "first"), own=("own", "first"), own_group=("own_group", "first"), state=("state", "first"), n=("n", "mean"), resp=("resp", "mean"))
def cat_plot(col, name, title, color):
    g = hm.groupby(col, observed=True).top.agg(["mean", "sem", "size"]).query("size >= 10").sort_values("mean")
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(g) + 1.2))
    ax.errorbar(g["mean"], range(len(g)), xerr=1.96 * g["sem"], fmt="o", color=color, capsize=3)
    ax.set_yticks(range(len(g))); ax.set_yticklabels([f"{i} (n={n})" for i, n in zip(g.index.astype(str), g["size"])], fontsize=8); ax.axvline(mu, color=GREY, ls="--"); ax.set_xlabel("average top (% giving 9 or 10) per hospital"); ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0)
    return fig, g
fig, gt = cat_plot("htype", "htype", "Hospital type", BLUE)
gap_cah = gt.loc["Critical Access Hospitals", "mean"] - gt.loc["Acute Care Hospitals", "mean"]; R["critical access minus acute care, points"] = float(gap_cah)
rep.fig(fig, "by_type", f"Critical access hospitals average {gt.loc['Critical Access Hospitals','mean']:.1f}% against {gt.loc['Acute Care Hospitals','mean']:.1f}% for acute care, a gap of {gap_cah:.1f} points.", S)
verdict("H3 critical access hospitals score at least 3 points higher", gap_cah >= 3, f"gap = {gap_cah:.2f} points.")
fig, go = cat_plot("own", "own", "Owner", GREEN)
gg = hm.groupby("own_group", observed=True).top.mean(); gap_gov = gg["Non-profit"] - gg["Government"]; R["non-profit minus government, points"] = float(gap_gov)
rep.fig(fig, "by_owner", f"Non-profit hospitals average {gg['Non-profit']:.1f}%, government {gg['Government']:.1f}% and for-profit {gg['For-profit']:.1f}%; the highest owner type is {go.index[-1]} ({go['mean'].iloc[-1]:.1f}%).", S)
verdict("H4 government hospitals score at least 2 points below non-profit", gap_gov >= 2, f"non-profit minus government = {gap_gov:.2f} points.")

# %%
fig, gs = cat_plot("state", "state", "State or territory (15+ hospitals)", BLUE)
gs15 = hm.groupby("state", observed=True).top.agg(["mean", "size"]).query("size >= 15")
spread = gs15["mean"].max() - gs15["mean"].min(); R["best minus worst state average, points"] = float(spread)
fig.set_size_inches(7.5, max(4, 0.22 * len(gs) + 1))
for a in fig.axes: a.tick_params(axis="y", labelsize=6)
rep.fig(fig, "by_state", f"State averages run from {gs15['mean'].idxmin()} at {gs15['mean'].min():.1f}% to {gs15['mean'].idxmax()} at {gs15['mean'].max():.1f}%, a spread of {spread:.1f} points.", S)
verdict("H5 best and worst state differ by at least 8 points", spread >= 8, f"spread = {spread:.2f} points among {len(gs15)} states with 15+ hospitals.")

# %% [markdown]
# ## 4. Response rate and size (H6, H13)

# %%
S = "3. Response rate and size"
def binned(x, y, bins, ax, color, xlabel):
    b = pd.qcut(x, bins, duplicates="drop"); g = pd.DataFrame({"x": x, "y": y, "b": b}).groupby("b", observed=True).agg(x=("x", "mean"), y=("y", "mean"), s=("y", "sem"))
    ax.errorbar(g.x, g.y, yerr=1.96 * g.s, fmt="o-", color=color, capsize=3); ax.set_xlabel(xlabel); ax.set_ylabel("average top")
tr = t.dropna(subset=["resp"])
r_resp = stats.spearmanr(tr.resp, tr.top)[0]; r_n = stats.spearmanr(t.log_n, t.top)[0]
R["rank correlation response rate vs top"] = float(r_resp); R["rank correlation log surveys vs top"] = float(r_n)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); binned(tr.resp, tr.top, 20, ax[0], BLUE, "survey response rate (%)"); binned(t.n, t.top, 20, ax[1], RED, "completed surveys"); ax[1].set_xscale("log")
rep.fig(fig, "response_and_size", f"Rank correlation of top with response rate is {r_resp:+.2f} and with log survey count {r_n:+.2f}: hospitals with more answered surveys {'score lower' if r_n<0 else 'score higher'}.", S)
verdict("H6 higher response rate goes with higher top (correlation above 0.10)", r_resp > .10, f"rank correlation = {r_resp:+.3f}.")
verdict("H13 bigger hospitals score lower (correlation below -0.10)", r_n < -.10, f"rank correlation = {r_n:+.3f}.")

# %% [markdown]
# ## 5. Does a hospital keep its score? (H7, H8, H12)
# The headline question needs a hospital's score to be a stable property. I compare the same hospital in two files. Windows that **share patients** (2016 and 2017 share 3 months) would match each other partly for free.

# %%
S = "4. Persistence"
wide = t.pivot_table(index="fid", columns="year", values="top")
def pair(a, b): z = wide[[a, b]].dropna(); return z, z.corr().iloc[0, 1]
z, r1718 = pair(2017, 2018)
fig, ax = plt.subplots(figsize=(5.6, 5)); hb = ax.hexbin(z[2017], z[2018], gridsize=35, cmap="Blues", mincnt=1); lim = [z.min().min(), z.max().max()]; ax.plot(lim, lim, color=RED, lw=1, label="same score both years")
ax.set_xlabel("top in the 2017 file"); ax.set_ylabel("top in the 2018 file"); ax.legend(frameon=False); fig.colorbar(hb, label="hospitals")
R["correlation 2017 vs 2018 (no shared patients)"] = float(r1718)
rep.fig(fig, "persistence_scatter", f"A hospital's top in two files that share no patients correlates {r1718:.2f} (n={len(z):,} hospitals), so about {r1718**2*100:.0f}% of the variation in one year is repeated in the next.", S)
verdict("H7 correlation 2017 vs 2018 above 0.80", r1718 > .80, f"r = {r1718:.3f}.")
c = wide.corr(); r1617 = c.loc[2016, 2017]
verdict("H8 overlapping windows (2016 and 2017) correlate at least 0.03 higher than non-overlapping (2017 and 2018)", r1617 - r1718 >= .03, f"r(2016, 2017) = {r1617:.3f} against r(2017, 2018) = {r1718:.3f}, difference {r1617-r1718:+.3f}.")
R["correlation 2016 vs 2017 (3 months shared)"] = float(r1617)
fig, ax = plt.subplots(figsize=(5.2, 4.4)); im = ax.imshow(c, vmin=.7, vmax=1, cmap="Blues"); ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(c.columns); ax.set_yticklabels(c.index); ax.grid(False)
for i in range(4):
    for j in range(4): ax.text(j, i, f"{c.iloc[i,j]:.2f}", ha="center", va="center", color="white" if c.iloc[i, j] > .88 else "black")
fig.colorbar(im, label="correlation")
rep.fig(fig, "year_correlations", f"Correlation between years falls from {c.loc[2016,2017]:.2f} for neighbours with shared patients to {c.loc[2016,2019]:.2f} for 2016 and 2019 (windows three years apart).", S)
yr = t.groupby("year").top.agg(["mean", "sem"]); drift = yr["mean"].iloc[-1] - yr["mean"].iloc[0]
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.errorbar(yr.index, yr["mean"], yerr=1.96 * yr["sem"], fmt="o-", color=BLUE, capsize=3); ax.set_xticks(yr.index); ax.set_ylabel("average top"); ax.set_xlabel("file year")
R["change in average top 2016 to 2019"] = float(drift)
rep.fig(fig, "yearly_mean", f"The national average top moved from {yr['mean'].iloc[0]:.2f}% to {yr['mean'].iloc[-1]:.2f}% between 2016 and 2019, a change of {drift:+.2f} points.", S)
verdict("H12 average top changed by under 1 point from 2016 to 2019", abs(drift) < 1, f"change = {drift:+.2f} points.")

# %% [markdown]
# ## 6. Signal versus luck: splitting the variation
# Take the hospitals that have a score in 2017, 2018 and 2019. Those windows share no patients. For each hospital I get three readings.
# * **Within-hospital variance** = how much its three readings differ from each other. This is luck plus real change.
# * **Between-hospital variance (tau squared)** = how much the hospitals' true levels differ. I estimate it as the variance of the three-year means minus within/3.
# * **Reliability (ICC)** = tau squared divided by the total. It says what share of one year's difference between hospitals is stable.
# I also compute the **binomial luck** from each reading's own survey count (a lower bound), so the rest of the within part is extra noise or real change.

# %%
S = "5. Signal versus luck"
tri = t[t.year.isin([2017, 2018, 2019])].pivot_table(index="fid", columns="year", values="top").dropna()
vp = hc.variance_parts(tri)
tn = t[t.year.isin([2017, 2018, 2019]) & t.fid.isin(tri.index)]
binom = float(((hc.funnel(tn.top, tn.n) / 1.96) ** 2).mean())
extra = max(vp["within"] - binom, 0)
for k, v in [("tau2", vp["tau2"]), ("within", vp["within"]), ("icc", vp["icc"]), ("binomial luck", binom)]: R[f"variance split: {k}"] = float(v)
R["hospitals with 2017, 2018 and 2019 readings"] = len(tri)
fig, ax = plt.subplots(figsize=(7, 3.2)); parts = [vp["tau2"], binom, extra]; labels = ["stable hospital differences (tau squared)", "binomial luck (lower bound)", "other year-to-year change or noise"]; cols = [BLUE, RED, GOLD]; left = 0
for p, l, c_ in zip(parts, labels, cols):
    ax.barh(0, p / vp["total"] * 100, left=left, color=c_, label=f"{l}: {p/vp['total']*100:.0f}%"); left += p / vp["total"] * 100
ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_xlabel("% of the variance of one hospital-year score"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.35))
rep.fig(fig, "variance_split", f"Of the spread in one year's score, {vp['icc']*100:.0f}% is stable hospital difference; at least {binom/vp['total']*100:.0f}% is plain sampling luck and {extra/vp['total']*100:.0f}% is other change.", S)
d_ = tri[2018] - tri[2017]
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(d_, bins=50, color=BLUE, density=True, label="observed change 2017 to 2018")
x = np.linspace(d_.min(), d_.max(), 200); n17 = t[(t.year == 2017) & t.fid.isin(tri.index)].set_index("fid").n.reindex(tri.index); n18 = t[(t.year == 2018) & t.fid.isin(tri.index)].set_index("fid").n.reindex(tri.index)
sd_luck = np.sqrt(((hc.funnel(tri[2017], n17) / 1.96) ** 2 + (hc.funnel(tri[2018], n18) / 1.96) ** 2).mean())
ax.plot(x, stats.norm.pdf(x, 0, sd_luck), color=RED, lw=2, label=f"change if only luck (sd {sd_luck:.1f})"); ax.set_xlabel("top in 2018 minus top in 2017 (points)"); ax.set_ylabel("density"); ax.legend(frameon=False)
R["sd of change 2017 to 2018"] = float(d_.std()); R["sd of change from luck alone"] = float(sd_luck)
rep.fig(fig, "change_vs_luck", f"A hospital's score changes by an sd of {d_.std():.1f} points from 2017 to 2018, luck alone would give {sd_luck:.1f}, so {max(1-sd_luck**2/d_.var(),0)*100:.0f}% of the change variance is not binomial luck.", S)

# %% [markdown]
# ## 7. What patients answered together (H9, H10)
# The nine question groups come from the same patients as `top`, so they are not causes of `top`. They show which parts of the stay go with a high overall mark.

# %%
S = "6. The survey questions"
it = list(hc.ITEMS); cor = t[it + ["top"]].corr(method="spearman")["top"].drop("top").sort_values()
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.barh(cor.index, cor.values, color=[RED if k == cor.index[0] else BLUE for k in cor.index]); ax.set_xlabel("rank correlation with top (same patients)"); ax.grid(axis="y", alpha=0)
R["weakest question vs top"] = cor.index[0]; R["strongest question vs top"] = cor.index[-1]
rep.fig(fig, "question_correlations", f"'{cor.index[-1]}' tracks top most ({cor.iloc[-1]:.2f}) and '{cor.index[0]}' least ({cor.iloc[0]:.2f}).", S)
verdict("H9 'nurses' tracks top with correlation above 0.80", cor["nurses"] > .8, f"rank correlation = {cor['nurses']:.3f}.")
verdict("H10 'quiet' is the weakest of the nine", cor.index[0] == "quiet", f"the weakest is '{cor.index[0]}' at {cor.iloc[0]:.3f}.")
fig, ax = plt.subplots(figsize=(5.6, 5)); hb = ax.hexbin(t.dropna(subset=["recommend"]).recommend, t.dropna(subset=["recommend"]).top, gridsize=35, cmap="Blues", mincnt=1); ax.set_xlabel("% who would definitely recommend"); ax.set_ylabel("top"); fig.colorbar(hb, label="hospital-years")
rr = stats.spearmanr(t.dropna(subset=["recommend"]).recommend, t.dropna(subset=["recommend"]).top)[0]
rep.fig(fig, "recommend_vs_top", f"The 9-or-10 share and the 'definitely recommend' share are two views of the same answers (rank correlation {rr:.2f}), so neither is an independent check of the other.", S)

# %% [markdown]
# ## 8. Does clinical quality show up in patient scores? (H11)
# CMS also compares each hospital with the national average on death rates, readmissions and more. These come from hospital records, not from the survey. Coded here as above, same as, or below the national average.

# %%
S = "7. Clinical quality and the survey"
gaps = {}
fig, ax = plt.subplots(figsize=(8, 3.8)); w = .25
for i, (k, lab) in enumerate([(1, "above average"), (0, "same"), (-1, "below average")]):
    vals = [t[t[m] == k].top.mean() for m in hc.CLIN]; ax.bar(np.arange(len(hc.CLIN)) + (i - 1) * w, vals, w, label=lab, color=[GREEN, GREY, RED][i])
ax.set_xticks(range(len(hc.CLIN))); ax.set_xticklabels(hc.CLIN); ax.set_ylim(60, 78); ax.set_ylabel("average top"); ax.legend(frameon=False, ncol=3)
for m in hc.CLIN: gaps[m] = t[t[m] == 1].top.mean() - t[t[m] == -1].top.mean()
mx = max(gaps, key=lambda k: abs(gaps[k])); R["largest clinical-quality gap in top, points"] = float(gaps[mx])
rep.fig(fig, "clinical_vs_top", "Patient score by CMS clinical comparison: " + ", ".join(f"{k} {v:+.1f}" for k, v in gaps.items()) + " points (above minus below average).", S)
verdict("H11 each clinical gap is under 2 points", all(abs(v) < 2 for v in gaps.values()), f"largest gap is {mx} at {gaps[mx]:+.2f} points.")

# %% [markdown]
# ## 9. A trap in the file: the star rating is made from the same answers
# CMS also publishes a 1 to 5 summary star rating. It is computed from these very survey answers, so it can never be used to predict `top` without cheating. Here is how tightly they are linked.

# %%
S = "8. Traps in the file"
ts = t.dropna(subset=["star"])
fig, ax = plt.subplots(figsize=(6.5, 3.8)); data = [ts[ts.star == k].top for k in range(1, 6)]; ax.boxplot(data, tick_labels=range(1, 6), patch_artist=True, boxprops=dict(facecolor="#cfe0ec")); ax.set_xlabel("summary star rating"); ax.set_ylabel("top")
rs_ = stats.spearmanr(ts.star, ts.top)[0]; R["rank correlation star vs top"] = float(rs_)
rep.fig(fig, "star_vs_top", f"The star rating and top have rank correlation {rs_:.2f}; star 5 hospitals average {data[4].mean():.1f}% and star 1 hospitals {data[0].mean():.1f}%, so stars are a restated version of the target and are kept out of every feature list.", S)
dup = t.groupby("fid").name.nunique(); print("hospitals with more than one name:", int((dup > 1).sum()))
print(rep.count(), "figures so far")
