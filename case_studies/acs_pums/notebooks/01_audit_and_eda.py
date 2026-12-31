# %% [markdown]
# # ACS PUMS, part 1: clean it, question it, then test the guesses
#
# **Plan.** (1) Audit and clean, counting every row I drop. (2) Write down twelve guesses BEFORE looking, each with what would change my mind. (3) Test each guess with survey weights and replicate-weight error bars. (4) Describe how people are spread over jobs and commutes.
#
# **Which rows.** This notebook only reads the 80% of households that are not in the final exam set. The exam households (chosen by a fixed hash of the household number) stay unseen until notebook 3.
#
# **Reading the error bars.** A "90% range" is the estimate plus and minus 1.645 standard errors, where the standard error comes from the 80 replicate weights. It is the Census Bureau's own convention. If two ranges do not overlap, the difference is bigger than sampling noise.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import load_raw, split_exam, SMOKE
import survey as S
from plots import errbar
from features import prepare, wage_workers, EDUC_NAMES, MODES, OCC_NAMES
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/acs_smoke" if SMOKE else PROJ)
C = ["#4c78a8", "#e45756", "#54a24b", "#f58518", "#b279a2", "#72b7b2"]
raw = load_raw(); d_all = prepare(raw)
dev_all, _exam_unseen = split_exam(d_all)           # the exam half is dropped here and never looked at
del _exam_unseen
Wd = S.weights_matrix(dev_all)
w, n_in, n_cut = wage_workers(dev_all)
Ww = S.weights_matrix(w)
HH = w.SERIALNO.to_numpy()
VERD = []
def verdict(h, ok, detail):
    msg = ("SUPPORTED" if ok else "NOT SUPPORTED") + ": " + detail
    VERD.append((h, msg)); rep.result(h, msg); print(h, msg)
print(f"development rows {len(dev_all):,}; wage workers {len(w):,}")

# %% [markdown]
# ## 1. Audit: who counts as a wage worker, and what do I drop?
# **Why:** pay questions only make sense for people with a job and pay. Each step below removes people for a stated reason, and the counts are printed so nothing disappears silently.

# %%
a = dev_all
steps = [("people in development rows", np.ones(len(a), bool)), ("aged 25 to 64", a.AGEP.between(25, 64)), ("employed last week (ESR 1 or 2)", a.ESR.isin([1, 2])),
         ("works for someone (not self-employed)", a.COW.between(1, 5)), ("positive wages, hours and weeks", (a.WAGP > 0) & (a.WKHP > 0) & (a.WKWN > 0))]
m = np.ones(len(a), bool); funnel = []
for name, mm in steps:
    m &= np.asarray(mm); funnel.append((name, int(m.sum())))
cut_hourly = int((m & ~a.hourly.between(4, 400)).sum()); funnel.append(("hourly wage between \\$4 and \\$400", int((m & a.hourly.between(4, 400)).sum())))
funnel.append(("known occupation and industry group", len(w)))
fig, ax = plt.subplots(figsize=(8, 3.8)); names, cnt = zip(*funnel)
ax.barh(names[::-1], cnt[::-1], color="#4c78a8"); ax.set_xlabel("rows"); ax.set_title("From all people to wage workers")
biggest = max(range(1, len(funnel)), key=lambda i: funnel[i - 1][1] - funnel[i][1])
rep.fig(fig, "funnel", f"{len(w):,} of {len(a):,} development rows ({len(w) / len(a) * 100:.0f}%) are wage workers. The largest drop is the step '{funnel[biggest][0]}', which removes {funnel[biggest - 1][1] - funnel[biggest][1]:,} rows. The $4 to $400 hourly rule removes {cut_hourly:,} rows ({cut_hourly / max(m.sum(), 1) * 100:.1f}% of those with pay).", "Audit")
rep.result("wage workers (development rows)", len(w)); rep.result("rows removed by $4-$400 hourly rule", cut_hourly)

# %%
checks = {"duplicate person rows (household + person number)": int(raw.duplicated(["SERIALNO", "SPORDER"]).sum()),
          "ages outside 0-99": int((~raw.AGEP.between(0, 99)).sum()), "weights below 1": int((raw.PWGTP < 1).sum()),
          "wage workers with hours above 98": int((w.WKHP > 98).sum()), "wage workers with weeks above 52": int((w.WKWN > 52).sum()),
          "commute minutes above 150": int((dev_all.JWMNP > 150).sum()), "wages above the max code": int((raw.WAGP > raw.WAGP.max()).sum()),
          "hourly wage under $7.25 (federal minimum) among workers": int((w.hourly < 7.25).sum())}
for k, v in checks.items(): print(f"{k}: {v}")
lo_share = (w.hourly < 7.25).mean() * 100
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); xs = np.geomspace(2, 600, 70)
ax[0].hist(dev_all.loc[m, "hourly"].clip(1, 600), bins=xs, color="#bab0ac"); ax[0].axvline(4, color="#e45756"); ax[0].axvline(400, color="#e45756"); ax[0].set_xscale("log"); ax[0].set_xlabel("hourly wage, $ (log axis)"); ax[0].set_title("Before the rule: red lines mark \\$4 and \\$400")
ax[1].hist(w.hourly, bins=xs, weights=w.PWGTP, color="#4c78a8"); ax[1].set_xscale("log"); ax[1].set_xlabel("hourly wage, $ (log axis)"); ax[1].set_title("Wage workers, weighted")
rep.fig(fig, "hourly_trim", f"After the rule, hourly pay runs from ${w.hourly.min():.2f} to ${w.hourly.max():.0f} with a weighted median of ${S.wquantile_v(w.hourly.to_numpy(), Ww, .5)[0]:.2f}. {lo_share:.1f}% of kept workers earn below $7.25 an hour; possible reasons are tips left out of wages and part-year work, so I keep them and mention the limit.", "Audit")

# %%
al = S.wmean_v((w.FWAGP == 1).astype(float).to_numpy(), Ww); e, s_, lo, hi = S.summ(al)
by_al = S.group_stat(w.y, np.where(w.FWAGP == 1, "wage filled in by Census", "wage reported"), Ww, "quantile")
fig, ax = plt.subplots(figsize=(7, 2.8)); errbar(ax, [r["group"] for r in by_al], by_al); ax.set_xlabel("weighted median of log hourly wage"); ax.set_title("Do filled-in wages look different?")
gap_al = by_al[0]["est"] - by_al[-1]["est"] if len(by_al) == 2 else float("nan")
rep.fig(fig, "allocated_wage", f"{e * 100:.1f}% of wage workers have a wage the Census filled in (90% range {lo * 100:.1f}% to {hi * 100:.1f}%). Medians of log pay differ by {abs(gap_al):.3f} between filled-in and reported wages; I keep both and list the filled-in share as a limit.", "Audit")
rep.result("share of wage workers with imputed wages (%)", e * 100)

# %% [markdown]
# **Note 1.** Duplicates, impossible ages and weights below 1 are all counted above. Every count is printed in the run log.
#
# **Note 2.** Wage workers are the unit for pay questions. Everyone who answered the travel question (16 and over, working last week) is the unit for commute questions.
#
# ## 2. Twelve guesses, written before testing
# * **H1** Weighted and plain (unweighted) averages differ by more than sampling noise for at least half of the headline numbers I look at. *Would change my mind: all differences under 1.645 standard errors.*
# * **H2** The replicate-weight standard error of mean log wage is larger than the textbook one that treats rows as independent. *Would change my mind: ratio at or below 1.*
# * **H3** Women's median hourly wage is below men's and the gap is bigger than sampling noise.
# * **H4** Controlling for age, education, hours, occupation and industry shrinks the gap between women and men but leaves part of it unexplained.
# * **H5** Median hourly wage rises at every education step.
# * **H6** The age-pay curve peaks between ages 45 and 55.
# * **H7** Occupation group explains more of the spread in pay than sex and race put together.
# * **H8** At least 80% of commuters drive (alone or in a carpool), and the public transit share differs between PUMAs by more than sampling noise.
# * **H9** The best-paid fifth of workers have longer commutes than the lowest-paid fifth.
# * **H10** Working from home is more common among bachelor-or-higher workers than among workers with only a high school education.
# * **H11** Black and Hispanic workers earn less per hour than White workers, and controls shrink the gap without removing it.
# * **H12** Women aged 25 to 44 are employed at lower rates than men of the same age.

# %% [markdown]
# ## 3. H1 and H2: weights and error bars
# **Why:** if weights change nothing, a plain average is fine. If the replicate error bar matches the textbook one, the 80 weight sets add nothing. I test both.

# %%
com = dev_all[dev_all["mode"].notna()]; Wc = S.weights_matrix(com)
trv = com[(com["mode"] != "Work from home") & com.JWMNP.notna()]; Wt = S.weights_matrix(trv)
specs = [("mean hourly wage ($)", w.hourly.to_numpy(), Ww, "mean"), ("median hourly wage ($)", w.hourly.to_numpy(), Ww, "median"),
         ("women among wage workers (%)", (w.sex == "Women").to_numpy() * 100., Ww, "mean"), ("bachelor or higher among wage workers (%)", (w.educ >= 4).to_numpy() * 100., Ww, "mean"),
         ("mean age of all people", dev_all.AGEP.to_numpy(), Wd, "mean"), ("Hispanic among all people (%)", (dev_all.HISP > 1).to_numpy() * 100., Wd, "mean"),
         ("with a disability (%)", (dev_all.DIS == 1).to_numpy() * 100., Wd, "mean"), ("public transit among commuters (%)", (com["mode"] == "Public transit").to_numpy() * 100., Wc, "mean"),
         ("work from home among commuters (%)", (com["mode"] == "Work from home").to_numpy() * 100., Wc, "mean"), ("mean commute minutes (travellers)", trv.JWMNP.to_numpy(), Wt, "mean")]
rows = []
for name, x, W_, kind in specs:
    v = S.wmean_v(x, W_) if kind == "mean" else S.wquantile_v(x, W_, .5)
    unw = x.mean() if kind == "mean" else np.median(x)
    e, s_, lo, hi = S.summ(v); rows.append({"stat": name, "weighted": e, "se": s_, "unweighted": unw, "z": (unw - e) / max(s_, 1e-12), "rel_pct": (unw - e) / e * 100})
cmp_ = pd.DataFrame(rows)
print(cmp_.round(3))
fig, ax = plt.subplots(figsize=(9, 4.4)); ax.axvspan(-S.Z90, S.Z90, color="#dddddd", label="within sampling noise"); ax.scatter(cmp_.z, range(len(cmp_)), color="#e45756", zorder=3)
ax.set_yticks(range(len(cmp_))); ax.set_yticklabels(cmp_.stat); ax.set_xlabel("(plain average minus weighted average) in standard errors"); ax.axvline(0, color="black", lw=.8); ax.legend(loc="lower right"); ax.set_title("How far does ignoring the weights move each number?")
n_out = int((cmp_.z.abs() > S.Z90).sum()); worst = cmp_.loc[cmp_.z.abs().idxmax()]
rep.fig(fig, "weighted_vs_unweighted", f"{n_out} of {len(cmp_)} numbers move by more than sampling noise when weights are ignored. The largest shift is '{worst.stat}': plain {worst.unweighted:.2f} against weighted {worst.weighted:.2f} ({worst.rel_pct:+.1f}%, {worst.z:+.1f} standard errors).", "Weights and error bars")
verdict("H1", n_out >= len(cmp_) / 2, f"{n_out} of {len(cmp_)} headline numbers differ by more than 1.645 standard errors without weights.")

# %%
y_, w_ = w.y.to_numpy(), w.PWGTP.to_numpy(float)
m_ = np.average(y_, weights=w_); naive = np.sqrt(np.sum((w_ * (y_ - m_)) ** 2)) / w_.sum()
rep_se_ = S.se(S.wmean_v(y_, Ww)); boot = S.cluster_bootstrap_mean(y_, w_, HH, 200).std()
iid_plain = y_.std() / np.sqrt(len(y_))
tab = {"plain (rows are independent, no weights)": iid_plain, "textbook weighted (rows independent)": naive, "household bootstrap (200 draws)": boot, "replicate weights (80)": rep_se_}
fig, ax = plt.subplots(figsize=(8, 3.2)); ax.barh(list(tab)[::-1], np.array(list(tab.values()))[::-1] * 100, color=["#4c78a8", "#72b7b2", "#f58518", "#bab0ac"][::-1]); ax.set_xlabel("standard error of mean log hourly wage (x100)"); ax.set_title("Four ways to size the error bar on one number")
deff = (rep_se_ / naive) ** 2
rep.fig(fig, "four_error_bars", f"For the mean log hourly wage the replicate-weight error is {rep_se_ * 100:.3f}, the textbook weighted formula gives {naive * 100:.3f} and a household bootstrap gives {boot * 100:.3f}. The replicate error is {rep_se_ / naive:.2f} times the textbook one (design effect {deff:.2f}).", "Weights and error bars")
verdict("H2", rep_se_ > naive, f"replicate SE {rep_se_ * 100:.3f} against textbook {naive * 100:.3f} (ratio {rep_se_ / naive:.2f}); household bootstrap {boot * 100:.3f}.")
rep.result("design effect, mean log wage", deff)

# %%
ratios = []
for name, x, W_, kind in specs:
    if kind != "mean": continue
    mu = np.average(x, weights=W_[:, 0]); nv = np.sqrt(np.sum((W_[:, 0] * (x - mu)) ** 2)) / W_[:, 0].sum()
    ratios.append((name, S.se(S.wmean_v(x, W_)) / nv))
rt = pd.DataFrame(ratios, columns=["stat", "ratio"]).sort_values("ratio")
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.barh(rt.stat, rt.ratio, color="#4c78a8"); ax.axvline(1, color="#e45756", ls="--"); ax.set_xlabel("replicate SE divided by textbook SE"); ax.set_title("Is the textbook error bar too narrow?")
rep.fig(fig, "se_ratio_by_stat", f"The replicate error bar is wider than the textbook one for {int((rt.ratio > 1).sum())} of {len(rt)} numbers, up to {rt.ratio.max():.2f} times wider for '{rt.stat.iloc[-1]}' and as low as {rt.ratio.min():.2f} for '{rt.stat.iloc[0]}'. {'Groups of related people (households, areas) make the textbook bar too optimistic.' if (rt.ratio > 1).mean() > .5 else 'For most numbers the two bars are close.'}", "Weights and error bars")

# %% [markdown]
# ## 4. H3 and H4: pay by sex
# **Why:** pay gaps are a headline number, so each one gets an error bar and a decomposition. The decomposition (Oaxaca-Blinder) splits the gap into a part explained by different average age, schooling, hours and jobs, and a part left over where equal-looking workers are paid differently.

# %%
sx = {s: w[w.sex == s] for s in ("Men", "Women")}
fig, ax = plt.subplots(figsize=(8.5, 3.8)); bins = np.linspace(w.y.min(), w.y.max(), 50)
for s, col in (("Men", C[0]), ("Women", C[1])):
    ax.hist(sx[s].y, bins=bins, weights=sx[s].PWGTP / sx[s].PWGTP.sum(), alpha=.55, color=col, label=s)
med_m = S.wquantile_v(sx["Men"].hourly.to_numpy(), S.weights_matrix(sx["Men"])); med_f = S.wquantile_v(sx["Women"].hourly.to_numpy(), S.weights_matrix(sx["Women"]))
ax.set_xlabel("log hourly wage"); ax.set_ylabel("share of workers"); ax.legend(); ax.set_title("Pay distribution by sex (weighted)")
# gap vector: both medians need the same weight column, so recompute over the full table
isf = (w.sex == "Women").to_numpy()
medv_f = np.array([S.wquantile_v(w.hourly.to_numpy()[isf], Ww[isf][:, [j]], .5)[0] for j in range(81)]); medv_m = np.array([S.wquantile_v(w.hourly.to_numpy()[~isf], Ww[~isf][:, [j]], .5)[0] for j in range(81)])
ratio_v = medv_f / medv_m; er, es, elo, ehi = S.summ(ratio_v)
rep.fig(fig, "pay_by_sex_distribution", f"Weighted median hourly pay is ${medv_m[0]:.2f} for men and ${medv_f[0]:.2f} for women. Women's median is {er * 100:.1f}% of men's (90% range {elo * 100:.1f}% to {ehi * 100:.1f}%).", "Pay by sex")
verdict("H3", ehi < 1, f"women's median is {er * 100:.1f}% of men's, 90% range {elo * 100:.1f}% to {ehi * 100:.1f}%.")
rep.result("women/men median hourly wage ratio", er)

# %%
rows = []
for band in ["25-34", "35-44", "45-54", "55-64"]:
    mk = (w.age_band == band).to_numpy(); f_, m__ = mk & isf, mk & ~isf
    if f_.sum() < 30 or m__.sum() < 30: print("  skipped band", band); continue
    vf = np.array([S.wquantile_v(w.hourly.to_numpy()[f_], Ww[f_][:, [j]], .5)[0] for j in range(81)]); vm = np.array([S.wquantile_v(w.hourly.to_numpy()[m__], Ww[m__][:, [j]], .5)[0] for j in range(81)])
    e, s_, lo, hi = S.summ(vf / vm); rows.append({"group": band, "est": e, "se": s_, "lo": lo, "hi": hi})
fig, ax = plt.subplots(figsize=(7.5, 3.6)); errbar(ax, [r["group"] for r in rows], rows, horizontal=False); ax.axhline(1, color="grey", ls="--"); ax.set_ylabel("women's median / men's median"); ax.set_title("Pay ratio by age band")
youngest, oldest = rows[0], rows[-1]
rep.fig(fig, "pay_ratio_by_age", f"The women-to-men median ratio is {youngest['est'] * 100:.0f}% at ages {youngest['group']} and {oldest['est'] * 100:.0f}% at ages {oldest['group']}. The ranges {'overlap' if youngest['lo'] <= oldest['hi'] and oldest['lo'] <= youngest['hi'] else 'are apart'}, so the age pattern is {'within sampling noise' if youngest['lo'] <= oldest['hi'] and oldest['lo'] <= youngest['hi'] else 'larger than sampling noise'}.", "Pay by sex")

# %%
eg = []
for k_, lab in enumerate(EDUC_NAMES):
    mk = (w.educ == k_).to_numpy(); f_, m__ = mk & isf, mk & ~isf
    if f_.sum() < 30 or m__.sum() < 30: print("  skipped education", lab); continue
    vf = np.array([S.wquantile_v(w.hourly.to_numpy()[f_], Ww[f_][:, [j]], .5)[0] for j in range(81)]); vm = np.array([S.wquantile_v(w.hourly.to_numpy()[m__], Ww[m__][:, [j]], .5)[0] for j in range(81)])
    e, s_, lo, hi = S.summ(vf / vm); eg.append({"group": lab, "est": e, "se": s_, "lo": lo, "hi": hi})
fig, ax = plt.subplots(figsize=(8, 3.8)); errbar(ax, [r["group"] for r in eg], eg); ax.axvline(1, color="grey", ls="--"); ax.set_xlabel("women's median / men's median hourly wage"); ax.set_title("Pay ratio by education")
lo_e = min(eg, key=lambda r: r["est"]); hi_e = max(eg, key=lambda r: r["est"])
rep.fig(fig, "pay_ratio_by_education", f"The ratio is lowest for '{lo_e['group']}' ({lo_e['est'] * 100:.0f}%) and highest for '{hi_e['group']}' ({hi_e['est'] * 100:.0f}%). {sum(r['hi'] < 1 for r in eg)} of {len(eg)} education groups have a whole range below 100%.", "Pay by sex")

# %%
def design(df, level):
    cols = [np.ones(len(df)), df.AGEP.to_numpy(float), df.AGE2.to_numpy(float)] ; names = ["const", "age", "age2"]
    ed = pd.get_dummies(df.educ.astype(int), prefix="edu", drop_first=True).astype(float); cols += [ed[c].to_numpy() for c in ed]; names += list(ed)
    if level >= 2: cols += [df.WKHP.to_numpy(float), df.WKWN.to_numpy(float)]; names += ["hours", "weeks"]
    if level >= 3:
        for c in ("occ_group", "ind_group"):
            dm = pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True).astype(float); cols += [dm[k].to_numpy() for k in dm]; names += list(dm)
    return np.column_stack(cols), names
labels = {1: "age and education", 2: "+ hours and weeks", 3: "+ occupation and industry"}
oax = {}
for lv in (1, 2, 3):
    X, _ = design(w, lv)
    with stage(f"oaxaca level {lv}", 300): oax[lv] = S.oaxaca_v(X, w.y.to_numpy(), Ww, isf)
tot = S.summ(oax[1]["total"]); print("raw gap in log points:", tot)
fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(3)
ex = [S.summ(oax[l]["explained"]) for l in (1, 2, 3)]; un = [S.summ(oax[l]["unexplained"]) for l in (1, 2, 3)]
ax.bar(x - .2, [-e[0] * 100 for e in ex], .4, yerr=[np.clip(S.Z90 * e[1] * 100, 0, None) for e in ex], color="#4c78a8", label="explained by the controls", capsize=3)
ax.bar(x + .2, [-u[0] * 100 for u in un], .4, yerr=[np.clip(S.Z90 * u[1] * 100, 0, None) for u in un], color="#e45756", label="left over", capsize=3)
ax.axhline(-tot[0] * 100, color="black", ls="--", label="total gap"); ax.set_xticks(x); ax.set_xticklabels([labels[l] for l in (1, 2, 3)]); ax.set_ylabel("women's pay gap, log points x100"); ax.legend(); ax.set_title("Oaxaca-Blinder split of the sex pay gap")
un3, un1 = S.summ(oax[3]["unexplained"]), S.summ(oax[1]["unexplained"])
rep.fig(fig, "oaxaca_sex", f"The total gap is {-tot[0] * 100:.1f} log points (about {(1 - np.exp(tot[0])) * 100:.0f}% lower pay for women). With age and education only, the left-over part is {-un1[0] * 100:.1f} points; with hours, weeks, occupation and industry added the left-over part is {-un3[0] * 100:.1f} points (90% range {-un3[3] * 100:.1f} to {-un3[2] * 100:.1f}), {un3[0] / tot[0] * 100:.0f}% of the total.", "Pay by sex")
verdict("H4", (abs(un3[0]) < abs(tot[0])) and (un3[2] > 0 or un3[3] < 0), f"left-over gap {-un3[0] * 100:.1f} points with full controls against {-tot[0] * 100:.1f} raw; range {-un3[3] * 100:.1f} to {-un3[2] * 100:.1f}.")
rep.result("sex pay gap, log points x100", -tot[0] * 100); rep.result("sex pay gap left over after controls, log points x100", -un3[0] * 100)

# %%
occ_f = S.group_stat(isf.astype(float) * 100, w.occ_group.astype(str).to_numpy(), Ww); occ_f = sorted(occ_f, key=lambda r: r["est"])
fig, ax = plt.subplots(figsize=(8, 6)); errbar(ax, [r["group"] for r in occ_f], occ_f, color=C[1]); ax.axvline(50, color="grey", ls="--"); ax.set_xlabel("% women among wage workers"); ax.set_title("Who works where: share of women by occupation group")
occ_med = {r["group"]: r for r in S.group_stat(w.hourly.to_numpy(), w.occ_group.astype(str).to_numpy(), Ww, "quantile")}
rep.fig(fig, "women_share_by_occupation", f"Women are {occ_f[0]['est']:.0f}% of '{occ_f[0]['group']}' and {occ_f[-1]['est']:.0f}% of '{occ_f[-1]['group']}'. {sum(r['est'] > 50 for r in occ_f)} of {len(occ_f)} occupation groups are majority women.", "Pay by sex")
# dissimilarity index across occupation groups, with replicate range
codes = np.unique(w.occ_group.astype(str), return_inverse=True)[1]; G = np.zeros((codes.max() + 1, len(w))); G[codes, np.arange(len(w))] = 1
Fw, Mw = G @ (Ww * isf[:, None]), G @ (Ww * ~isf[:, None]); D = 0.5 * np.abs(Fw / Fw.sum(0) - Mw / Mw.sum(0)).sum(0); De = S.summ(D)
sub = pd.DataFrame([{"g": g, "pct_f": r["est"], "med": occ_med[g]["est"], "pop": r["pop"]} for r in occ_f for g in [r["group"]] if g in occ_med])
fig, ax = plt.subplots(figsize=(7.5, 5)); ax.scatter(sub.pct_f, sub.med, s=sub["pop"] / sub["pop"].max() * 600 + 20, color="#4c78a8", alpha=.7)
for _, r in sub.iterrows(): ax.annotate(r.g[:16], (r.pct_f, r.med), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("% women in occupation group"); ax.set_ylabel("median hourly wage, $"); ax.set_title("Pay against share of women (bubble = number of workers)")
cor = np.corrcoef(sub.pct_f, sub.med)[0, 1]
rep.fig(fig, "women_share_vs_pay", f"Across {len(sub)} occupation groups the correlation between share of women and median pay is {cor:+.2f}. The dissimilarity index is {De[0]:.2f} (90% range {De[2]:.2f} to {De[3]:.2f}): that share of women (or men) would have to change occupation group for both sexes to be spread the same way.", "Pay by sex")
rep.result("occupation dissimilarity index (sex)", De[0])

# %% [markdown]
# ## 5. H11 and H12: pay and work by race and ethnicity
# Groups are Hispanic (any race), and non-Hispanic White, Black, Asian, and "Other or multiple". Small groups are skipped with a printed note.

# %%
rg = S.group_stat(w.hourly.to_numpy(), w.race_eth.to_numpy(), Ww, "quantile", min_n=40)
fig, ax = plt.subplots(figsize=(7.5, 3.4)); errbar(ax, [f"{r['group']} (n={r['n']:,})" for r in rg], rg, color=C[2]); ax.set_xlabel("median hourly wage, $"); ax.set_title("Median pay by race and ethnicity")
tp, bt = max(rg, key=lambda r: r["est"]), min(rg, key=lambda r: r["est"])
rep.fig(fig, "pay_by_race", f"Median hourly pay runs from ${bt['est']:.2f} ({bt['group']}) to ${tp['est']:.2f} ({tp['group']}). The two ranges {'overlap' if bt['hi'] >= tp['lo'] else 'do not overlap'}.", "Pay by race")

# %%
race_levels = [r["group"] for r in rg if r["group"] != "White"]
def race_design(df, controls):
    cols = [np.ones(len(df))] + [(df.race_eth == r).to_numpy(float) for r in race_levels]
    if controls:
        base, _ = design(df, 3); cols += [base[:, i] for i in range(1, base.shape[1])] + [(df.sex == "Women").to_numpy(float)]
    return np.column_stack(cols)
keep = w.race_eth.isin(["White"] + race_levels).to_numpy()
res = {}
for ctrl in (False, True):
    X = race_design(w[keep], ctrl); B = S.wols_v(X, w.y.to_numpy()[keep], Ww[keep]); res[ctrl] = [S.summ(B[:, 1 + i]) for i in range(len(race_levels))]
fig, ax = plt.subplots(figsize=(8, 3.6)); pos = np.arange(len(race_levels))
for off, ctrl, col, lab in ((-.18, False, "#bab0ac", "raw gap"), (.18, True, "#4c78a8", "after controls")):
    e = np.array([x[0] for x in res[ctrl]]) * 100; er = [np.clip(e - np.array([x[2] for x in res[ctrl]]) * 100, 0, None), np.clip(np.array([x[3] for x in res[ctrl]]) * 100 - e, 0, None)]
    ax.errorbar(e, pos + off, xerr=er, fmt="o", color=col, capsize=3, label=lab)
ax.set_yticks(pos); ax.set_yticklabels(race_levels); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("pay difference from White workers, log points x100"); ax.legend(); ax.set_title("Race and ethnicity pay gaps, raw and after controls")
gaps = {r: (res[False][i][0] * 100, res[True][i][0] * 100, res[True][i][3] * 100) for i, r in enumerate(race_levels)}
sel = [r for r in ("Black", "Hispanic") if r in gaps]
rep.fig(fig, "race_gaps", "; ".join(f"{r}: raw {gaps[r][0]:+.1f}, after controls {gaps[r][1]:+.1f} log points" for r in gaps) + ". Controls are age, education, hours, weeks, sex, occupation group and industry group.", "Pay by race")
verdict("H11", bool(sel) and all(gaps[r][0] < 0 for r in sel) and all(gaps[r][1] > gaps[r][0] and gaps[r][2] < 0 for r in sel), "; ".join(f"{r} raw {gaps[r][0]:+.1f}, controlled {gaps[r][1]:+.1f} (upper end {gaps[r][2]:+.1f})" for r in sel) or "groups too small to test")

# %%
ag = dev_all[dev_all.AGEP.between(25, 64)]; Wa = S.weights_matrix(ag); rows = []
for band in ["25-34", "35-44", "45-54", "55-64"]:
    for sxn, col in (("Men", C[0]), ("Women", C[1])):
        mk = ((ag.age_band == band) & (ag.sex == sxn)).to_numpy()
        if mk.sum() < 30: continue
        e, s_, lo, hi = S.summ(S.wmean_v(ag.employed.to_numpy(float)[mk] * 100, Wa[mk])); rows.append({"band": band, "sex": sxn, "est": e, "lo": lo, "hi": hi})
er_ = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for sxn, col, off in (("Men", C[0], -.1), ("Women", C[1], .1)):
    t = er_[er_.sex == sxn]; ax.errorbar(np.arange(len(t)) + off, t.est, yerr=[np.clip(t.est - t.lo, 0, None), np.clip(t.hi - t.est, 0, None)], fmt="o-", color=col, capsize=3, label=sxn)
ax.set_xticks(range(er_.band.nunique())); ax.set_xticklabels(sorted(er_.band.unique())); ax.set_ylabel("% employed"); ax.legend(); ax.set_title("Employment rate by age band and sex")
chk = []
for band in ("25-34", "35-44"):
    f_, m_x = er_[(er_.band == band) & (er_.sex == "Women")], er_[(er_.band == band) & (er_.sex == "Men")]
    if len(f_) and len(m_x): chk.append((band, float(f_.est.iloc[0]), float(m_x.est.iloc[0]), float(f_.hi.iloc[0]) < float(m_x.lo.iloc[0])))
rep.fig(fig, "employment_by_sex_age", "; ".join(f"ages {b}: women {f:.1f}% against men {m:.1f}%" for b, f, m, _ in chk) + ".", "Pay by race")
verdict("H12", bool(chk) and all(c[3] for c in chk), "; ".join(f"{b}: women {f:.1f}%, men {m:.1f}%, ranges {'apart' if o else 'overlap'}" for b, f, m, o in chk))

# %% [markdown]
# ## 6. H5, H6, H7: education, age and occupation

# %%
ed = S.group_stat(w.hourly.to_numpy(), np.array([EDUC_NAMES[int(i)] for i in w.educ]), Ww, "quantile"); ed = sorted(ed, key=lambda r: EDUC_NAMES.index(r["group"]))
fig, ax = plt.subplots(figsize=(8, 3.8)); errbar(ax, [f"{r['group']} (n={r['n']:,})" for r in ed], ed, color=C[0]); ax.set_xlabel("median hourly wage, $"); ax.set_title("Median pay by education")
steps_up = [ed[i + 1]["est"] > ed[i]["est"] for i in range(len(ed) - 1)]; sep = [ed[i + 1]["lo"] > ed[i]["hi"] for i in range(len(ed) - 1)]
rep.fig(fig, "pay_by_education", f"Median pay rises at {sum(steps_up)} of {len(steps_up)} education steps, from ${ed[0]['est']:.2f} ({ed[0]['group']}) to ${ed[-1]['est']:.2f} ({ed[-1]['group']}). {sum(sep)} steps are bigger than the sampling range.", "Education, age, occupation")
verdict("H5", all(steps_up), f"{sum(steps_up)} of {len(steps_up)} steps go up; top group ${ed[-1]['est']:.2f} against ${ed[0]['est']:.2f} at the bottom.")

# %%
yr = (((w.AGEP - 25) // 2) * 2 + 25).astype(int).to_numpy(); rows = []
for g in sorted(set(yr)):
    mk = yr == g
    if mk.sum() < 30: print("  skipped age bin", g); continue
    e, s_, lo, hi = S.summ(S.wquantile_v(w.hourly.to_numpy()[mk], Ww[mk], .5)); rows.append((g + 1, e, lo, hi))
ac = pd.DataFrame(rows, columns=["age", "med", "lo", "hi"])
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.plot(ac.age, ac.med, color="#4c78a8", marker="o"); ax.fill_between(ac.age, ac.lo, ac.hi, alpha=.25, color="#4c78a8"); ax.set_xlabel("age (middle of 2-year bin)"); ax.set_ylabel("median hourly wage, $"); ax.set_title("Pay across the working life")
pk = ac.loc[ac.med.idxmax()]
rep.fig(fig, "age_pay_curve", f"Median pay peaks around age {pk.age:.0f} at ${pk.med:.2f} (90% range ${pk.lo:.2f} to ${pk.hi:.2f}). At the first bin it is ${ac.med.iloc[0]:.2f} and at the last bin ${ac.med.iloc[-1]:.2f}.", "Education, age, occupation")
verdict("H6", 45 <= pk.age <= 55, f"the peak bin is at age {pk.age:.0f}.")

# %%
fig, ax = plt.subplots(figsize=(8, 3.8)); sexed = {}
for sxn, col in (("Men", C[0]), ("Women", C[1])):
    mk = (w.sex == sxn).to_numpy(); r = S.group_stat(w.hourly.to_numpy()[mk], np.array([EDUC_NAMES[int(i)] for i in w.educ[mk]]), Ww[mk], "quantile"); r = sorted(r, key=lambda z: EDUC_NAMES.index(z["group"]))
    ax.errorbar([EDUC_NAMES.index(z["group"]) for z in r], [z["est"] for z in r], yerr=[[max(z["est"] - z["lo"], 0) for z in r], [max(z["hi"] - z["est"], 0) for z in r]], fmt="o-", color=col, capsize=3, label=sxn); sexed[sxn] = r
ax.set_xticks(range(len(EDUC_NAMES))); ax.set_xticklabels([e.replace(" or ", "\nor ") for e in EDUC_NAMES], fontsize=7); ax.set_ylabel("median hourly wage, $"); ax.legend(); ax.set_title("Pay by education and sex")
gapb = sexed["Men"][-1]["est"] - sexed["Women"][-1]["est"]; gap0 = sexed["Men"][0]["est"] - sexed["Women"][0]["est"]
rep.fig(fig, "pay_by_education_sex", f"At the top education group men's median is ${gapb:.2f} above women's; at the bottom group the difference is ${gap0:.2f}. More schooling lifts both lines, and the dollar gap between them is {'larger' if gapb > gap0 else 'smaller'} at the top.", "Education, age, occupation")

# %%
yv = w.y.to_numpy(); prot = (w.sex.astype(str) + "|" + w.race_eth.astype(str)).to_numpy()
groupings = {"sex": w.sex.astype(str), "race and ethnicity": w.race_eth.astype(str), "sex x race": pd.Series(prot), "education": w.educ.astype(int).astype(str), "age band": w.age_band.astype(str),
             "industry group": w.ind_group.astype(str), "occupation group": w.occ_group.astype(str), "PUMA": w.PUMA.astype(str), "occupation (detailed)": w.occ_detail.astype(str)}
ev = {k: S.eta2_v(yv, np.asarray(v), Ww) for k, v in groupings.items()}; es = pd.DataFrame([(k, *S.summ(v)) for k, v in ev.items()], columns=["g", "est", "se", "lo", "hi"]).sort_values("est")
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(es.g, es.est * 100, xerr=[np.clip((es.est - es.lo) * 100, 0, None), np.clip((es.hi - es.est) * 100, 0, None)], color="#4c78a8", capsize=3)
ax.set_xlabel("% of the spread in log pay explained by the grouping alone"); ax.set_title("Which groupings explain the most spread in pay?")
o, sr = es.set_index("g").loc["occupation group"], es.set_index("g").loc["sex x race"]
rep.fig(fig, "variance_explained", f"Occupation group alone accounts for {o.est * 100:.1f}% of the spread in log pay, against {sr.est * 100:.1f}% for the sex-by-race cells. The top grouping is {es.g.iloc[-1]} at {es.est.iloc[-1] * 100:.1f}%. Groupings with many cells (PUMA, detailed occupation) gain a little by chance because a group with few people always looks different from the average.", "Education, age, occupation")
verdict("H7", o.lo > sr.hi, f"occupation group {o.est * 100:.1f}% (range {o.lo * 100:.1f}% to {o.hi * 100:.1f}%) against sex x race {sr.est * 100:.1f}% (range {sr.lo * 100:.1f}% to {sr.hi * 100:.1f}%).")

# %% [markdown]
# ## 7. How workers are spread over jobs

# %%
oc = sorted(S.group_stat(w.hourly.to_numpy(), w.occ_group.astype(str).to_numpy(), Ww, "quantile"), key=lambda r: r["est"])
fig, ax = plt.subplots(figsize=(8, 6)); errbar(ax, [f"{r['group']} ({r['pop'] / 1000:.0f}k)" for r in oc], oc, color=C[3]); ax.set_xlabel("median hourly wage, $"); ax.set_title("Median pay by occupation group (weighted workers in brackets)")
rep.fig(fig, "pay_by_occupation", f"Median pay runs from ${oc[0]['est']:.2f} ({oc[0]['group']}) to ${oc[-1]['est']:.2f} ({oc[-1]['group']}), a factor of {oc[-1]['est'] / oc[0]['est']:.1f}. {sum(oc[i + 1]['lo'] > oc[i]['hi'] for i in range(len(oc) - 1))} of {len(oc) - 1} neighbouring pairs are separated by more than sampling noise.", "Jobs")
cnt = w.groupby("occ_group", observed=True).PWGTP.sum().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.barh(cnt.index[::-1], cnt.values[::-1] / 1000, color="#72b7b2"); ax.set_xlabel("weighted wage workers (thousands)"); ax.set_title("How many workers per occupation group")
top3 = cnt.head(3)
rep.fig(fig, "workers_by_occupation", f"The three biggest occupation groups ({', '.join(top3.index)}) hold {top3.sum() / cnt.sum() * 100:.0f}% of the {cnt.sum() / 1e6:.2f} million weighted wage workers.", "Jobs")

# %%
det = w.groupby("occ_detail", observed=True).PWGTP.sum().drop("other", errors="ignore").sort_values(ascending=False); cs = det.cumsum() / w.PWGTP.sum()
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.plot(range(1, len(cs) + 1), cs * 100, color="#b279a2"); ax.set_xlabel("number of detailed occupations (biggest first)"); ax.set_ylabel("% of all wage workers"); ax.set_title("How concentrated are detailed occupations?")
rep.fig(fig, "occupation_concentration", f"The 10 biggest detailed occupations hold {cs.iloc[min(9, len(cs) - 1)] * 100:.0f}% of wage workers and the 30 biggest hold {cs.iloc[min(29, len(cs) - 1)] * 100:.0f}%, so a model can learn the common jobs well and only guesses for the long tail.", "Jobs")
grid = w.assign(e=w.educ.astype(int)).groupby(["occ_group", "e"], observed=True).apply(lambda g: np.nan if len(g) < 30 else S.wquantile_v(g.hourly.to_numpy(), S.weights_matrix(g)[:, [0]], .5)[0]).unstack()
n_small = int(grid.isna().sum().sum())
fig, ax = plt.subplots(figsize=(8, 6)); im = ax.imshow(grid.to_numpy(float), aspect="auto", cmap="viridis"); ax.set_yticks(range(len(grid))); ax.set_yticklabels(grid.index, fontsize=7); ax.set_xticks(range(grid.shape[1])); ax.set_xticklabels([EDUC_NAMES[i].split(" or ")[0] for i in grid.columns], rotation=45, ha="right", fontsize=7)
plt.colorbar(im, label="median hourly wage, $"); ax.grid(False); ax.set_title("Median pay by occupation and education (blank = fewer than 30 workers)")
best = grid.stack().idxmax()
rep.fig(fig, "occupation_education_heatmap", f"The best-paid cell is {best[0]} with {EDUC_NAMES[best[1]]} at ${grid.stack().max():.2f}. {n_small} of {grid.size} cells have fewer than 30 workers and stay blank.", "Jobs")
ind = sorted(S.group_stat(w.hourly.to_numpy(), w.ind_group.astype(str).to_numpy(), Ww, "quantile"), key=lambda r: r["est"])
fig, ax = plt.subplots(figsize=(8, 5)); errbar(ax, [r["group"] for r in ind], ind, color=C[4]); ax.set_xlabel("median hourly wage, $"); ax.set_title("Median pay by industry group")
rep.fig(fig, "pay_by_industry", f"Industry medians run from ${ind[0]['est']:.2f} ({ind[0]['group']}) to ${ind[-1]['est']:.2f} ({ind[-1]['group']}).", "Jobs")

# %% [markdown]
# ## 8. H8 to H10: the trip to work
# Commuters are everyone aged 16 or more who answered the travel question (the "mode" column). People working from home are a mode here and are left out of the commute-minutes numbers.

# %%
mo = S.group_stat(np.ones(len(com)), com["mode"].to_numpy(), Wc, "mean", min_n=1)
shares = {}
for g in MODES:
    mk = (com["mode"] == g).to_numpy()
    if mk.sum() >= 30: shares[g] = S.summ(S.wmean_v(mk * 100., Wc))
sh = pd.DataFrame([(k, *v) for k, v in shares.items()], columns=["g", "est", "se", "lo", "hi"])
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.bar(sh.g, sh.est, yerr=[np.clip(sh.est - sh.lo, 0, None), np.clip(sh.hi - sh.est, 0, None)], color="#b279a2", capsize=3); ax.set_ylabel("% of commuters"); ax.tick_params(axis="x", rotation=30); ax.set_title("How people get to work")
drive = com["mode"].isin(["Drive alone", "Carpool"]).to_numpy(float) * 100; dr = S.summ(S.wmean_v(drive, Wc))
rep.fig(fig, "mode_shares", f"{dr[0]:.1f}% of commuters drive (alone or in a carpool), 90% range {dr[2]:.1f}% to {dr[3]:.1f}%. The next biggest group is {sh.sort_values('est', ascending=False).g.iloc[1]} at {sh.sort_values('est', ascending=False).est.iloc[1]:.1f}%.", "Commute")

# %%
pm = S.group_stat((com["mode"] == "Public transit").to_numpy(float) * 100, com.PUMA.astype(int).astype(str).to_numpy(), Wc, "mean", min_n=40)
pe = np.array([r["est"] for r in pm]); ps = np.array([r["se"] for r in pm]); excess = pe.var() / max((ps ** 2).mean(), 1e-12)
top = sorted(pm, key=lambda r: -r["est"])[:15][::-1]
fig, ax = plt.subplots(figsize=(7.5, 5)); errbar(ax, [f"PUMA {r['group']}" for r in top], top, color="#e45756"); ax.set_xlabel("% of commuters using public transit"); ax.set_title("The 15 PUMAs with the highest transit share")
rep.fig(fig, "transit_by_puma", f"Transit share runs from {pe.min():.1f}% to {pe.max():.1f}% across {len(pm)} PUMAs. The spread between PUMAs is {excess:.1f} times what sampling noise alone would create, so places really differ.", "Commute")
verdict("H8", dr[2] >= 80 and excess > 1, f"{dr[0]:.1f}% drive (range {dr[2]:.1f}% to {dr[3]:.1f}%); between-PUMA transit variation is {excess:.1f} times the sampling variance.")

# %%
mm = sorted(S.group_stat(trv.JWMNP.to_numpy(), trv["mode"].to_numpy(), Wt, "quantile", min_n=40), key=lambda r: r["est"])
fig, ax = plt.subplots(figsize=(7.5, 3.4)); errbar(ax, [f"{r['group']} (n={r['n']:,})" for r in mm], mm, color=C[5]); ax.set_xlabel("median one-way commute, minutes"); ax.set_title("Commute time by mode")
rep.fig(fig, "commute_time_by_mode", f"Median one-way time is {mm[0]['est']:.0f} minutes for {mm[0]['group']} and {mm[-1]['est']:.0f} minutes for {mm[-1]['group']}.", "Commute")
fig, ax = plt.subplots(figsize=(8, 3.6)); bins = np.arange(0, 125, 5)
for g, col in (("Drive alone", C[0]), ("Public transit", C[1])):
    mk = (trv["mode"] == g).to_numpy()
    if mk.sum() >= 30: ax.hist(trv.JWMNP[mk].clip(upper=120), bins=bins, weights=trv.PWGTP[mk] / trv.PWGTP[mk].sum() * 100, alpha=.55, color=col, label=g)
ax.set_xlabel("one-way minutes (120 = 120 or more)"); ax.set_ylabel("% of that mode's commuters"); ax.legend(); ax.set_title("Commute time spread: driving and transit")
long_ = {g: S.summ(S.wmean_v((trv.JWMNP[trv["mode"] == g] >= 45).to_numpy(float) * 100, Wt[(trv["mode"] == g).to_numpy()])) for g in ("Drive alone", "Public transit") if (trv["mode"] == g).sum() >= 30}
rep.fig(fig, "commute_time_distribution", "Share with 45 or more minutes one way: " + "; ".join(f"{g} {v[0]:.1f}% (range {v[2]:.1f}% to {v[3]:.1f}%)" for g, v in long_.items()) + ".", "Commute")

# %%
wk = trv[trv.AGEP.between(25, 64)].drop(columns="hourly").merge(w[["SERIALNO", "SPORDER", "hourly"]], on=["SERIALNO", "SPORDER"]); Wk = S.weights_matrix(wk)
q = pd.qcut(wk.hourly, 5, labels=False, duplicates="drop").to_numpy(); rowsq = []
for k_ in sorted(set(q)):
    mk = q == k_; e, s_, lo, hi = S.summ(S.wmean_v(wk.JWMNP.to_numpy()[mk], Wk[mk])); rowsq.append({"group": f"Q{k_ + 1}", "est": e, "lo": lo, "hi": hi, "se": s_})
fig, ax = plt.subplots(figsize=(7, 3.4)); errbar(ax, [r["group"] for r in rowsq], rowsq, horizontal=False, color=C[3]); ax.set_ylabel("mean one-way commute, minutes"); ax.set_xlabel("hourly wage fifth (Q1 lowest pay)"); ax.set_title("Do better-paid workers commute longer?")
top_m, bot_m = rowsq[-1], rowsq[0]
rep.fig(fig, "commute_by_pay_fifth", f"Mean commute is {bot_m['est']:.1f} minutes for the lowest-paid fifth and {top_m['est']:.1f} minutes for the highest-paid fifth. The ranges {'are apart' if top_m['lo'] > bot_m['hi'] or bot_m['lo'] > top_m['hi'] else 'overlap'}.", "Commute")
verdict("H9", top_m["lo"] > bot_m["hi"], f"top fifth {top_m['est']:.1f} min (range {top_m['lo']:.1f} to {top_m['hi']:.1f}) against bottom fifth {bot_m['est']:.1f} min (range {bot_m['lo']:.1f} to {bot_m['hi']:.1f}).")

# %%
cw = com[com.AGEP.between(25, 64) & com.educ.notna()]; Wcw = S.weights_matrix(cw)
wf = sorted(S.group_stat((cw["mode"] == "Work from home").to_numpy(float) * 100, np.array([EDUC_NAMES[int(i)] for i in cw.educ]), Wcw, "mean"), key=lambda r: EDUC_NAMES.index(r["group"]))
fig, ax = plt.subplots(figsize=(8, 3.6)); errbar(ax, [r["group"] for r in wf], wf, color=C[2]); ax.set_xlabel("% working from home"); ax.set_title("Working from home by education")
hs = next((r for r in wf if r["group"] == "High school or GED"), wf[0]); ba = next((r for r in wf if r["group"] == "Bachelor"), wf[-1])
rep.fig(fig, "wfh_by_education", f"{ba['est']:.1f}% of bachelor-degree commuters work from home against {hs['est']:.1f}% of high school ones. The ranges {'are apart' if ba['lo'] > hs['hi'] else 'overlap'}.", "Commute")
verdict("H10", ba["lo"] > hs["hi"], f"bachelor {ba['est']:.1f}% (range {ba['lo']:.1f} to {ba['hi']:.1f}) against high school {hs['est']:.1f}% (range {hs['lo']:.1f} to {hs['hi']:.1f}).")
wo = sorted(S.group_stat((com["mode"] == "Work from home").to_numpy(float) * 100, com.occ_group.astype(str).to_numpy(), Wc, "mean"), key=lambda r: r["est"])
fig, ax = plt.subplots(figsize=(8, 5.5)); errbar(ax, [r["group"] for r in wo], wo, color=C[2]); ax.set_xlabel("% working from home"); ax.set_title("Working from home by occupation group")
rep.fig(fig, "wfh_by_occupation", f"Work from home runs from {wo[0]['est']:.1f}% ({wo[0]['group']}) to {wo[-1]['est']:.1f}% ({wo[-1]['group']}).", "Commute")

# %%
arr = trv[trv.JWAP.notna()]; hr = ((arr.JWAP - 1) * 5 / 60).to_numpy()
fig, ax = plt.subplots(figsize=(8, 3.6)); hist = np.histogram(hr, bins=np.arange(0, 24.5, .5), weights=arr.PWGTP)
ax.bar(hist[1][:-1], hist[0] / hist[0].sum() * 100, width=.45, color="#4c78a8", align="edge"); ax.set_xlabel("arrival at work, hour of day (codes read as 5-minute slots from midnight)"); ax.set_ylabel("% of commuters"); ax.set_title("When people arrive at work")
pkh = hist[1][hist[0].argmax()]
rep.fig(fig, "arrival_time", f"The busiest half hour is {int(pkh)}:{int((pkh % 1) * 60):02d}, with {hist[0].max() / hist[0].sum() * 100:.1f}% of commuters arriving then. {'This sits in the morning rush as expected, so the reading of the codes looks right.' if 5 <= pkh <= 10 else 'This is outside the usual morning rush, so the reading of the arrival codes needs checking.'}", "Commute")
pm2 = {r["group"]: r for r in pm}; tr_share = np.array([r["est"] for r in pm])
med_pu = {r["group"]: r for r in S.group_stat(trv.JWMNP.to_numpy(), trv.PUMA.astype(int).astype(str).to_numpy(), Wt, "quantile", min_n=40)}
common = [g for g in pm2 if g in med_pu]
fig, ax = plt.subplots(figsize=(6.5, 4.5)); ax.scatter([pm2[g]["est"] for g in common], [med_pu[g]["est"] for g in common], color="#4c78a8", s=28); ax.set_xlabel("% of commuters using transit"); ax.set_ylabel("median commute, minutes"); ax.set_title("Each PUMA: transit use against commute time")
cc = np.corrcoef([pm2[g]["est"] for g in common], [med_pu[g]["est"] for g in common])[0, 1]
rep.fig(fig, "puma_transit_vs_commute", f"Across {len(common)} PUMAs the correlation between transit share and median commute time is {cc:+.2f}.", "Commute")
mmx = []
for sxn in ("Men", "Women"):
    mk = (trv.sex == sxn).to_numpy(); mmx.append((sxn, S.summ(S.wmean_v(trv.JWMNP.to_numpy()[mk], Wt[mk]))))
fig, ax = plt.subplots(figsize=(5.5, 3.2)); ax.bar([m[0] for m in mmx], [m[1][0] for m in mmx], yerr=[[max(m[1][0] - m[1][2], 0) for m in mmx], [max(m[1][3] - m[1][0], 0) for m in mmx]], color=[C[0], C[1]], capsize=4); ax.set_ylabel("mean one-way minutes"); ax.set_title("Commute time by sex")
rep.fig(fig, "commute_by_sex", f"Mean commute is {mmx[0][1][0]:.1f} minutes for men and {mmx[1][1][0]:.1f} for women; the ranges {'overlap' if max(m[1][2] for m in mmx) <= min(m[1][3] for m in mmx) else 'are apart'}.", "Commute")

# %% [markdown]
# ## 9. Verdicts

# %%
vt = pd.DataFrame(VERD, columns=["guess", "verdict"]); print(vt.to_string(index=False))
rep.result("guesses supported", int(vt.verdict.str.startswith("SUPPORTED").sum())); rep.result("guesses tested", len(vt))
print("figures so far:", rep.count())
