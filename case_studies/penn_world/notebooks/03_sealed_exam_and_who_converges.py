# %% [markdown]
# # Penn World Table, part 3: the sealed exam, and who converges
#
# **The job of this notebook.** Open the sealed exam once and answer three questions.
# 1. **Which validation scheme told the truth?** Part 2 scored the same models four ways. Here we see what the final years actually delivered.
# 2. **How wide are the honest ranges, and where does the model fail?** By year (the 2020 shock), by seen or hidden country, by income group, with prediction intervals.
# 3. **Does the model reproduce who catches up?** The study's convergence thread, measured on years the model never saw.
#
# **The exam.** Origin years 2014 to 2018 (target windows end 2019 to 2023), all 185 countries that have the numbers, including the 37 countries that development never saw. Models are trained once on the development rows with settings fixed in notebook 2. Nothing is tuned after looking at the exam.
#
# **Two plain-word reminders.** *Skill* = share of the squared error removed compared with always guessing the average growth of the development rows (negative means worse than that guess). *Ranges* come from a **country bootstrap**: resample whole countries with replacement 1,000 times and recompute, because the rows of one country move together.
#
# **Guesses, written before opening the exam.**
# - **E1.** Exam skill is below the held-out-country skill from notebook 2 for both models (the final years are harder than the average development fold).
# - **E2.** The random-row score from notebook 2 overstates exam skill by more than 5 points; the forward-in-time score is closer to the exam than the random-row score.
# - **E3.** Skill is lowest for origins whose window contains the 2020 shock (origin 2016 to 2018) than for origins 2014 and 2015.
# - **E4.** Hidden countries (never seen by development) get lower skill than seen countries.
# - **E5.** The 80% prediction intervals, calibrated on held-out-country errors in development, cover less than 80% of exam rows.
# - **E6.** The model's ranking of countries by predicted growth separates catch-up from no catch-up better than chance (AUC above 0.55) but only modestly (below 0.75).

# %%
import sys, pathlib, warnings, json, datetime
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from reportkit import Report
from nbutil import paths, say, verdict, style, BLUE, RED, GREY, GREEN, ORANGE
import pw
style(); PROJ = paths(HERE); rep = Report(PROJ)
R = rep.res
p = pw.build(); dev, exam, hid = pw.split(p)
cfg = (int(R["final boosted depth"]), int(R["final boosted leaf"]))
print("dev", len(dev), "| exam", len(exam), "| exam countries", exam.countrycode.nunique(), "| hidden in exam", exam.hidden.sum(), "rows | boosted settings from notebook 2:", cfg, "| headline model:", R["final model"])
rng = np.random.default_rng(2024)

# %% [markdown]
# ## 1. Open the exam once
# **Why:** train every model on all development rows, predict the exam rows once, and write a note saying so.

# %%
Xd, Yd, Xe, Ye = dev[pw.FEATS], dev.g5.to_numpy(), exam[pw.FEATS], exam.g5.to_numpy()
models = {"beta line": pw.Beta(), "persistence": pw.Persist(), "ridge": pw.ridge(), "boosted": pw.boosted(max_depth=cfg[0], leaf=cfg[1], iters=100)}
pred = {n: m.fit(Xd, Yd).predict(Xe) for n, m in models.items()}
base = Yd.mean()
(PROJ / "reports" / "EXAM_OPENED.txt").write_text(f"Sealed exam opened once on {datetime.date.today().isoformat()}. Development rows {len(dev)}, exam rows {len(exam)}, boosted settings depth {cfg[0]} leaf {cfg[1]} fixed in notebook 2.\n")
cs = np.sort(exam.countrycode.unique()); cidx = pd.Series(np.arange(len(cs)), index=cs)[exam.countrycode].to_numpy(); ncty = len(cs)
def sums(e2): return np.bincount(cidx, weights=e2, minlength=ncty)
S = {n: sums((Ye - pred[n]) ** 2) for n in pred}; B = sums((Ye - base) ** 2)
cnt = np.bincount(cidx, minlength=ncty)
draws = rng.multinomial(ncty, np.ones(ncty) / ncty, size=1000)       # how many times each country is drawn
def skill_boot(num, den, w=None):
    pt = 1 - num.sum() / den.sum(); b = 1 - (draws @ num) / (draws @ den); return pt * 100, *np.percentile(b, [2.5, 97.5]) * 100
sk = {n: skill_boot(S[n], B) for n in pred}
for n, (a, lo, hi) in sk.items(): rep.result(f"EXAM skill {n}", float(a)); rep.result(f"EXAM skill {n} low", float(lo)); rep.result(f"EXAM skill {n} high", float(hi))
rep.result("exam rows", len(exam)); rep.result("exam countries", int(ncty)); rep.result("exam hidden-country rows", int(exam.hidden.sum()))
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, (n, col) in enumerate(zip(pred, [GREY, GREY, ORANGE, BLUE])):
    a, lo, hi = sk[n]; ax.bar(i, a, color=col); ax.errorbar(i, a, yerr=[[a - lo], [hi - a]], color="k", capsize=4)
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels(pred); ax.set_ylabel("exam skill vs development mean (%)")
rep.fig(fig, "exam_skill", "Exam skill with 95% country-bootstrap ranges: " + "; ".join(f"{n} {a:+.1f}% ({lo:+.1f} to {hi:+.1f})" for n, (a, lo, hi) in sk.items()) + f". The exam has {len(exam):,} rows from {ncty} countries.", "1. Exam")

# %% [markdown]
# ### 1b. How much of the exam error comes from a few rows?
# **Why:** squared error lets one collapse dominate. Before reading the skill numbers I check how concentrated the error is, then add a second score that is gentle on outliers (mean absolute error, skill measured against always guessing the development median) and a sensitivity run that leaves out the single country with the largest miss. The sensitivity run is a check, and the headline numbers stay as reported above.

# %%
e2 = np.sort((Ye - pred["ridge"]) ** 2)[::-1]; cum = np.cumsum(e2) / e2.sum()
fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum * 100, color=BLUE); ax.set_xlabel("share of exam rows, worst first (%)"); ax.set_ylabel("cumulative share of squared error (%)")
r1, r10 = cum[int(0.01 * len(cum))], cum[int(0.1 * len(cum))]
rep.result("worst 1% of exam rows: share of squared error %", float(r1 * 100)); rep.result("worst 10% of exam rows: share of squared error %", float(r10 * 100))
rep.fig(fig, "error_concentration", f"The worst 1% of exam rows carry {r1:.0%} of the ridge squared error and the worst 10% carry {r10:.0%}. Squared-error skill on this exam is mostly a statement about a few collapses.", "1. Exam")

# %%
med = np.median(Yd)
def sums_abs(e): return np.bincount(cidx, weights=np.abs(e), minlength=ncty)
SA = {n: sums_abs(Ye - pred[n]) for n in pred}; BA = sums_abs(Ye - med)
mk = {n: skill_boot(SA[n], BA) for n in pred}
worst_c = exam.countrycode.iloc[np.argmax((Ye - pred["ridge"]) ** 2)]; keepm = (exam.countrycode != worst_c).to_numpy()
def skill_sub(n, m):
    num = np.bincount(cidx[m], weights=((Ye - pred[n]) ** 2)[m], minlength=ncty); den = np.bincount(cidx[m], weights=((Ye - base) ** 2)[m], minlength=ncty); return skill_boot(num, den)
ws = {n: skill_sub(n, keepm) for n in ["ridge", "boosted", "beta line"]}
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, (d_, ttl) in zip(axs, [(mk, "absolute-error skill (gentle on outliers)"), (ws, f"squared-error skill without {worst_c}")]):
    for i, (n, (a, lo, hi)) in enumerate(d_.items()): ax.bar(i, a, color=[GREY, GREY, ORANGE, BLUE][4 - len(d_) + i]); ax.errorbar(i, a, yerr=[[a - lo], [hi - a]], color="k", capsize=4)
    ax.set_xticks(range(len(d_))); ax.set_xticklabels(d_.keys()); ax.axhline(0, color="k", lw=0.8); ax.set_title(ttl, fontsize=9)
axs[0].set_ylabel("exam skill (%)")
for n, v in mk.items(): rep.result(f"EXAM MAE skill {n}", float(v[0]))
for n, v in ws.items(): rep.result(f"EXAM skill without worst country {n}", float(v[0]))
rep.result("worst exam country", worst_c)
rep.fig(fig, "exam_robust_scores", "Absolute-error skill: " + "; ".join(f"{n} {v[0]:+.1f}% ({v[1]:+.1f} to {v[2]:+.1f})" for n, v in mk.items() if n != "persistence") + f". Squared-error skill without {worst_c}: " + "; ".join(f"{n} {v[0]:+.1f}% ({v[1]:+.1f} to {v[2]:+.1f})" for n, v in ws.items()) + ".", "1. Exam")

# %% [markdown]
# ## 2. The central figure: which validation scheme told the truth?
# **Why:** notebook 2 promised a score under each scheme. The exam delivered another. The scheme whose promise is closest to the delivery is the one to trust in a country-year panel like this.

# %%
promise = {m: {s: R[f"audit skill {m} / {s}"] for s in pw.SCHEMES} for m in ["ridge", "boosted"]}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True); err = {}
for ax, m in zip(axs, ["ridge", "boosted"]):
    a, lo, hi = sk[m]; ax.axhspan(lo, hi, color=RED, alpha=0.15); ax.axhline(a, color=RED, lw=1.5, label=f"exam: {a:+.1f}%")
    for i, s in enumerate(pw.SCHEMES): ax.bar(i, promise[m][s], color=[BLUE, GREEN, ORANGE, GREY][i]); ax.text(i, max(promise[m][s], 0) + 0.6, f"{promise[m][s]:+.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels([s.replace(", ", ",\n") for s in pw.SCHEMES], fontsize=8); ax.set_title(m); ax.legend(fontsize=8, loc="upper right"); ax.axhline(0, color="k", lw=0.5)
    err[m] = {s: promise[m][s] - a for s in pw.SCHEMES}
axs[0].set_ylabel("skill (%)")
for m in err:
    for s in err[m]: rep.result(f"promise minus exam {m} / {s}", float(err[m][s]))
closest = {m: min(err[m], key=lambda s: abs(err[m][s])) for m in err}
rep.fig(fig, "promised_vs_delivered", "Each bar is the score notebook 2 promised; the red line (with its 95% range) is what the exam delivered. Promise minus exam, boosted: " + ", ".join(f"{s} {err['boosted'][s]:+.1f}" for s in pw.SCHEMES) + f". Closest for boosted: {closest['boosted']}; for ridge: {closest['ridge']}.", "2. Which validation told the truth")

# %%
fig, ax = plt.subplots(figsize=(8, 4)); w = 0.38
for i, (m, col) in enumerate([("ridge", ORANGE), ("boosted", BLUE)]):
    ax.bar(np.arange(4) + (i - 0.5) * w, [abs(err[m][s]) for s in pw.SCHEMES], w, color=col, label=m)
ax.set_xticks(range(4)); ax.set_xticklabels([s.replace(", ", ",\n") for s in pw.SCHEMES], fontsize=8); ax.set_ylabel("size of the miss: |promised - exam| (points of skill)"); ax.legend()
rep.result("random rows miss boosted (points)", float(abs(err["boosted"]["random rows"])))
rep.fig(fig, "validation_miss_size", f"Size of the miss in skill points. Boosted: random rows {abs(err['boosted']['random rows']):.1f}, buffered {abs(err['boosted']['random rows, 4-year buffer']):.1f}, held-out countries {abs(err['boosted']['held-out countries']):.1f}, forward {abs(err['boosted']['forward in time']):.1f}. Ridge: " + ", ".join(f"{s} {abs(err['ridge'][s]):.1f}" for s in pw.SCHEMES) + ".", "2. Which validation told the truth")

# %% [markdown]
# ## 3. Is the gain of one model over another real?
# **Why:** two bars with overlapping ranges do not settle which model is better. The bootstrap on the paired difference in squared error does, because it uses the same resampled countries for both.

# %%
def diff_boot(nA, nB):
    num = S[nA] - S[nB]; pt = num.sum() / B.sum() * 100; b = (draws @ num) / (draws @ B) * 100; return pt, *np.percentile(b, [2.5, 97.5])
pairs = [("ridge", "beta line"), ("boosted", "beta line"), ("boosted", "ridge"), ("ridge", "persistence")]
db = {f"{a} vs {b}": diff_boot(b, a) for a, b in pairs}          # positive: first model better (lower error)
fig, ax = plt.subplots(figsize=(8, 3.6)); ys = np.arange(len(db))
for i, (k, (a, lo, hi)) in enumerate(db.items()): ax.errorbar(a, i, xerr=[[a - lo], [hi - a]], fmt="o", color=BLUE, capsize=4)
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(ys); ax.set_yticklabels(db.keys()); ax.set_xlabel("gain in skill points of the first model over the second (positive: first is better)")
for k, v in db.items(): rep.result(f"exam paired gain {k}", float(v[0])); rep.result(f"exam paired gain {k} low", float(v[1])); rep.result(f"exam paired gain {k} high", float(v[2]))
rep.fig(fig, "paired_gains", "Paired gains with 95% ranges: " + "; ".join(f"{k} {v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})" for k, v in db.items()) + ". A range that includes 0 means the exam cannot tell the two apart.", "3. Models against each other")

# %% [markdown]
# ## 4. Year by year: the 2020 shock
# **Why:** origin 2014 has a window ending in 2019, before the shock. Origins 2016 to 2018 contain 2020. If the shock matters, skill should drop and the average prediction should be too high.

# %%
rows = []
for y in range(pw.EXAM_FIRST, pw.EXAM_LAST + 1):
    m = (exam.year == y).to_numpy(); row = {"year": y, "actual": Ye[m].mean() * 100}
    for n in ["ridge", "boosted"]: row[f"pred {n}"] = pred[n][m].mean() * 100; row[f"skill {n}"] = pw.skill(Ye[m], pred[n][m], base) * 100
    rows.append(row)
yr = pd.DataFrame(rows).set_index("year")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].plot(yr.index, yr.actual, "o-", color="k", label="actual average"); axs[0].plot(yr.index, yr["pred ridge"], "o-", color=ORANGE, label="ridge average"); axs[0].plot(yr.index, yr["pred boosted"], "o-", color=BLUE, label="boosted average"); axs[0].set_xticks(yr.index); axs[1].set_xticks(yr.index); axs[0].set_xlabel("origin year"); axs[0].set_ylabel("average five-year growth (% a year)"); axs[0].legend(fontsize=8)
axs[1].bar(yr.index - 0.2, yr["skill ridge"], 0.4, color=ORANGE, label="ridge"); axs[1].bar(yr.index + 0.2, yr["skill boosted"], 0.4, color=BLUE, label="boosted"); axs[1].axhline(0, color="k", lw=0.8); axs[1].set_xlabel("origin year"); axs[1].set_ylabel("skill (%)"); axs[1].legend(fontsize=8)
for y_ in yr.index:
    rep.result(f"exam {y_} actual avg growth %", float(yr.loc[y_, "actual"])); rep.result(f"exam {y_} skill ridge", float(yr.loc[y_, "skill ridge"])); rep.result(f"exam {y_} skill boosted", float(yr.loc[y_, "skill boosted"]))
rep.fig(fig, "exam_by_origin_year", "Average actual growth goes from " + f"{yr.actual.iloc[0]:.1f}% (origin 2014) to {yr.actual.iloc[-1]:.1f}% (origin 2018). Ridge skill by origin: " + ", ".join(f"{y_} {v:+.1f}%" for y_, v in yr["skill ridge"].items()) + ". The average ridge prediction over the five years is " + f"{yr['pred ridge'].mean():.1f}% (lowest {yr['pred ridge'].min():.1f}%, highest {yr['pred ridge'].max():.1f}%).", "4. Where it fails")

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
for ax, n in zip(axs, ["ridge", "boosted"]):
    for h, col, lab in [(False, BLUE, "seen countries"), (True, RED, "hidden countries")]:
        m = (exam.hidden == h).to_numpy(); ax.scatter(pred[n][m] * 100, Ye[m] * 100, s=7, alpha=0.5, color=col, label=lab)
    ax.plot([-3, 8], [-3, 8], "k", lw=0.7); ax.set_title(n); ax.set_xlabel("predicted growth (% a year)"); ax.set_xlim(-3, 8); ax.set_ylim(-12, 12)
axs[0].set_ylabel("actual growth (% a year)"); axs[0].legend(fontsize=8)
rep.result("exam correlation ridge", float(np.corrcoef(pred["ridge"], Ye)[0, 1])); rep.result("exam correlation boosted", float(np.corrcoef(pred["boosted"], Ye)[0, 1]))
rep.fig(fig, "exam_scatter", f"Predicted against actual growth for the {len(exam):,} exam rows. Correlation: ridge {np.corrcoef(pred['ridge'], Ye)[0,1]:.2f}, boosted {np.corrcoef(pred['boosted'], Ye)[0,1]:.2f}. Predictions are tightly bunched (sd {pred['ridge'].std()*100:.1f} points) while actual growth is wide (sd {Ye.std()*100:.1f} points).", "4. Where it fails")

# %% [markdown]
# ## 5. Seen against hidden countries, and by income group
# **Why:** a model can know a country from development (its level, its habits) or meet it for the first time. Income groups tell whether the failure sits with poor or rich countries.

# %%
def sub_skill(mask, n):
    m = np.asarray(mask)
    e2 = (Ye - pred[n]) ** 2; num = np.bincount(cidx[m], weights=e2[m], minlength=ncty); den = np.bincount(cidx[m], weights=((Ye - base) ** 2)[m], minlength=ncty)
    pt = 1 - num.sum() / den.sum(); b = 1 - (draws @ num) / np.maximum(draws @ den, 1e-12); return pt * 100, *np.percentile(b, [2.5, 97.5]) * 100
grp = {"seen countries": ~exam.hidden.to_numpy(), "hidden countries": exam.hidden.to_numpy()}
inc_cut = dev.rel.quantile([.25, .5, .75]).to_numpy(); qinc = np.digitize(exam.rel.to_numpy(), inc_cut)
names_inc = ["poorest quarter", "second", "third", "richest quarter"]
for i, k in enumerate(names_inc): grp[k] = qinc == i
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True); sg = {}
for ax, keys, ttl in [(axs[0], ["seen countries", "hidden countries"], "seen or hidden"), (axs[1], names_inc, "income at the origin year (development quartiles)")]:
    for j, n in enumerate(["ridge", "boosted"]):
        for i, k in enumerate(keys):
            a, lo, hi = sub_skill(grp[k], n); sg[(n, k)] = (a, lo, hi); ax.bar(i + (j - 0.5) * 0.38, a, 0.38, color=[ORANGE, BLUE][j], label=n if i == 0 else None); ax.errorbar(i + (j - 0.5) * 0.38, a, yerr=[[a - lo], [hi - a]], color="k", capsize=3, lw=0.8)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, fontsize=8); ax.axhline(0, color="k", lw=0.8); ax.set_title(ttl); ax.legend(fontsize=8)
axs[0].set_ylabel("exam skill (%)")
for (n, k), v in sg.items(): rep.result(f"exam skill {n} / {k}", float(v[0]))
rep.fig(fig, "exam_subgroups", "Exam skill by group (ridge, boosted): " + "; ".join(f"{k} {sg[('ridge',k)][0]:+.1f}, {sg[('boosted',k)][0]:+.1f}" for k in list(grp)) + ".", "4. Where it fails")

# %%
e_r = Ye - pred["ridge"]; tab = exam.assign(pred=pred["ridge"], err=e_r).reindex(exam.assign(e=np.abs(e_r)).sort_values("e", ascending=False).index).head(10)
tab = pd.DataFrame({"country": tab.country, "origin": tab.year, "actual %/yr": (tab.g5 * 100).round(1), "predicted %/yr": (tab.pred * 100).round(1), "hidden": tab.hidden})
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.axis("off")
t = ax.table(cellText=tab.astype(str).values, colLabels=list(tab.columns), loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.3)
top10 = (np.sort(e_r ** 2)[::-1][:10].sum() / (e_r ** 2).sum())
rep.result("share of exam squared error from the 10 worst rows %", float(top10 * 100))
rep.fig(fig, "worst_misses", f"The ten worst ridge misses out of {len(exam):,} rows produce {top10:.0%} of the whole squared error. The worst is {tab.iloc[0]['country']} (origin {tab.iloc[0]['origin']}): actual {tab.iloc[0]['actual %/yr']}% a year, predicted {tab.iloc[0]['predicted %/yr']}%.", "4. Where it fails")

# %% [markdown]
# ## 6. Calibration and "I do not know" ranges
# **Why:** a point forecast with no honest range is easy to over-trust. **Calibration** asks whether predictions of 3% growth come true at 3% on average. A **prediction interval** says "growth will lie in this range 80% of the time". I build the range with a method called split conformal prediction: take the errors the model made on development countries it had not seen (held-out-country folds), and use the 80th percentile of the absolute errors as the half-width. No assumptions about the shape of the errors are needed.

# %%
cal = pd.DataFrame({"p": pred["ridge"], "y": Ye}); cal["d"] = pd.qcut(cal.p, 10, duplicates="drop"); g = cal.groupby("d", observed=True).agg(p=("p", "mean"), y=("y", "mean"), s=("y", "sem"))
fig, ax = plt.subplots(figsize=(5.8, 5.2)); ax.errorbar(g.p * 100, g.y * 100, yerr=1.96 * g.s * 100, fmt="o-", color=ORANGE); lim = [min(g.p.min(), g.y.min()) * 100 - 0.5, max(g.p.max(), g.y.max()) * 100 + 0.5]; ax.plot(lim, lim, "k", lw=0.7)
ax.set_xlabel("average predicted growth in the bin (% a year)"); ax.set_ylabel("average actual growth (% a year)")
bias = (Ye - pred["ridge"]).mean() * 100; rep.result("exam mean error ridge (points)", float(bias)); rep.result("exam mean error boosted (points)", float((Ye - pred["boosted"]).mean() * 100))
rep.fig(fig, "calibration_exam", f"Ten equal-sized bins of ridge predictions: actual growth sits below the diagonal in {int((g.y < g.p).sum())} of {len(g)} bins. On average the model over-predicts growth by {-bias:.2f} points a year (exam average growth {Ye.mean()*100:.2f}%, development average {base*100:.2f}%).", "5. Calibration and intervals")

# %%
_, oof_r, _ = pw.cv(dev, pw.ridge, lambda df: pw.group_folds(df, seed=0)); _, oof_b, _ = pw.cv(dev, lambda: pw.boosted(max_depth=cfg[0], leaf=cfg[1], iters=100), lambda df: pw.group_folds(df, seed=0))
q = {n: np.quantile(np.abs(Yd - o), 0.8) for n, o in [("ridge", oof_r), ("boosted", oof_b)]}
cov = {n: np.abs(Ye - pred[n]) <= q[n] for n in q}
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, n in zip(axs, ["ridge", "boosted"]):
    cy = pd.Series(cov[n]).groupby(exam.year.to_numpy()).mean() * 100
    ax.bar(cy.index, cy.values, color=BLUE if n == "boosted" else ORANGE); ax.axhline(80, color="k", ls="--", lw=0.8); ax.set_title(f"{n}: half-width {q[n]*100:.1f} points, coverage {cov[n].mean():.1%}"); ax.set_xlabel("origin year"); ax.set_ylim(0, 100)
axs[0].set_ylabel("share of exam rows inside the interval (%)")
for n in q: rep.result(f"conformal half-width {n} (points)", float(q[n] * 100)); rep.result(f"conformal exam coverage {n} %", float(cov[n].mean() * 100))
rep.fig(fig, "interval_coverage_by_year", f"Nominal 80% intervals (ridge half-width {q['ridge']*100:.1f} points, boosted {q['boosted']*100:.1f}) cover {cov['ridge'].mean():.1%} (ridge) and {cov['boosted'].mean():.1%} (boosted) of exam rows. Coverage by origin year, ridge: " + ", ".join(f"{y_} {v:.0f}%" for y_, v in (pd.Series(cov['ridge']).groupby(exam.year.to_numpy()).mean() * 100).items()) + ".", "5. Calibration and intervals")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4)); w = 0.38
keys = ["seen countries", "hidden countries"] + names_inc
for j, n in enumerate(["ridge", "boosted"]):
    ax.bar(np.arange(len(keys)) + (j - 0.5) * w, [cov[n][grp[k]].mean() * 100 for k in keys], w, color=[ORANGE, BLUE][j], label=n)
ax.axhline(80, color="k", ls="--", lw=0.8); ax.set_xticks(range(len(keys))); ax.set_xticklabels([k.replace(" ", "\n") for k in keys], fontsize=8); ax.set_ylabel("coverage (%)"); ax.legend(fontsize=8)
cr_ = {k: cov["ridge"][grp[k]].mean() * 100 for k in keys}
rep.fig(fig, "interval_coverage_groups", "Coverage of the nominal 80% interval by group, ridge: " + ", ".join(f"{k} {v:.0f}%" for k, v in cr_.items()) + ". A fixed-width interval cannot adapt to groups whose errors differ in size.", "5. Calibration and intervals")

# %% [markdown]
# ## 7. What the models use: two methods
# **Why:** two different ways of asking the same question should agree. **Method 1, shuffle test (permutation importance)**: shuffle one feature in the exam rows and see how much the error grows. **Method 2, partial dependence range**: set the feature to each value on a grid for all rows, average the predictions, and take the spread of that curve. If the two rank the features the same way, the story is solid.

# %%
def perm_imp(model, reps=8):
    base_e = pw.mse(Ye, model.predict(Xe)); out = {}
    for f in pw.FEATS:
        v = []
        for _ in range(reps):
            Xp = Xe.copy(); Xp[f] = rng.permutation(Xp[f].to_numpy()); v.append(pw.mse(Ye, model.predict(Xp)) - base_e)
        out[f] = np.mean(v) * 1e4
    return pd.Series(out)
def pd_range(model, f, n=15):
    grid = np.nanquantile(Xd[f], np.linspace(0.05, 0.95, n)); vals = []
    X = Xd.sample(600, random_state=0).copy()
    for gv in grid: X[f] = gv; vals.append(model.predict(X).mean())
    return grid, np.array(vals)
imp = {n: perm_imp(models[n]) for n in ["ridge", "boosted"]}
pdr = {n: pd.Series({f: np.ptp(pd_range(models[n], f)[1]) * 100 for f in pw.FEATS}) for n in ["ridge", "boosted"]}
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, n in zip(axs, ["ridge", "boosted"]):
    s = imp[n].sort_values(); ax.barh([pw.NAMES[f] for f in s.index], s.values, color=ORANGE if n == "ridge" else BLUE); ax.set_title(n); ax.set_xlabel("increase in squared error x 10,000 when shuffled")
for n in imp:
    for f in imp[n].index: rep.result(f"perm importance {n} / {f}", float(imp[n][f]))
rep.fig(fig, "permutation_importance", "Shuffle test on the exam rows. Top three for ridge: " + ", ".join(pw.NAMES[f] for f in imp["ridge"].sort_values(ascending=False).index[:3]) + "; for boosted: " + ", ".join(pw.NAMES[f] for f in imp["boosted"].sort_values(ascending=False).index[:3]) + ".", "6. Interpretation")

# %%
fig, axs = plt.subplots(2, 3, figsize=(13, 7))
top = imp["ridge"].sort_values(ascending=False).index[:3]
for k, f in enumerate(top):
    for n, col in [("ridge", ORANGE), ("boosted", BLUE)]:
        g_, v_ = pd_range(models[n], f); axs[0, k].plot(g_, v_ * 100, color=col, label=n)
    axs[0, k].set_xlabel(pw.NAMES[f]); axs[0, k].set_ylabel("average predicted growth (% a year)"); axs[0, k].legend(fontsize=8)
for k, (n, col) in enumerate([("ridge", ORANGE), ("boosted", BLUE)]):
    s = pdr[n].sort_values(); axs[1, k].barh([pw.NAMES[f] for f in s.index], s.values, color=col); axs[1, k].set_title(f"{n}: spread of the curve (points)", fontsize=9)
rho_m = {n: spearmanr(imp[n], pdr[n])[0] for n in imp}
axs[1, 2].scatter(imp["boosted"].rank(), pdr["boosted"].rank(), color=BLUE, label=f"boosted (rank corr {rho_m['boosted']:+.2f})"); axs[1, 2].scatter(imp["ridge"].rank(), pdr["ridge"].rank(), color=ORANGE, label=f"ridge (rank corr {rho_m['ridge']:+.2f})")
axs[1, 2].set_xlabel("rank by shuffle test"); axs[1, 2].set_ylabel("rank by curve spread"); axs[1, 2].legend(fontsize=8)
for n in rho_m: rep.result(f"importance method agreement {n}", float(rho_m[n]))
fig.subplots_adjust(hspace=0.5, wspace=0.55)
rep.fig(fig, "partial_dependence", f"Top row: average prediction as one feature moves, for the three features with the biggest shuffle effect in ridge. Bottom: spread of that curve for each feature, and agreement between the two methods (rank correlation ridge {rho_m['ridge']:+.2f}, boosted {rho_m['boosted']:+.2f}).", "6. Interpretation")

# %% [markdown]
# ## 8. Who catches up? The convergence thread on unseen years
# **Why:** the question of the whole study. In the exam, did poorer countries really grow faster than the USA, and did the models see it coming? Catching up means growth above the USA's growth over the same window.

# %%
exam = exam.assign(pr=pred["ridge"], pb=pred["boosted"], pbeta=pred["beta line"], qinc=[names_inc[i] for i in qinc])
gs = exam.groupby("qinc").agg(actual=("gap5", "mean"), ridge=("pr", "mean"), n=("g5", "size"), share=("gap5", lambda s: (s > 0).mean()))
usa_ = exam.g_usa5.mean()
gs["ridge_gap"] = gs.ridge - usa_; gs = gs.reindex(names_inc)
fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(np.arange(4) - 0.2, gs.actual * 100, 0.4, color=GREY, label="actual"); ax.bar(np.arange(4) + 0.2, gs.ridge_gap * 100, 0.4, color=ORANGE, label="ridge forecast")
ax.set_xticks(range(4)); ax.set_xticklabels(names_inc); ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("growth minus USA growth (points a year)"); ax.legend(fontsize=8)
for k in names_inc: rep.result(f"exam catch-up share {k} %", float(gs.loc[k, "share"] * 100)); rep.result(f"exam actual gap {k}", float(gs.loc[k, "actual"] * 100))
rep.fig(fig, "exam_catch_up_by_income", "Average growth minus USA growth over the exam windows, by income at the origin: actual " + ", ".join(f"{k} {gs.loc[k,'actual']*100:+.2f}" for k in names_inc) + "; ridge forecast " + ", ".join(f"{k} {gs.loc[k,'ridge_gap']*100:+.2f}" for k in names_inc) + ".", "7. Who converges")

# %%
y_ = (exam.gap5 > 0).astype(int).to_numpy()
def auc_boot(score):
    pt = roc_auc_score(y_, score); b = []
    for _ in range(300):
        cc = rng.choice(cs, len(cs)); idx = np.concatenate([np.flatnonzero(exam.countrycode.to_numpy() == c) for c in cc])
        if y_[idx].min() == y_[idx].max(): continue
        b.append(roc_auc_score(y_[idx], np.asarray(score)[idx]))
    return pt, *np.percentile(b, [2.5, 97.5])
aucs = {"beta line": auc_boot(pred["beta line"]), "ridge": auc_boot(pred["ridge"]), "boosted": auc_boot(pred["boosted"]), "persistence": auc_boot(pred["persistence"])}
fig, ax = plt.subplots(figsize=(7, 3.8))
for i, (n, (a, lo, hi)) in enumerate(aucs.items()): ax.errorbar(a, i, xerr=[[a - lo], [hi - a]], fmt="o", color=BLUE, capsize=4)
ax.axvline(0.5, color="k", ls="--", lw=0.8); ax.set_yticks(range(4)); ax.set_yticklabels(aucs.keys()); ax.set_xlabel("AUC for 'grows faster than the USA' (0.5 = coin flip)")
for n, v in aucs.items(): rep.result(f"exam AUC catch-up {n}", float(v[0])); rep.result(f"exam AUC catch-up {n} low", float(v[1])); rep.result(f"exam AUC catch-up {n} high", float(v[2]))
rep.fig(fig, "catch_up_auc", f"AUC (95% range) for spotting which country-windows grow faster than the USA: " + "; ".join(f"{n} {v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})" for n, v in aucs.items()) + f". {y_.mean():.0%} of exam rows catch up.", "7. Who converges")

# %%
cty = exam.groupby("countrycode").agg(actual=("g5", "mean"), pr=("pr", "mean"), rel=("rel", "mean"), hidden=("hidden", "first"))
rho_c = spearmanr(cty.actual, cty.pr)[0]; r_c = np.corrcoef(cty.actual, cty.pr)[0, 1]
fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(cty.pr[~cty.hidden] * 100, cty.actual[~cty.hidden] * 100, s=14, color=BLUE, label="seen"); ax.scatter(cty.pr[cty.hidden] * 100, cty.actual[cty.hidden] * 100, s=14, color=RED, label="hidden")
ax.set_xlabel("country average predicted growth (ridge, % a year)"); ax.set_ylabel("country average actual growth (% a year)"); ax.legend(fontsize=8)
rep.result("country-level rank corr predicted vs actual exam growth", float(rho_c))
rep.fig(fig, "country_level_exam", f"One dot per country, averaged over exam origins. Rank correlation of predicted and actual growth across the {len(cty)} countries is {rho_c:+.2f} (ordinary correlation {r_c:+.2f}).", "7. Who converges")

# %%
fig, ax = plt.subplots(figsize=(8, 4)); resid = (exam.g5 - exam.pr).groupby(exam.countrycode).mean() * 100
ccm = pd.DataFrame({"resid": resid, "rel": cty.rel}).dropna(); rr_ = spearmanr(ccm.rel, ccm.resid)[0]
ax.scatter(ccm.rel, ccm.resid, s=14, color=BLUE); ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("average log income gap to the USA at the origin years"); ax.set_ylabel("average miss: actual minus ridge forecast (points a year)")
rep.result("rank corr of income gap and ridge miss by country", float(rr_))
rep.fig(fig, "miss_by_income", f"Rank correlation between a country's income gap and its average forecast miss is {rr_:+.2f}: " + ("actual growth beat the forecast by more in richer countries than in poorer ones" if rr_ > 0 else "actual growth beat the forecast by more in poorer countries than in richer ones") + f" (mean miss across countries {ccm.resid.mean():+.2f} points).", "7. Who converges")

# %% [markdown]
# ## 9. The one-slide summary and verdicts

# %%
rows = [("random rows (what most notebooks report)", promise["boosted"]["random rows"]), ("random rows with 4-year buffer", promise["boosted"]["random rows, 4-year buffer"]), ("held-out countries", promise["boosted"]["held-out countries"]), ("forward in time", promise["boosted"]["forward in time"])]
a, lo, hi = sk["boosted"]
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[GREY, ORANGE, GREEN, BLUE][::-1]); ax.axvspan(lo, hi, color=RED, alpha=0.2); ax.axvline(a, color=RED, lw=2, label=f"exam {a:+.1f}% ({lo:+.1f} to {hi:+.1f})"); ax.legend(fontsize=8); ax.set_xlabel("boosted skill (%)")
rep.fig(fig, "headline_boosted", f"Same boosted model, five scores. A random split says {rows[0][1]:+.1f}%; the sealed exam says {a:+.1f}% (range {lo:+.1f} to {hi:+.1f}).", "8. Summary")

# %%
V = []
V.append(("E1", all(sk[n][0] < R[f"audit skill {n} / held-out countries"] for n in ["ridge", "boosted"]), f"exam ridge {sk['ridge'][0]:+.1f}% vs held-out {R['audit skill ridge / held-out countries']:+.1f}%; boosted {sk['boosted'][0]:+.1f}% vs {R['audit skill boosted / held-out countries']:+.1f}%."))
V.append(("E2", all(err[n]["random rows"] > 5 for n in err) and all(abs(err[n]["forward in time"]) < abs(err[n]["random rows"]) for n in err), f"random-row overstatement: ridge {err['ridge']['random rows']:+.1f}, boosted {err['boosted']['random rows']:+.1f} points; forward-in-time miss {err['ridge']['forward in time']:+.1f} and {err['boosted']['forward in time']:+.1f}."))
V.append(("E3", yr.loc[2016:2018, "skill ridge"].mean() < yr.loc[2014:2015, "skill ridge"].mean(), f"ridge skill mean for origins 2016 to 2018 {yr.loc[2016:2018,'skill ridge'].mean():+.1f}% vs 2014 to 2015 {yr.loc[2014:2015,'skill ridge'].mean():+.1f}%."))
V.append(("E4", sg[("ridge", "hidden countries")][0] < sg[("ridge", "seen countries")][0], f"ridge hidden {sg[('ridge','hidden countries')][0]:+.1f}% vs seen {sg[('ridge','seen countries')][0]:+.1f}%; boosted {sg[('boosted','hidden countries')][0]:+.1f}% vs {sg[('boosted','seen countries')][0]:+.1f}%."))
V.append(("E5", all(cov[n].mean() < 0.8 for n in cov), f"coverage ridge {cov['ridge'].mean():.1%}, boosted {cov['boosted'].mean():.1%}."))
V.append(("E6", 0.55 < aucs["ridge"][0] < 0.75, f"ridge AUC {aucs['ridge'][0]:.2f} (range {aucs['ridge'][1]:.2f} to {aucs['ridge'][2]:.2f}), boosted {aucs['boosted'][0]:.2f}."))
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis("off")
t = ax.table(cellText=[[g, "RIGHT" if ok else "WRONG", w] for g, ok, w in V], colLabels=["guess", "verdict", "evidence"], colWidths=[0.07, 0.1, 0.83], loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.6)
for g, ok, w in V: rep.result(f"verdict {g}", "RIGHT" if ok else "WRONG")
rep.fig(fig, "guess_verdicts_nb3", f"{sum(ok for _, ok, _ in V)} of {len(V)} exam guesses were right: " + ", ".join(f"{g} {'right' if ok else 'wrong'}" for g, ok, _ in V) + ".", "9. Verdicts")
for g, ok, w in V: say(f"**{g}: {'RIGHT' if ok else 'WRONG'}.** {w}")
