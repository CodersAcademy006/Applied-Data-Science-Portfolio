# %% [markdown]
# # Fitbit activity, part 3: the sealed exam, who it fails, and what the model uses
#
# **What is sealed.** Forecasts for 29 April to 11 May 2016 (13 days). Notebooks 00 to 02 never saw those days. Everything chosen in notebook 02 (tree settings, features, tau) is frozen in `reports/config.json` and read here. I open the exam once, score it, and write down what happened even where it disagrees with the development window.
#
# **How the exam is built.** For each person with at least 21 usable history days before 29 April and at least 7 forecast days in the exam window, the population model is trained on other people's days before 29 April, and the personal baseline uses the person's last k days before 29 April. Same recipe as window V in notebook 02, shifted two weeks later. The people are the same as in development, the dates are new. That is the real situation of a tracker user whose history was recorded and whose next fortnight is forecast.
#
# **What the exam can and cannot say.** There are about 20 people with 13 days each. Differences of a percent or two cannot be told from luck. Every range below comes from resampling whole people, and I say so when a range includes zero.
#
# **Words used here** (the ones not already explained in notebook 02)
# * **Conformal interval**: a forecast range made from the sizes of past misses. I take the 90th percentile of the absolute misses on window V (log scale) and put that distance either side of the forecast. If the people and weeks behave alike, about 90% of exam days should land inside.
# * **Permutation importance**: shuffle one input column and see how much the error grows. A big rise means the model leans on that column.
# * **Partial dependence**: the model's average forecast as one input moves through its range, all other inputs left as they are.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance, partial_dependence
from reportkit import Report, stage
from data import exam_daily, OUT_DIR, EXAM_START, EXAM_END, KS, SEED
from features import build_rows
from models import fit_pop, window_table, shrink_pred, personal_mean_pred, mae, log, unlog
from nbutil import say, verdict, Results, pct, boot_people, boot_skill
rep = Report(OUT_DIR); R = Results(rep)
C = {"blue": "#4c78a8", "orange": "#f58518", "red": "#e45756", "green": "#59a14f", "grey": "#9d9da1"}
cfg = json.load(open(PROJ / "reports" / "config.json"))
hp, tauS, tauL, FL, FS = cfg["hp"], cfg["tau_stranger"], cfg["tau_lag"], cfg["features_lag"], cfg["features_stranger"]
marker = PROJ / "reports" / "EXAM_OPENED.txt"
if marker.exists(): print("exam marker exists: this notebook has run before; a rerun gives the same numbers")
marker.write_text(f"Exam opened by notebook 03 with settings {hp}, tau stranger {tauS}, tau lag-aware {tauL}, features {FL}.\n")
print("frozen settings:", hp, "tau stranger", tauS, "tau lag-aware", tauL)
D = exam_daily(); rows = build_rows(D); rows_dev = rows[rows.date < EXAM_START]
print("forecast days in the exam window:", int(((rows.date >= EXAM_START) & (rows.date <= EXAM_END)).sum()))

# %% [markdown]
# ## 1. The ladder on the exam
# **Why:** this is the same experiment as notebook 02, section 4, on the days nobody has looked at. The two models and every history length are scored on the same forecast days (those that follow a worn day).

# %%
with stage("exam tables", 200):
    tabS = window_table(rows, EXAM_START, EXAM_END, KS, FS, hp=hp); tabL = window_table(rows, EXAM_START, EXAM_END, KS, FL, hp=hp)
tS, tL = tabS[tabS.lag1.notna()].reset_index(drop=True), tabL[tabL.lag1.notna()].reset_index(drop=True)
assert (tS.person.values == tL.person.values).all() and (tS.date.values == tL.date.values).all()
say(f"The exam has {tL.person.nunique()} people and {len(tL)} scored forecast days (of {len(tabL)}; the rest follow a not-worn day).")
R["EXAM people"] = int(tL.person.nunique()); R["EXAM scored days"] = len(tL)
ec = pd.DataFrame({"person": tL.person})
for k in KS:
    ec[f"S{k}"] = (tS.y - shrink_pred(tS, k, tauS)).abs().values; ec[f"L{k}"] = (tL.y - shrink_pred(tL, k, tauL)).abs().values
    ec[f"M{k}"] = (tS.y - personal_mean_pred(tS, k)).abs().values if k else np.nan
mS = np.array([ec[f"S{k}"].mean() for k in KS]); mL = np.array([ec[f"L{k}"].mean() for k in KS]); mM = np.array([ec[f"M{k}"].mean() if k else np.nan for k in KS])
loS, hiS = boot_people(ec, [f"S{k}" for k in KS]); loL, hiL = boot_people(ec, [f"L{k}" for k in KS])
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(KS, mS, "-o", color=C["orange"], label="stranger + personal offset"); ax.fill_between(KS, loS, hiS, color=C["orange"], alpha=.15)
ax.plot(KS, mL, "-o", color=C["blue"], label="lag-aware + personal offset"); ax.fill_between(KS, loL, hiL, color=C["blue"], alpha=.15)
ax.plot(KS[1:], mM[1:], "-s", color=C["grey"], label="person's plain average of k days"); ax.axhline(mL[0], color=C["blue"], ls=":", lw=1)
ax.set_xlabel("days of the person's own history (k)"); ax.set_ylabel("MAE in steps on the exam"); ax.legend()
cross = next((k for k, v in zip(KS, mS) if v <= mL[0] * 1.05), None)
rep.fig(fig, "exam_cold_start_curve", f"On the sealed exam the stranger model is off by {mS[0]:,.0f} steps with no history and {mS[-1]:,.0f} with {KS[-1]} days of history; the lag-aware model with no history is off by {mL[0]:,.0f} (dotted). The stranger gets within 5% of it at k = {cross}. Shaded: 95% ranges from resampling people.", "The exam")
for k in (0, 7, 14, 21):
    R[f"EXAM MAE stranger + offset, k={k}"] = round(float(mS[KS.index(k)]), 1); R[f"EXAM MAE lag-aware + offset, k={k}"] = round(float(mL[KS.index(k)]), 1)
R["EXAM k where stranger reaches within 5% of lag-aware"] = cross
verdict("B (again, on the exam)", "a stranger model plus 14 days of personal baseline gets within 5% of the lag-aware model", mS[KS.index(14)] <= mL[0] * 1.05, f"stranger + 14 days {mS[KS.index(14)]:,.0f} against lag-aware with no history {mL[0]:,.0f} ({(mS[KS.index(14)]/mL[0]-1)*100:+.1f}%).")

# %%
rg = np.array([boot_skill(ec, f"L{k}", "L0") if k else (0, 0) for k in KS]); sk = 1 - mL / mL[0]
fig, ax = plt.subplots(figsize=(9, 4.4)); ax.plot(KS, 100 * sk, "-o", color=C["blue"]); ax.fill_between(KS, 100 * rg[:, 0], 100 * rg[:, 1], color=C["blue"], alpha=.15); ax.axhline(0, color="k", lw=1)
ax.set_xlabel("days of the person's own history (k)"); ax.set_ylabel("error cut compared with no history (%)")
bk = KS[int(np.argmax(sk))]
rep.fig(fig, "exam_lag_aware_gain", f"On the exam, a personal offset on top of the lag-aware model changes the error by {100*sk[KS.index(14)]:.1f}% at k = 14 and {100*sk[-1]:.1f}% at k = 21 (95% ranges {100*rg[KS.index(14), 0]:.1f}% to {100*rg[KS.index(14), 1]:.1f}% and {100*rg[-1, 0]:.1f}% to {100*rg[-1, 1]:.1f}%). The best k is {bk} with {100*sk.max():.1f}%.", "The exam")
R["EXAM gain of lag-aware + offset vs lag-aware alone, k=14 (%)"] = round(100 * float(sk[KS.index(14)]), 2); R["EXAM gain range low k=14 (%)"] = round(100 * float(rg[KS.index(14), 0]), 2); R["EXAM gain range high k=14 (%)"] = round(100 * float(rg[KS.index(14), 1]), 2)
R["EXAM gain of lag-aware + offset, k=21 (%)"] = round(100 * float(sk[-1]), 2)

# %%
rgS = np.array([boot_skill(ec, f"S{k}", "S0") if k else (0, 0) for k in KS]); skS = 1 - mS / mS[0]
fig, ax = plt.subplots(figsize=(9, 4.4)); ax.plot(KS, 100 * skS, "-o", color=C["orange"]); ax.fill_between(KS, 100 * rgS[:, 0], 100 * rgS[:, 1], color=C["orange"], alpha=.15)
ax.set_xlabel("days of the person's own history (k)"); ax.set_ylabel("error cut compared with no history (%)")
rep.fig(fig, "exam_stranger_gain", f"For the stranger model, personal history cuts the error by {100*skS[KS.index(7)]:.0f}% at 7 days, {100*skS[KS.index(14)]:.0f}% at 14 days and {100*skS[-1]:.0f}% at 21 days (95% range at 14 days: {100*rgS[KS.index(14), 0]:.0f}% to {100*rgS[KS.index(14), 1]:.0f}%).", "The exam")
R["EXAM stranger gain at k=14 (%)"] = round(100 * float(skS[KS.index(14)]), 1); R["EXAM stranger gain at k=7 (%)"] = round(100 * float(skS[KS.index(7)]), 1)

# %%
dev = {}  # the development curves again, read from notebook 02's saved results for the comparison
fig, ax = plt.subplots(figsize=(7.5, 4)); labs = ["stranger,\nno history", "stranger\n+ 14 days", "lag-aware,\nno history", "lag-aware\n+ 14 days"]
vdev = [R.get("V MAE stranger, k=0"), R.get("V MAE stranger + offset, k=14"), R.get("V MAE lag-aware, k=0"), R.get("V MAE lag-aware + offset, k=14")]
vex = [mS[0], mS[KS.index(14)], mL[0], mL[KS.index(14)]]
x = np.arange(4); ax.bar(x - .2, vdev, .4, color=C["grey"], label="development window V"); ax.bar(x + .2, vex, .4, color=C["blue"], label="sealed exam"); ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("MAE in steps"); ax.legend()
ch = [vex[i] / vdev[i] - 1 for i in range(4)]
rep.fig(fig, "dev_vs_exam", f"The exam errors are {ch[0]*100:+.0f}%, {ch[1]*100:+.0f}%, {ch[2]*100:+.0f}% and {ch[3]*100:+.0f}% against the development window for the four models shown, left to right. A gap is expected: the exam days are two weeks later and the settings were picked on window V.", "The exam")
R["EXAM vs V error change, lag-aware no history (%)"] = round(100 * float(ch[2]), 1)

# %% [markdown]
# ## 2. Simple rules on the same days
# **Why:** a reader should see the models next to the rules anyone could run.

# %%
tr = rows_dev; wkmed = tr.groupby("dow").y.median(); gmed = tr.y.median()
eb = pd.DataFrame({"person": tL.person, "crowd median": (tL.y - gmed).abs(), "crowd median by weekday": (tL.y - tL.dow.map(wkmed)).abs(), "same as yesterday": (tL.y - tL.lag1).abs(),
                   "last 7-day average": (tL.y - tL.m7).abs(), "stranger model": (tL.y - unlog(tS.popf)).abs(), "lag-aware model": (tL.y - unlog(tL.popf)).abs(), "lag-aware + 14-day offset": ec["L14"].values})
cols = list(eb.columns[1:]); mb = eb[cols].mean(); lb, hb = boot_people(eb, cols)
fig, ax = plt.subplots(figsize=(9, 4.4)); ax.barh(cols[::-1], mb[cols[::-1]], color=[C["blue"] if "model" in c or "offset" in c else C["grey"] for c in cols[::-1]], xerr=[mb[cols[::-1]] - lb[::-1], hb[::-1] - mb[cols[::-1]]], capsize=3); ax.set_xlabel("MAE in steps on the exam")
rep.fig(fig, "exam_baselines", f"On {len(eb)} exam days: crowd median {mb['crowd median']:,.0f}, same as yesterday {mb['same as yesterday']:,.0f}, last 7-day average {mb['last 7-day average']:,.0f}, lag-aware model {mb['lag-aware model']:,.0f}, lag-aware plus 14-day offset {mb['lag-aware + 14-day offset']:,.0f}. The best simple rule is the {mb[['crowd median','crowd median by weekday','same as yesterday','last 7-day average']].idxmin()}.", "The exam")
for c in cols: R[f"EXAM MAE {c}"] = round(float(mb[c]), 1)
best_rule = mb[["crowd median", "crowd median by weekday", "same as yesterday", "last 7-day average"]].idxmin()
sk_rule = boot_skill(eb, "lag-aware model", best_rule)
R["EXAM best simple rule"] = best_rule; R["EXAM lag-aware skill over best rule"] = round(float(1 - mb["lag-aware model"] / mb[best_rule]), 4)
say(f"**Result.** The lag-aware model cuts the error of the best simple rule ({best_rule}) by {pct(1 - mb['lag-aware model'] / mb[best_rule])} (95% range {pct(sk_rule[0])} to {pct(sk_rule[1])}).")

# %% [markdown]
# ## 3. Who the exam fails
# **Why:** an average hides the people for whom the forecast is poor. I look at each person, at the weekday, at activity level, and at who gains from history (guess D again).

# %%
pe = eb.groupby("person")[["lag-aware model", "lag-aware + 14-day offset"]].mean().sort_values("lag-aware model")
fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(pe)); ax.bar(x - .2, pe["lag-aware model"], .4, color=C["blue"], label="lag-aware"); ax.bar(x + .2, pe["lag-aware + 14-day offset"], .4, color=C["green"], label="lag-aware + 14-day offset")
ax.set_xticks(x); ax.set_xticklabels(pe.index, rotation=90, fontsize=7); ax.set_ylabel("MAE in steps"); ax.legend()
better = int((pe.iloc[:, 1] < pe.iloc[:, 0]).sum())
rep.fig(fig, "exam_error_by_person", f"Person by person, the 14-day offset lowers the error for {better} of {len(pe)} people. Individual errors run from {pe.iloc[:, 0].min():,.0f} to {pe.iloc[:, 0].max():,.0f} steps for the lag-aware model: the person you forecast matters more than the method.", "Who the exam fails")
R["EXAM people helped by 14-day offset"] = f"{better} of {len(pe)}"; R["EXAM worst person MAE (lag-aware)"] = round(float(pe.iloc[:, 0].max()), 1); R["EXAM best person MAE (lag-aware)"] = round(float(pe.iloc[:, 0].min()), 1)

# %%
hist_ = rows_dev
dist = {}
for p in tL.person.unique():
    h = hist_[hist_.person == p].sort_values("date").y.values[-21:]; o = hist_[hist_.person != p].y; dist[p] = abs(log(h).mean() - log(o).mean())
ecp = ec.groupby("person").mean(); gl = 1 - ecp["L21"] / ecp["L0"]; gs = 1 - ecp["S21"] / ecp["S0"]; dd = pd.Series(dist).reindex(gl.index)
rho_l, rho_s = spearmanr(dd, gl)[0], spearmanr(dd, gs)[0]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, g, ttl, r_ in zip(axs, [gs, gl], ["stranger model", "lag-aware model"], [rho_s, rho_l]):
    ax.scatter(dd, 100 * g, color=C["blue"]); ax.axhline(0, color="k", lw=1); ax.set_xlabel("distance from the crowd (log steps)"); ax.set_title(f"{ttl}: rank correlation {r_:.2f}", fontsize=10)
axs[0].set_ylabel("error cut by 21 days of history (%)")
rep.fig(fig, "exam_gain_vs_distance", f"On the exam, the link between distance from the crowd and the gain from 21 days of history has rank correlation {rho_s:.2f} for the stranger model and {rho_l:.2f} for the lag-aware model ({len(dd)} people).", "Who the exam fails")
verdict("D (again, on the exam)", "the gain is larger for people far from the crowd (rank correlation above 0.3, lag-aware model)", rho_l > .3, f"lag-aware {rho_l:.2f}, stranger {rho_s:.2f}.")
R["EXAM rank correlation distance vs gain, lag-aware"] = round(float(rho_l), 3); R["EXAM rank correlation distance vs gain, stranger"] = round(float(rho_s), 3)

# %%
tL["fc"] = shrink_pred(tL, 14, tauL); tL["ae"] = (tL.y - tL.fc).abs(); tL["res"] = tL.y - tL.fc; names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
wk = tL.groupby("dow").ae.agg(["mean", "size"]).reindex(range(7))
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(names, wk["mean"], color=C["blue"]); ax.set_ylabel("MAE in steps")
rep.fig(fig, "exam_error_by_weekday", f"By weekday of the forecast, exam errors run from {wk['mean'].min():,.0f} ({names[int(wk['mean'].idxmin())]}, {int(wk.loc[wk['mean'].idxmin(), 'size'])} days) to {wk['mean'].max():,.0f} ({names[int(wk['mean'].idxmax())]}, {int(wk.loc[wk['mean'].idxmax(), 'size'])} days).", "Who the exam fails")

# %%
lvl = pd.qcut(tL.groupby("person").y.transform("mean"), 4, labels=["least active quarter", "second", "third", "most active quarter"])
lv = tL.groupby(lvl, observed=True).agg(ae=("ae", "mean"), y=("y", "mean"))
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(lv.index.astype(str), lv.ae, color=C["blue"]); ax.set_ylabel("MAE in steps")
rep.fig(fig, "exam_error_by_activity", f"Errors by activity quarter: {lv.ae.iloc[0]:,.0f} steps for the least active people ({pct(lv.ae.iloc[0] / lv.y.iloc[0], 0)} of their steps) and {lv.ae.iloc[-1]:,.0f} for the most active ({pct(lv.ae.iloc[-1] / lv.y.iloc[-1], 0)}).", "Who the exam fails")

# %%
cb = pd.qcut(tL.fc, 6); cc = tL.groupby(cb, observed=True).agg(fc=("fc", "mean"), y=("y", "mean"), n=("y", "size"))
fig, ax = plt.subplots(figsize=(5.5, 5.2)); ax.plot(cc.fc, cc.y, "-o", color=C["blue"]); lim = [0, max(cc.fc.max(), cc.y.max()) * 1.05]; ax.plot(lim, lim, "k--", lw=1); ax.set_xlabel("average forecast in the group (steps)"); ax.set_ylabel("average actual in the group (steps)")
rep.fig(fig, "exam_calibration", f"Six groups of exam forecasts by size: the group averages of forecast and actual differ by at most {np.abs(cc.y - cc.fc).max():,.0f} steps, and the total forecast is {pct(tL.fc.sum() / tL.y.sum() - 1)} off the total actual.", "Who the exam fails")
R["EXAM total forecast vs total actual"] = round(float(tL.fc.sum() / tL.y.sum() - 1), 4)

# %%
pick = list(tL.groupby("person").size().sort_values(ascending=False).index[:6])
fig, axs = plt.subplots(2, 3, figsize=(13, 6), sharey=False)
for a, p in zip(axs.ravel(), pick):
    g = tL[tL.person == p].sort_values("date"); a.plot(g.date, g.y, "-o", ms=3, color="k", label="actual"); a.plot(g.date, g.fc, "-o", ms=3, color=C["green"], label="lag-aware + 14 days"); a.plot(g.date, unlog(g.popf), "--", color=C["blue"], label="lag-aware alone")
    a.set_title(p, fontsize=9); a.tick_params(axis="x", labelrotation=60, labelsize=7)
axs[0, 0].legend(fontsize=7); fig.supylabel("steps"); fig.tight_layout()
rep.fig(fig, "exam_examples", f"Six people with the most scored exam days: actual steps (black) against the two forecasts. The model follows each person's level and misses the single high and low days.", "Who the exam fails")

# %% [markdown]
# ## 4. How sure can a forecast be?
# **Why:** a decision-maker (a coach, a health app) cares about a range, not a single number. The width of a 90% range is a second place where personal history can pay off: the same coverage with a narrower range.

# %%
q = {"stranger, no history": cfg["dev_resid_q90_stranger0"], "stranger + 14 days": cfg["dev_resid_q90_stranger14"], "lag-aware, no history": cfg["dev_resid_q90_lag0"], "lag-aware + 14 days": cfg["dev_resid_q90_lag14"]}
fcs = {"stranger, no history": unlog(tS.popf), "stranger + 14 days": shrink_pred(tS, 14, tauS), "lag-aware, no history": unlog(tL.popf), "lag-aware + 14 days": shrink_pred(tL, 14, tauL)}
cov, wid = {}, {}
for m, f in fcs.items():
    f = np.asarray(f); lo_, hi_ = np.expm1(np.log1p(f) - q[m]), np.expm1(np.log1p(f) + q[m]); cov[m] = float(((tL.y >= lo_) & (tL.y <= hi_)).mean()); wid[m] = float(np.median(hi_ - lo_))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); axs[0].bar(list(cov), [100 * v for v in cov.values()], color=C["blue"]); axs[0].axhline(90, color="k", ls="--", lw=1); axs[0].set_ylabel("exam days inside the 90% range (%)"); axs[0].tick_params(axis="x", labelrotation=20, labelsize=8)
axs[1].bar(list(wid), list(wid.values()), color=C["orange"]); axs[1].set_ylabel("median width of the range (steps)"); axs[1].tick_params(axis="x", labelrotation=20, labelsize=8)
rep.fig(fig, "exam_intervals", f"The 90% ranges were sized on window V. On the exam they cover {100*cov['stranger, no history']:.0f}% (stranger), {100*cov['stranger + 14 days']:.0f}% (stranger + 14 days), {100*cov['lag-aware, no history']:.0f}% (lag-aware) and {100*cov['lag-aware + 14 days']:.0f}% (lag-aware + 14 days). Median widths: {wid['stranger, no history']:,.0f}, {wid['stranger + 14 days']:,.0f}, {wid['lag-aware, no history']:,.0f} and {wid['lag-aware + 14 days']:,.0f} steps.", "How sure can a forecast be")
for m in cov: R[f"EXAM 90% range coverage, {m}"] = round(cov[m], 3); R[f"EXAM 90% range median width, {m}"] = round(wid[m], 0)

# %%
res_l = np.log1p(tL.y) - np.log1p(tL.fc)
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(res_l, bins=40, color=C["blue"]); ax.axvline(cfg["dev_resid_q90_lag14"], color="k", ls="--", lw=1); ax.axvline(-cfg["dev_resid_q90_lag14"], color="k", ls="--", lw=1)
ax.set_xlabel("actual minus forecast, log scale (dashed: the 90% range set on window V)"); ax.set_ylabel("exam forecast days")
rep.fig(fig, "exam_residual_log", f"On a log scale the exam misses are spread around {res_l.median():.2f} (median); {pct((res_l.abs() > cfg['dev_resid_q90_lag14']).mean())} of days fall outside the dashed 90% range, against the 10% aimed for. A quarter of people-days are off by more than {np.quantile(res_l.abs(), .75):.2f} on this scale, about {pct(np.expm1(np.quantile(res_l.abs(), .75)))}.", "How sure can a forecast be")

# %% [markdown]
# ## 5. What not-worn days do on the exam (guess F again)
# **Why:** same check as notebook 02: rebuild every step with zeros kept, then score on worn exam days only.

# %%
rows_raw = build_rows(D, wear_filter=False)
tR = window_table(rows_raw, EXAM_START, EXAM_END, KS, FL, hp=hp)
tR = tR[tR.lag1.notna() & (tR.worn_y == 1)].merge(tL[["person", "date"]], on=["person", "date"]).reset_index(drop=True)
tCl = tL.set_index(["person", "date"]).loc[list(zip(tR.person, tR.date))].reset_index()
e_nw = pd.DataFrame({"person": tR.person, "clean, no history": (tCl.y - unlog(tCl.popf)).abs().values, "zeros kept, no history": (tR.y - unlog(tR.popf)).abs().values,
                     "clean, plain 14-day average": (tCl.y - personal_mean_pred(tCl, 14)).abs().values, "zeros kept, plain 14-day average": (tR.y - personal_mean_pred(tR, 14)).abs().values})
cn = list(e_nw.columns[1:]); mn = e_nw[cn].mean(); ln, hn = boot_people(e_nw, cn)
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.barh(cn[::-1], mn[cn[::-1]], color=[C["red"] if "zeros" in c else C["blue"] for c in cn[::-1]], xerr=[mn[cn[::-1]] - ln[::-1], hn[::-1] - mn[cn[::-1]]], capsize=3); ax.set_xlabel("MAE in steps on worn exam days")
i1, i2 = mn["zeros kept, no history"] / mn["clean, no history"] - 1, mn["zeros kept, plain 14-day average"] / mn["clean, plain 14-day average"] - 1
rep.fig(fig, "exam_zeros_cost", f"On {len(e_nw)} worn exam days, keeping zeros changes the error of the model with no history by {i1*100:+.1f}% and of the plain 14-day average by {i2*100:+.1f}%.", "What not-worn days do")
verdict("F (again, on the exam)", "keeping zeros makes the forecast at least 10% worse on worn days", max(i1, i2) >= .10, f"the model with no history changes by {i1*100:+.1f}% and the plain 14-day average by {i2*100:+.1f}%; the guess holds if either rises by 10% or more.")
R["EXAM zeros kept: extra error, model"] = round(float(i1), 4); R["EXAM zeros kept: extra error, plain 14-day average"] = round(float(i2), 4)

# %% [markdown]
# ## 6. What the population model uses (two methods)
# **Why:** two different methods should agree on which inputs matter before I believe a story about them. The model is refitted on all forecast days before 29 April (every person) because here the question is what the model learned, not how it forecasts a stranger.

# %%
Xtr = rows_dev[rows_dev.y.notna()]; m = fit_pop(Xtr, FL, hp); ex = rows[(rows.date >= EXAM_START) & (rows.date <= EXAM_END) & rows.lag1.notna()]
base_mae = mae(ex.y, unlog(m.predict(ex[FL]))); pi = {}
rs = np.random.default_rng(SEED)
for f in FL:
    inc = []
    for _ in range(10):
        e2 = ex.copy(); e2[f] = rs.permutation(e2[f].values); inc.append(mae(e2.y, unlog(m.predict(e2[FL]))) - base_mae)
    pi[f] = np.mean(inc)
pi = pd.Series(pi).sort_values()
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(pi.index, pi.values, color=C["blue"]); ax.set_xlabel("rise in MAE (steps) when the column is shuffled")
rep.fig(fig, "importance_permutation", f"Shuffling a column and re-scoring the exam: the biggest rise comes from {pi.index[-1]} (+{pi.iloc[-1]:,.0f} steps), then {pi.index[-2]} (+{pi.iloc[-2]:,.0f}). The weekday columns raise the error by {pi.get('dow', 0):,.0f} and {pi.get('wkend', 0):,.0f} steps.", "What the model uses")

# %%
pdr = {}
fig, axs = plt.subplots(3, 3, figsize=(12, 9)); 
for a, f in zip(axs.ravel(), FL):
    Xf = ex[FL].astype(float); Xf = Xf[Xf[f].notna()]
    r_ = partial_dependence(m, Xf, [f], grid_resolution=15, kind="average", method="brute"); xs, ys = r_["grid_values"][0], r_["average"][0]
    a.plot(xs, unlog(ys), "-o", ms=3, color=C["blue"]); a.set_xlabel(f); pdr[f] = float(unlog(ys).max() - unlog(ys).min())
for a in axs.ravel()[len(FL):]: a.axis("off")
[axs[i, 0].set_ylabel("average forecast (steps)") for i in range(3)]
pds = pd.Series(pdr).sort_values()
rep.fig(fig, "importance_partial_dependence", f"The average forecast moves most with {pds.index[-1]} (a range of {pds.iloc[-1]:,.0f} steps across its values), then {pds.index[-2]} ({pds.iloc[-2]:,.0f}). Weekday moves it by {pds.get('dow', 0):,.0f} steps.", "What the model uses")
rho_m = spearmanr(pi.reindex(pds.index), pds)[0]
say(f"**Agreement.** The two methods rank the {len(FL)} inputs with rank correlation {rho_m:.2f}. Permutation importance puts {pi.index[-1]} first; partial dependence puts {pds.index[-1]} first. The last-week columns carry overlapping information (yesterday is part of the 3-day and 7-day averages), so shuffling one column leaves its relatives to stand in, which shrinks its permutation score; partial dependence has no such cover and shows the full sensitivity.")
R["EXAM importance methods rank correlation"] = round(float(rho_m), 3); R["EXAM top input by permutation"] = pi.index[-1]; R["EXAM top input by partial dependence"] = pds.index[-1]

# %%
fig, ax = plt.subplots(figsize=(6, 5)); ax.scatter(pds.reindex(pi.index), pi.values, color=C["blue"])
placed = []
for f in pi[pi.index].sort_values().index:
    near = sum(abs(pds[f] - x) < .12 * pds.max() and abs(pi[f] - y) < .05 * (pi.max() - pi.min()) for x, y in placed); placed.append((pds[f], pi[f]))   # stack the names of points that sit on top of each other
    ax.annotate(f, (pds[f], pi[f]), fontsize=8, xytext=(3, 3 + 9 * near), textcoords="offset points")
ax.set_xlabel("partial-dependence range (steps)"); ax.set_ylabel("permutation importance (steps)")
rep.fig(fig, "importance_agreement", f"Each point is one input. Rank correlation between the two methods is {rho_m:.2f}; the two methods {'agree' if rho_m > .6 else 'only partly agree'} on which inputs matter.", "What the model uses")
json.dump(rep.res, open(rep.res_f, "w"), indent=1, default=float)
