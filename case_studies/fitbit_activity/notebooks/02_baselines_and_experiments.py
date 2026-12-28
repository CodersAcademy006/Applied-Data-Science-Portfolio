# %% [markdown]
# # Fitbit activity, part 2: strangers, recent days and a personal baseline
#
# **The one idea of this study.** A forecast for tomorrow's steps can know three different amounts about a person:
# 1. **Nothing** (a "stranger" model): only the weekday. It has seen other people, never this one.
# 2. **The last week** (a "lag-aware" model): yesterday, the day before, the 7-day average, the same weekday a week ago.
# 3. **A personal baseline built from k days of the person's own history**, laid on top of either of the above.
#
# The usual notebook on this data mixes all days of all people into one random split, so it never asks the question this study asks: *how many days of a person's own history are worth having, and how much of that value the last week of steps already gives for free?* Here the population model never sees the person it forecasts (people are held out), and it never sees dates after the forecast window (time is held out).
#
# **The guesses (written before any number below):**
# * **A.** A random split of rows (the usual shortcut) makes the model look at least 10% better than a person-held-out split.
# * **B.** A stranger model plus a personal baseline from 14 days reaches the error of the lag-aware model with no personal baseline (within 5%).
# * **C.** Shrinking the personal baseline (trusting it only a little when k is small) beats using the person's plain average for every k up to 7.
# * **D.** The personal baseline helps most for people far from the crowd's average (rank correlation above 0.3).
# * **E.** Adding last night's sleep to the lag-aware model changes its error by less than 1%.
# * **F.** Keeping not-worn days as zeros (the quick way) makes the forecast at least 10% worse on the days that were worn, for the model with no history or for the plain 14-day average.
# * **G.** The population model beats "same as yesterday" by more than 10%.
#
# **Words used here**
# * **MAE (mean absolute error)**: the average of |forecast minus actual| in steps. Lower is better. 2,800 means "off by 2,800 steps on an average day".
# * **Leave-one-person-out**: to forecast person P, train on everyone except P. P's own days never reach the model.
# * **Window**: a block of 14 forecast days. Window V (15 to 28 April) is for development. The sealed exam window (29 April to 11 May) is not touched here.
# * **History of k days**: the person's last k usable days before the window starts. It is frozen: I picture a person who installed the tracker k days ago and ask what the forecast can do with that.
# * **Personal offset**: the average miss of the population model over the person's k history days (actual minus forecast, on a log scale). Adding it to a forecast shifts the forecast toward the person.
# * **Shrinkage with tau**: the offset is trusted k/(k+tau) of the way. With few days it is trusted a little, with many days almost fully. tau is chosen on window V.
# * **Log scale**: steps are modelled as log(1 + steps), so a miss of 0.1 means about 10% too high or too low. Forecasts are turned back to steps before I compute any error.

# %%
import sys, pathlib, warnings, json, itertools
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GroupKFold
from reportkit import Report, stage
from data import dev_daily, OUT_DIR, V_START, V_END, KS, SEED
from features import build_rows, POP, POP_NO_SLEEP
from models import HP, fit_pop, window_table, shrink_pred, personal_mean_pred, mae, log, unlog
from nbutil import say, verdict, Results, pct, boot_people, boot_skill
rep = Report(OUT_DIR); R = Results(rep)
C = {"blue": "#4c78a8", "orange": "#f58518", "red": "#e45756", "green": "#59a14f", "grey": "#9d9da1", "purple": "#b279a2"}
rng = np.random.default_rng(SEED)
d = dev_daily(); rows = build_rows(d)
STRANGER = ["dow", "wkend"]
print(len(rows), "forecast days before the exam,", rows.person.nunique(), "people; window V =", V_START.date(), "to", V_END.date())

# %% [markdown]
# ## 1. Yardsticks: what a forecast must beat
# **Why:** an error of 2,800 steps means nothing alone. A simple rule that anyone could run sets the bar. I build the window-V table once (it holds the population model's forecast and the personal baselines for every person who has at least 21 history days and 7 forecast days in the window), then score rules and models on the same days.

# %%
with stage("window V, lag-aware", 120):
    tabL = window_table(rows, V_START, V_END, KS, POP_NO_SLEEP)
tab = tabL[tabL.lag1.notna()].reset_index(drop=True)           # same days for every method: yesterday must have been worn
say(f"Window V has {len(tabL)} forecast days for {tabL.person.nunique()} people; {len(tab)} of them follow a worn day and are scored.")
R["window V people"] = int(tab.person.nunique()); R["window V scored days"] = len(tab)
train_med = rows[rows.date < V_START].y.median()
wkmed = rows[rows.date < V_START].groupby("dow").y.median()
err = pd.DataFrame({"person": tab.person, "date": tab.date, "y": tab.y})
err["crowd median"] = (tab.y - train_med).abs()
err["crowd median by weekday"] = (tab.y - tab.dow.map(wkmed)).abs()
err["same as yesterday"] = (tab.y - tab.lag1).abs()
err["same weekday last week"] = (tab.y - tab.sw).abs()
err["last 7-day average"] = (tab.y - tab.m7).abs()
err["population model"] = (tab.y - unlog(tab.popf)).abs()
cols = list(err.columns[3:])
sw_ok = tab.sw.notna()
base = err[cols].mean(); lo, hi = boot_people(err, cols)
fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(cols[::-1], base[cols[::-1]], color=[C["blue"] if c == "population model" else C["grey"] for c in cols[::-1]], xerr=[base[cols[::-1]] - lo[::-1], hi[::-1] - base[cols[::-1]]], capsize=3)
ax.set_xlabel("mean absolute error in steps (lower is better)")
rep.fig(fig, "baseline_ladder", f"Rules and the population model on {len(tab)} forecast days: the crowd median misses by {base['crowd median']:,.0f} steps, yesterday by {base['same as yesterday']:,.0f}, the last 7-day average by {base['last 7-day average']:,.0f} and the population model by {base['population model']:,.0f}. Bars show 95% ranges from resampling people.", "Yardsticks")
for c in cols: R[f"V MAE {c}"] = round(float(base[c]), 1)
gain_y = 1 - base["population model"] / base["same as yesterday"]
verdict("G", "the population model beats 'same as yesterday' by more than 10%", gain_y > .10, f"population model {base['population model']:,.0f} against yesterday {base['same as yesterday']:,.0f}: {pct(gain_y)} lower error (95% range {pct(boot_skill(err, 'population model', 'same as yesterday')[0])} to {pct(boot_skill(err, 'population model', 'same as yesterday')[1])}).")
R["V skill of population model over yesterday"] = round(float(gain_y), 4)

# %%
pe = err.groupby("person")[["same as yesterday", "population model"]].mean().sort_values("population model")
fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(pe)); ax.bar(x - .2, pe["same as yesterday"], .4, color=C["grey"], label="same as yesterday"); ax.bar(x + .2, pe["population model"], .4, color=C["blue"], label="population model")
ax.set_xticks(x); ax.set_xticklabels(pe.index, rotation=90, fontsize=7); ax.set_ylabel("MAE in steps"); ax.legend()
better = int((pe["population model"] < pe["same as yesterday"]).sum())
rep.fig(fig, "baseline_error_by_person", f"The population model has the lower error for {better} of {len(pe)} people. Errors differ a lot between people: from {pe['population model'].min():,.0f} to {pe['population model'].max():,.0f} steps for the population model.", "Yardsticks")

# %%
res = tab.y - unlog(tab.popf)
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(res, bins=50, color=C["blue"]); ax.axvline(0, color="k", lw=1); ax.set_xlabel("actual minus population forecast (steps)"); ax.set_ylabel("forecast days")
rep.fig(fig, "population_residuals", f"The population model's misses are centred near zero (median {res.median():,.0f} steps) and have a long right tail: {pct((res > 5000).mean())} of days are more than 5,000 steps above the forecast, {pct((res < -5000).mean())} more than 5,000 below.", "Yardsticks")

# %% [markdown]
# ## 2. The split check (guess A)
# **Why:** if I shuffle all forecast days and cut at random, the model trains on the days right next to the ones it is tested on, for the same person. The features also overlap: the "7 days ago" value of one row is the target of another. I measure how much that flatters the score. Same model, same features, three ways of cutting.

# %%
dv = rows[rows.date < V_END + pd.Timedelta(days=1)].reset_index(drop=True); dv = dv[dv.lag1.notna()].reset_index(drop=True)
def oof(splitter, groups=None):
    p = np.zeros(len(dv))
    for tr, te in splitter.split(dv, groups=groups) if groups is not None else splitter.split(dv):
        p[te] = fit_pop(dv.iloc[tr], POP_NO_SLEEP).predict(dv.iloc[te][POP_NO_SLEEP])
    return unlog(p)
with stage("split check", 120):
    p_rand = oof(KFold(5, shuffle=True, random_state=SEED)); p_pers = oof(GroupKFold(5), dv.person.values)
e_split = pd.DataFrame({"person": dv.person, "random rows": (dv.y - p_rand).abs(), "held-out people": (dv.y - p_pers).abs()})
m_s = e_split[["random rows", "held-out people"]].mean(); l_s, h_s = boot_people(e_split, ["random rows", "held-out people"])
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(m_s.index, m_s.values, color=[C["orange"], C["blue"]], yerr=[m_s.values - l_s, h_s - m_s.values], capsize=4); ax.set_ylabel("MAE in steps")
infl = 1 - m_s["random rows"] / m_s["held-out people"]
rep.fig(fig, "split_inflation", f"The same model scores {m_s['random rows']:,.0f} steps of error when rows are shuffled at random and {m_s['held-out people']:,.0f} when whole people are held out, so the shuffle flatters it by {pct(infl)} ({len(dv):,} forecast days).", "The split check")
verdict("A", "a random split looks at least 10% better than a person-held-out split", infl >= .10, f"random rows {m_s['random rows']:,.0f}, held-out people {m_s['held-out people']:,.0f}: {pct(infl)} lower error for the shuffle.")
R["split inflation: random rows vs held-out people"] = round(float(infl), 4)

# %%
pp_ = e_split.groupby("person")[["random rows", "held-out people"]].mean()
fig, ax = plt.subplots(figsize=(5.5, 5.2)); ax.scatter(pp_["held-out people"], pp_["random rows"], color=C["blue"]); lim = [0, pp_.values.max() * 1.05]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("person's MAE when people are held out"); ax.set_ylabel("person's MAE with a random split")
lower = int((pp_["random rows"] < pp_["held-out people"]).sum())
rep.fig(fig, "split_inflation_by_person", f"The shuffled split gives a lower error than the held-out split for {lower} of {len(pp_)} people (points under the line).", "The split check")

# %% [markdown]
# **Note 1.** From here on every number uses the held-out design: leave-one-person-out and only dates before the forecast window. That makes the scores honest and a bit worse than a shuffled split would have shown.
#
# ## 3. Tuning the population model (window V only)
# **Why:** a few settings of the boosted trees (depth and number of rounds) and one question about the feature set. The grid is small on purpose: with 23 people a large search would only fit noise.

# %%
grid = {}
with stage("grid", 200):
    for depth, it in itertools.product([2, 3, 5], [60, 150]):
        t = window_table(rows, V_START, V_END, [0], POP_NO_SLEEP, hp=dict(max_depth=depth, max_iter=it)); t = t[t.lag1.notna()]
        grid[(depth, it)] = mae(t.y, unlog(t.popf))
gm = pd.Series(grid).unstack()
fig, ax = plt.subplots(figsize=(5.5, 3.6)); im = ax.imshow(gm.values, cmap="viridis_r", aspect="auto"); ax.set_xticks(range(len(gm.columns))); ax.set_xticklabels(gm.columns); ax.set_yticks(range(len(gm.index))); ax.set_yticklabels(gm.index)
ax.set_xlabel("boosting rounds"); ax.set_ylabel("tree depth"); ax.grid(False)
for i in range(gm.shape[0]):
    for j in range(gm.shape[1]): ax.text(j, i, f"{gm.values[i, j]:,.0f}", ha="center", va="center", color="w", fontsize=9)
bd, bi = gm.stack().idxmin(); spread = gm.values.max() / gm.values.min() - 1
rep.fig(fig, "hp_grid", f"Six settings of tree depth and rounds on window V: errors run from {gm.values.min():,.0f} to {gm.values.max():,.0f} steps, a spread of {pct(spread)}. The best is depth {bd} with {bi} rounds.", "Tuning")
hp_best = dict(max_depth=int(bd), max_iter=int(bi))
R["chosen tree depth"] = int(bd); R["chosen boosting rounds"] = int(bi)

# %%
variants = {"weekday only (stranger)": (STRANGER, "hgb"), "yesterday + weekday": (["lag1", "dow", "wkend"], "hgb"), "last-week features, linear model": (POP_NO_SLEEP, "ridge"),
            "last-week features, trees": (POP_NO_SLEEP, "hgb"), "last-week features + sleep, trees": (POP, "hgb")}
vm = {}; v_err = {}
for name, (f, kind) in variants.items():
    t = window_table(rows, V_START, V_END, [0], f, hp=hp_best, kind=kind); t = t[t.lag1.notna()].reset_index(drop=True); v_err[name] = pd.Series((t.y - unlog(t.popf)).abs().values); vm[name] = v_err[name].mean(); persons_v = t.person
ve = pd.DataFrame(v_err); ve["person"] = persons_v.values; lo, hi = boot_people(ve, list(variants))
fig, ax = plt.subplots(figsize=(9, 3.8)); vv = pd.Series(vm); ax.barh(vv.index[::-1], vv.values[::-1], color=C["blue"], xerr=[(vv - lo).values[::-1], (hi - vv).values[::-1]], capsize=3); ax.set_xlabel("MAE in steps on window V")
rep.fig(fig, "feature_sets", f"Five ways to build the population model. The weekday-only stranger scores {vm['weekday only (stranger)']:,.0f}, yesterday plus weekday {vm['yesterday + weekday']:,.0f}, the last-week features {vm['last-week features, trees']:,.0f} with trees and {vm['last-week features, linear model']:,.0f} with a linear model, and adding sleep {vm['last-week features + sleep, trees']:,.0f}.", "Tuning")
dsl = vm["last-week features + sleep, trees"] / vm["last-week features, trees"] - 1
verdict("E", "adding sleep changes the lag-aware model's error by less than 1%", abs(dsl) < .01, f"with sleep {vm['last-week features + sleep, trees']:,.0f}, without {vm['last-week features, trees']:,.0f}: {dsl*100:+.1f}%. Only some people have sleep records, so I keep the model without it.")
R["sleep effect on lag-aware MAE (%)"] = round(100 * float(dsl), 2)
for k_, v_ in vm.items(): R[f"V MAE feature set: {k_}"] = round(float(v_), 1)

# %% [markdown]
# **Decision.** The lag-aware model uses the last-week features without sleep; the stranger model uses the weekday only. Both use the tree settings chosen above. The linear model is kept as a check.
#
# ## 4. The ladder: how many days of history is a personal baseline worth?
# **Why this is the core.** For each k (0, 1, 2, 3, 5, 7, 10, 14, 21 days) I take the person's last k days before window V, measure how far the population model was off for them, and shift the forecast by a shrunk copy of that miss. Two models carry the offset: the stranger (knows only the weekday) and the lag-aware model (knows the last week). I also score the person's plain average of those k days as a forecast on its own.

# %%
with stage("ladder tables", 200):
    tabS = window_table(rows, V_START, V_END, KS, STRANGER, hp=hp_best); tabL = window_table(rows, V_START, V_END, KS, POP_NO_SLEEP, hp=hp_best)
okS, okL = tabS.lag1.notna(), tabL.lag1.notna(); tS, tL = tabS[okS].reset_index(drop=True), tabL[okL].reset_index(drop=True)
assert (tS.person.values == tL.person.values).all() and (tS.date.values == tL.date.values).all()
taus = [0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 40, 80, 160, 320]
def curve(t, tau): return np.array([mae(t.y, shrink_pred(t, k, tau)) for k in KS])
tm = {"stranger": pd.DataFrame({tau: curve(tS, tau) for tau in taus}, index=KS), "lag-aware": pd.DataFrame({tau: curve(tL, tau) for tau in taus}, index=KS)}
# tau chosen on window V: the value with the lowest average error over k = 1..21
tau_ = {m: float(tm[m].loc[1:].mean().idxmin()) for m in tm}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
for ax, m in zip(axs, tm):
    for k in [2, 5, 10, 21]: ax.plot(taus, tm[m].loc[k], "-o", ms=3, label=f"k = {k}")
    ax.set_xscale("log"); ax.set_xlabel("tau (higher means the personal offset is trusted less)"); ax.set_ylabel("MAE in steps"); ax.set_title(f"{m} model; chosen tau = {tau_[m]:g}", fontsize=10); ax.legend(fontsize=8)
rep.fig(fig, "tau_choice", f"Error against tau for four history lengths. For the stranger model the lowest average error over k = 1 to 21 is at tau = {tau_['stranger']:g}, for the lag-aware model at tau = {tau_['lag-aware']:g}. A model that already sees the last week wants its personal offset trusted less.", "The ladder")
R["tau stranger"] = tau_["stranger"]; R["tau lag-aware"] = tau_["lag-aware"]

# %%
ec = pd.DataFrame({"person": tS.person})
for k in KS:
    ec[f"S{k}"] = (tS.y - shrink_pred(tS, k, tau_["stranger"])).abs().values
    ec[f"L{k}"] = (tL.y - shrink_pred(tL, k, tau_["lag-aware"])).abs().values
    ec[f"M{k}"] = (tS.y - personal_mean_pred(tS, k)).abs().values if k else np.nan
mS = np.array([ec[f"S{k}"].mean() for k in KS]); mL = np.array([ec[f"L{k}"].mean() for k in KS]); mM = np.array([ec[f"M{k}"].mean() if k else np.nan for k in KS])
loS, hiS = boot_people(ec, [f"S{k}" for k in KS]); loL, hiL = boot_people(ec, [f"L{k}" for k in KS])
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(KS, mS, "-o", color=C["orange"], label="stranger + personal offset"); ax.fill_between(KS, loS, hiS, color=C["orange"], alpha=.15)
ax.plot(KS, mL, "-o", color=C["blue"], label="lag-aware + personal offset"); ax.fill_between(KS, loL, hiL, color=C["blue"], alpha=.15)
ax.plot(KS[1:], mM[1:], "-s", color=C["grey"], label="person's plain average of k days"); ax.axhline(mL[0], color=C["blue"], ls=":", lw=1)
ax.set_xlabel("days of the person's own history (k)"); ax.set_ylabel("MAE in steps on window V"); ax.legend()
cross = next((k for k, v in zip(KS, mS) if v <= mL[0] * 1.05), None)
rep.fig(fig, "cold_start_curve", f"With no history the stranger model is off by {mS[0]:,.0f} steps; with {KS[-1]} days of the person's own history and a shrunk offset it is off by {mS[-1]:,.0f}. The lag-aware model with no history scores {mL[0]:,.0f} (dotted line); the stranger gets within 5% of it at k = {cross}. Shaded: 95% ranges from resampling people.", "The ladder")
R["V MAE stranger, k=0"] = round(float(mS[0]), 1); R["V MAE stranger + offset, k=21"] = round(float(mS[-1]), 1); R["V MAE lag-aware, k=0"] = round(float(mL[0]), 1)
R["V MAE lag-aware + offset, k=21"] = round(float(mL[-1]), 1); R["k where stranger reaches within 5% of lag-aware"] = cross
verdict("B", "a stranger model plus 14 days of personal baseline gets within 5% of the lag-aware model", mS[KS.index(14)] <= mL[0] * 1.05, f"stranger + 14 days: {mS[KS.index(14)]:,.0f}; lag-aware with no history: {mL[0]:,.0f} ({(mS[KS.index(14)]/mL[0]-1)*100:+.1f}%).")
R["V MAE stranger + offset, k=14"] = round(float(mS[KS.index(14)]), 1); R["V MAE lag-aware + offset, k=14"] = round(float(mL[KS.index(14)]), 1)

# %%
fig, ax = plt.subplots(figsize=(9, 4.4)); sk = 1 - mL / mL[0]
rg = np.array([boot_skill(ec, f"L{k}", "L0") if k else (0, 0) for k in KS]); lo_, hi_ = rg[:, 0], rg[:, 1]
ax.plot(KS, 100 * sk, "-o", color=C["blue"]); ax.fill_between(KS, 100 * lo_, 100 * hi_, color=C["blue"], alpha=.15); ax.axhline(0, color="k", lw=1)
ax.set_xlabel("days of the person's own history (k)"); ax.set_ylabel("error cut compared with no history (%)")
best_k = KS[int(np.argmax(sk))]
rep.fig(fig, "lag_aware_gain_curve", f"For the lag-aware model the best personal offset (k = {best_k}) cuts the error by {100*sk.max():.1f}% against the same model with no history; the 95% range from resampling people runs from {100*lo_[KS.index(best_k)]:.1f}% to {100*hi_[KS.index(best_k)]:.1f}%. The range ignores that tau was picked on this same window, so it is on the generous side.", "The ladder")
R["V gain of lag-aware + offset vs lag-aware alone, best k (%)"] = round(100 * float(sk.max()), 2); R["V best k for lag-aware offset"] = best_k

# %%
fig, ax = plt.subplots(figsize=(8, 4)); ws = {m: [k / (k + tau_[m]) if k else 0 for k in KS] for m in tau_}
for m, c in zip(ws, [C["orange"], C["blue"]]): ax.plot(KS, ws[m], "-o", color=c, label=f"{m} (tau {tau_[m]:g})")
ax.set_xlabel("days of history (k)"); ax.set_ylabel("share of the personal offset that is trusted"); ax.legend(); ax.set_ylim(0, 1)
rep.fig(fig, "shrinkage_weights", f"With 7 days of history the stranger model trusts {100*ws['stranger'][KS.index(7)]:.0f}% of the personal offset and the lag-aware model {100*ws['lag-aware'][KS.index(7)]:.0f}%. With 21 days: {100*ws['stranger'][-1]:.0f}% and {100*ws['lag-aware'][-1]:.0f}%.", "The ladder")

# %%
fig, ax = plt.subplots(figsize=(9, 4.4)); sh = np.array([mS[i] for i in range(len(KS))]); raw_pm = mM
ax.plot(KS[1:], sh[1:], "-o", color=C["orange"], label="stranger + shrunk offset"); ax.plot(KS[1:], raw_pm[1:], "-s", color=C["grey"], label="person's plain average of k days"); ax.set_xlabel("days of the person's own history (k)"); ax.set_ylabel("MAE in steps"); ax.legend()
wins = int(sum(sh[i] < raw_pm[i] for i in range(1, len(KS) if False else 8) if KS[i] <= 7))
need = [k for k in KS if 1 <= k <= 7]
cwin = sum(sh[KS.index(k)] < raw_pm[KS.index(k)] for k in need)
rep.fig(fig, "shrunk_vs_plain_average", f"The shrunk offset has the lower error than the plain k-day average at {cwin} of the {len(need)} history lengths from 1 to 7 days; at k = 1 it scores {sh[1]:,.0f} against {raw_pm[1]:,.0f}.", "The ladder")
verdict("C", "shrinking beats the plain personal average for every k up to 7", cwin == len(need), f"shrunk offset is better at {cwin} of {len(need)} history lengths (k = {need}).")
R["C: history lengths up to 7 where shrinking wins"] = f"{cwin} of {len(need)}"

# %%
off = tL[[f"off_{k}" for k in KS[1:]]].groupby(tL.person).first()
fig, ax = plt.subplots(figsize=(8, 4)); ax.boxplot([off[f"off_{k}"].values for k in KS[1:]], tick_labels=KS[1:], showfliers=True); ax.axhline(0, color="k", lw=1)
ax.set_xlabel("days of history (k)"); ax.set_ylabel("person's average miss of the lag-aware model (log scale)")
spread = off.std()
rep.fig(fig, "offset_spread", f"The size of the personal offset (the average miss on the person's own history) varies between people with a standard deviation of {spread.iloc[0]:.2f} at k = {KS[1]}, {spread.iloc[-1]:.2f} at k = {KS[-1]}. On a log scale 0.1 is about 10%.", "The ladder")

# %%
kk = 14; t_ = tS.assign(f=shrink_pred(tS, kk, tau_["stranger"]), f0=unlog(tS.popf))
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for ax, col, ttl in zip(axs, ["f0", "f"], ["stranger alone", f"stranger + {kk} days of own history"]):
    ax.scatter(t_[col], t_.y, s=8, alpha=.4, color=C["blue"]); lim = [0, max(t_.y.max(), t_[col].max())]; ax.plot(lim, lim, "k--", lw=1); ax.set_xlabel("forecast (steps)"); ax.set_title(ttl, fontsize=10)
axs[0].set_ylabel("actual (steps)")
c0, c1 = float(np.corrcoef(t_.f0, t_.y)[0, 1]), float(np.corrcoef(t_.f, t_.y)[0, 1])
rep.fig(fig, "stranger_forecast_vs_actual", f"The correlation between forecast and actual steps goes from {c0:.2f} for the stranger alone to {c1:.2f} with {kk} days of the person's own history added.", "The ladder")
R["V forecast-actual correlation, stranger alone"] = round(c0, 3); R["V forecast-actual correlation, stranger + 14 days"] = round(c1, 3)

# %% [markdown]
# ## 5. Who gains from a personal baseline? (guess D)
# **Why:** an average gain can hide that some people gain a lot and others lose. A person who is close to the crowd's average has nothing to learn; a very active or very sedentary person should gain most. "Distance from the crowd" is measured on the person's own k = 21 history days against the other people's history in the same period.

# %%
rows_hist = rows[rows.date < V_START]
dist, gl, gs = {}, {}, {}
for p in tL.person.unique():
    h = rows_hist[rows_hist.person == p].sort_values("date").y.values[-21:]; o = rows_hist[rows_hist.person != p].y
    dist[p] = abs(log(h).mean() - log(o).mean())
ecp = ec.groupby("person").mean()
gl = 1 - ecp["L21"] / ecp["L0"]; gs = 1 - ecp["S21"] / ecp["S0"]
dd = pd.Series(dist).reindex(gl.index)
from scipy.stats import spearmanr
rho_l = spearmanr(dd, gl)[0]; rho_s = spearmanr(dd, gs)[0]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, g, ttl, r_ in zip(axs, [gs, gl], ["stranger model", "lag-aware model"], [rho_s, rho_l]):
    ax.scatter(dd, 100 * g, color=C["blue"]); ax.axhline(0, color="k", lw=1); ax.set_xlabel("distance from the crowd (log steps, from 21 history days)"); ax.set_title(f"{ttl}: rank correlation {r_:.2f}", fontsize=10)
axs[0].set_ylabel("error cut by 21 days of history (%)")
rep.fig(fig, "gain_vs_distance_from_crowd", f"Across {len(dd)} people, how far a person sits from the crowd and how much 21 days of their history cut the error have rank correlation {rho_s:.2f} for the stranger model and {rho_l:.2f} for the lag-aware model.", "Who gains")
verdict("D", "the gain is larger for people far from the crowd (rank correlation above 0.3, lag-aware model)", rho_l > .3, f"lag-aware: {rho_l:.2f}; stranger: {rho_s:.2f} (guess was about the lag-aware model).")
R["rank correlation distance vs gain, lag-aware"] = round(float(rho_l), 3); R["rank correlation distance vs gain, stranger"] = round(float(rho_s), 3)

# %%
go = gl.sort_values()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.bar(go.index, 100 * go.values, color=[C["red"] if v < 0 else C["green"] for v in go.values]); ax.axhline(0, color="k", lw=1); ax.tick_params(axis="x", rotation=90); ax.set_ylabel("error cut by 21 days of history (%)")
rep.fig(fig, "gain_by_person", f"For the lag-aware model, 21 days of history lower the error for {int((go > 0).sum())} of {len(go)} people and raise it for {int((go < 0).sum())}. The range runs from {100*go.min():.0f}% to {100*go.max():.0f}%.", "Who gains")
R["people helped by 21 days of history (lag-aware)"] = f"{int((go > 0).sum())} of {len(go)}"

# %%
gsort = gs.sort_values()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.bar(gsort.index, 100 * gsort.values, color=[C["red"] if v < 0 else C["orange"] for v in gsort.values]); ax.axhline(0, color="k", lw=1); ax.tick_params(axis="x", rotation=90); ax.set_ylabel("error cut by 21 days of history (%)")
rep.fig(fig, "gain_by_person_stranger", f"For the stranger model, 21 days of history lower the error for {int((gsort > 0).sum())} of {len(gsort)} people; the median cut is {100*gsort.median():.0f}%.", "Who gains")

# %% [markdown]
# ## 6. What not-worn days do (guess F)
# **Why:** the quick way to build this table is to treat every full day as real, zeros included. I rebuild everything that way (lags, history, training days) and score on the days that were really worn, so the comparison is fair.

# %%
rows_raw = build_rows(d, wear_filter=False)
with stage("raw ladder", 200):
    tR = window_table(rows_raw, V_START, V_END, KS, POP_NO_SLEEP, hp=hp_best)
tR = tR[tR.lag1.notna() & (tR.worn_y == 1)]
tR = tR.merge(tL[["person", "date"]], on=["person", "date"]).reset_index(drop=True)      # score only days that the clean pipeline scores too
key = list(zip(tR.person, tR.date)); tCl = tL.set_index(["person", "date"]).loc[key].reset_index()      # the same days, clean version
assert len(tCl) == len(tR) and (tCl.y.values == tR.y.values).all()
e_nw = pd.DataFrame({"person": tR.person.values,
                     "clean, no history": (tCl.y - unlog(tCl.popf)).abs().values, "zeros kept, no history": (tR.y - unlog(tR.popf)).abs().values,
                     "clean, 14 days": (tCl.y - shrink_pred(tCl, 14, tau_["lag-aware"])).abs().values, "zeros kept, 14 days": (tR.y - shrink_pred(tR, 14, tau_["lag-aware"])).abs().values,
                     "clean, plain 14-day average": (tCl.y - personal_mean_pred(tCl, 14)).abs().values, "zeros kept, plain 14-day average": (tR.y - personal_mean_pred(tR, 14)).abs().values})
cn = list(e_nw.columns[1:]); mn = e_nw[cn].mean(); ln, hn = boot_people(e_nw, cn)
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.barh(cn[::-1], mn[cn[::-1]], color=[C["red"] if "zeros" in c else C["blue"] for c in cn[::-1]], xerr=[mn[cn[::-1]] - ln[::-1], hn[::-1] - mn[cn[::-1]]], capsize=3); ax.set_xlabel("MAE in steps on worn forecast days only")
infl_nw = mn["zeros kept, no history"] / mn["clean, no history"] - 1; infl14 = mn["zeros kept, plain 14-day average"] / mn["clean, plain 14-day average"] - 1
rep.fig(fig, "zeros_cost", f"On the same {len(e_nw)} worn forecast days, keeping not-worn days as zeros changes the error of the model with no history by {infl_nw*100:+.1f}% ({mn['clean, no history']:,.0f} to {mn['zeros kept, no history']:,.0f}) and of the plain 14-day average by {infl14*100:+.1f}%. Red bars keep zeros; blue bars treat them as unknown.", "What not-worn days do")
verdict("F", "keeping zeros makes the forecast at least 10% worse on worn days", max(infl_nw, infl14) >= .10, f"the model with no history changes by {infl_nw*100:+.1f}% and the plain 14-day average by {infl14*100:+.1f}%, on {len(e_nw)} worn forecast days; the guess holds if either rises by 10% or more.")
R["zeros kept: extra error, population model"] = round(float(infl_nw), 4); R["zeros kept: extra error, plain 14-day average"] = round(float(infl14), 4)

# %%
nzr = (rows_raw.y == 0).mean(); nzc = (rows.y == 0).mean()
whole = d[d.full_day]
z_by_p = whole.assign(z=~whole.worn).groupby("person").z.mean()
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(100 * z_by_p, bins=15, color=C["red"]); ax.set_xlabel("share of the person's whole days that are not worn (%)"); ax.set_ylabel("people")
hit = 100 * float(z_by_p[z_by_p > .3].count() / len(z_by_p))
rep.fig(fig, "zero_share_by_person", f"Zero days are spread unevenly: {int((z_by_p > .3).sum())} of {len(z_by_p)} people ({hit:.0f}%) have more than 30% of whole days not worn. A baseline built from such a person's days with zeros kept sits far below how they really walk.", "What not-worn days do")

# %% [markdown]
# ## 7. Where the forecasts miss
# **Why:** an average error can hide days and people where the model is badly off. I use the lag-aware model with 14 days of history (shrunk offset) as the working model.

# %%
tL["fc"] = shrink_pred(tL, 14, tau_["lag-aware"]); tL["ae"] = (tL.y - tL.fc).abs(); tL["res"] = tL.y - tL.fc
wk = tL.groupby("dow").ae.mean(); names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(names, wk.values, color=C["blue"]); ax.set_ylabel("MAE in steps")
rep.fig(fig, "error_by_weekday", f"By the weekday of the forecast, errors run from {wk.min():,.0f} ({names[int(wk.idxmin())]}) to {wk.max():,.0f} ({names[int(wk.idxmax())]}).", "Where forecasts miss")

# %%
lvl = pd.qcut(tL.groupby("person").y.transform("mean"), 4, labels=["least active quarter", "second", "third", "most active quarter"])
lv = tL.groupby(lvl, observed=True).ae.mean()
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(lv.index.astype(str), lv.values, color=C["blue"]); ax.set_ylabel("MAE in steps")
rel_ = (tL.groupby(lvl, observed=True).ae.mean() / tL.groupby(lvl, observed=True).y.mean())
rep.fig(fig, "error_by_activity_level", f"More active people have bigger absolute errors ({lv.iloc[0]:,.0f} steps in the least active quarter, {lv.iloc[-1]:,.0f} in the most active). As a share of their own steps the errors run from {pct(rel_.min(), 0)} to {pct(rel_.max(), 0)}.", "Where forecasts miss")

# %%
bn = pd.qcut(tL.lag1 - tL.m7, 5)
b5 = tL.groupby(bn, observed=True).res.agg(["mean", "sem"])
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.errorbar(range(5), b5["mean"], yerr=1.96 * b5["sem"], fmt="o-", color=C["blue"], capsize=3); ax.axhline(0, color="k", lw=1); ax.set_xticks(range(5)); ax.set_xticklabels(["yesterday far below\nthe 7-day average", "", "about equal", "", "yesterday far above"], fontsize=8); ax.set_ylabel("actual minus forecast (steps)")
rep.fig(fig, "residual_by_yesterday_surprise", f"When yesterday was far above the person's 7-day average the forecast misses by {b5['mean'].iloc[-1]:,.0f} steps on average, when far below by {b5['mean'].iloc[0]:,.0f}. Ranges: 95% (1.96 standard errors). Positive means the actual day was above the forecast; a pattern across the five groups would mean the model uses yesterday badly.", "Where forecasts miss")

# %%
cb = pd.qcut(tL.fc, 8); cc = tL.groupby(cb, observed=True).agg(fc=("fc", "mean"), y=("y", "mean"), n=("y", "size"))
fig, ax = plt.subplots(figsize=(5.5, 5.2)); ax.plot(cc.fc, cc.y, "-o", color=C["blue"]); lim = [0, max(cc.fc.max(), cc.y.max()) * 1.05]; ax.plot(lim, lim, "k--", lw=1); ax.set_xlabel("average forecast in the group (steps)"); ax.set_ylabel("average actual in the group (steps)")
dev_cal = float(np.abs(cc.y - cc.fc).max())
rep.fig(fig, "calibration_by_forecast_group", f"Forecasts split into eight groups by size: the group averages of forecast and actual stay within {dev_cal:,.0f} steps of each other. Groups hold about {int(cc.n.mean())} days each.", "Where forecasts miss")

# %%
hist_n = rows[rows.date < V_START].groupby("person").size().reindex(tL.person.unique())
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.hist(hist_n, bins=12, color=C["green"]); ax.axvline(21, color="k", ls="--", lw=1); ax.set_xlabel("usable history days before window V"); ax.set_ylabel("people")
rep.fig(fig, "history_available", f"The {len(hist_n)} people in window V have between {int(hist_n.min())} and {int(hist_n.max())} usable days before it (median {hist_n.median():.0f}). The ladder stops at 21 days because only people with 21 or more are scored.", "Where forecasts miss")

# %%
# bootstrap of the crossover: how often does the stranger model with k days get within 5% of the lag-aware model with none?
names_p = list(ec.person.unique()); gp = {p: ec[ec.person == p] for p in names_p}; hits = {k: 0 for k in KS}; B = 500
for _ in range(B):
    pick = rng.integers(0, len(names_p), len(names_p)); s = pd.concat([gp[names_p[i]] for i in pick])
    base_l = s["L0"].mean()
    for k in KS: hits[k] += s[f"S{k}"].mean() <= 1.05 * base_l
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.plot(KS, [100 * hits[k] / B for k in KS], "-o", color=C["orange"]); ax.set_xlabel("days of history (k) given to the stranger model"); ax.set_ylabel("resamples where it is within 5% of the lag-aware model (%)"); ax.set_ylim(0, 102)
k50 = next((k for k in KS if hits[k] / B >= .5), None)
rep.fig(fig, "crossover_certainty", f"Resampling people {B} times, the stranger model with {KS[-1]} days of history is within 5% of the lag-aware model in {100*hits[KS[-1]]/B:.0f}% of resamples, and with 14 days in {100*hits[14]/B:.0f}%. The crossover is first more likely than not at k = {k50}.", "Where forecasts miss")
R["crossover more likely than not at k"] = k50

# %%
json.dump({"hp": hp_best, "tau_stranger": tau_["stranger"], "tau_lag": tau_["lag-aware"], "features_lag": POP_NO_SLEEP, "features_stranger": STRANGER, "ks": KS,
           "dev_resid_q90_lag14": float(np.quantile(np.abs(log(tL.y) - log(tL.fc)), .9)), "dev_resid_q90_lag0": float(np.quantile(np.abs(log(tL.y) - log(unlog(tL.popf))), .9)),
           "dev_resid_q90_stranger0": float(np.quantile(np.abs(log(tS.y) - log(unlog(tS.popf))), .9)), "dev_resid_q90_stranger14": float(np.quantile(np.abs(log(tS.y) - log(shrink_pred(tS, 14, tau_["stranger"]))), .9))},
          open(PROJ / "reports" / "config.json", "w"), indent=1)
json.dump(rep.res, open(rep.res_f, "w"), indent=1, default=float)

# %% [markdown]
# ## What this notebook decided
# * Features for the lag-aware model: the last week (no sleep). Stranger: weekday only.
# * Tuning and tau are chosen on window V and saved to `reports/config.json`. The exam window is untouched.
# * The ladder, who gains and the zeros check are written up in the README with the numbers above.
