# %% [markdown]
# # Sepsis early warning, part 2: baselines and experiments (development patients only)
#
# **How an alarm works here.** A model gives each patient hour a risk score. When the score crosses a threshold, an alarm sounds,
# then that patient is quiet for 8 hours. An alarm in the 12 hours before onset is **useful**. Any other alarm before onset is **false**.
#
# **The budget.** A ward picks how many false alarms it accepts per bed per day. The threshold is set to respect that.
# The score of a model is then the **warning hours**: hours between the first useful alarm and onset, averaged over all sepsis
# patients, with 0 for a missed one. The main budget is 0.1, which means one false alarm a day in a 10 bed unit.
# The 8 hours of quiet, the 12 hour window and the 0.1 budget are my assumptions; each gets varied below.
#
# **Validation.** 3 folds, split by patient. Every score shown for a model is made by a copy that never saw that patient.

# %%
import sys, pathlib
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path.insert(0, str(PROJ / "src"))
from nbutil import *
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
import sepsis as S

d = S.raw()
p = S.patients(d)
x = S.rows(d, p, "A dev")
del d
X, G = S.build(x, fill=x)
M = S.meta(x, p)
y, pid = M["y"], M["pid"]
W = S.Ward(M)
SETS = S.sets(G)
print(X.shape, "positive hours", int(y.sum()), "bed days", round(W.bed_days))
rep.result("dev hours scored", int(len(y)))

# %% [markdown]
# ## 1. The dumb rule first
# The bedside rule counts warning signs (fast heart, fever or chill, fast breathing, abnormal white cells, low blood pressure). No fitting.

# %%
SEC = "5. Baselines"
rule = S.rule_score(x)
scores = {"bedside rule": rule, "random alarms": np.random.default_rng(S.SEED).random(len(y))}
for name, cols in SETS.items():
    scores[name] = S.cv_score(X, y, pid, cols)
    print("done", name)
curves = {n: W.curve(s) for n, s in scores.items()}
at = {n: W.budget(s) for n, s in scores.items()}
table = pd.DataFrame(at).T[["hours", "caught", "false_per_bed_day", "median_lead"]]
table["AUC"] = [roc_auc_score(y, scores[n]) for n in table.index]
table["avg precision"] = [average_precision_score(y, scores[n]) for n in table.index]
table

# %%
def curve_plot(names, name, text, key="hours", ylabel="mean warning hours per sepsis patient", sec=SEC, cs=None, cols=None):
    cs = cs or curves
    fig, ax = panel(7.5, 4)
    for n in names:
        c = cs[n]
        ax.plot(c.false_per_bed_day, c[key], label=n, color=(cols or COL).get(n))
    ax.axvline(S.BUDGET, color="black", ls=":", lw=1); budget_axis(ax, ylabel); ax.legend(fontsize=8)
    rep.fig(fig, name, text, sec)

curve_plot(["bedside rule"], "rule_alone", f"The bedside rule at 0.1 false alarms per bed per day gives {at['bedside rule']['hours']:.2f} warning hours and catches {at['bedside rule']['caught']:.0%} of sepsis patients.")
curve_plot(["random alarms", "bedside rule", "clock only"], "rule_vs_clock", f"At the same budget, alarms at random hours give {at['random alarms']['hours']:.2f} warning hours, the bedside rule {at['bedside rule']['hours']:.2f}, and hours in the ICU alone, with no body signal at all, {at['clock only']['hours']:.2f}.")

# %% [markdown]
# The clock does that well for a mechanical reason. Once a patient has stayed long enough to cross its threshold, it rings every 8 hours.
# The useful window is 12 hours, so every late onset gets a ring inside it. Any metric of this shape can be fed this way.

# %% [markdown]
# A plain straight-line model (logistic regression) as the next baseline, on values with gaps filled plus ordering counts.

# %%
cols = SETS["values, gaps filled"] + G["ordering"]
f = S.folds(pid)
logit = np.zeros(len(y))
sub = np.random.default_rng(S.SEED).random(len(y)) < .25
for i in range(3):
    tr = (f != i) & ((y == 1) | sub)
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=.05, max_iter=200))
    m.fit(X.loc[tr, cols], y[tr]); logit[f == i] = m.predict_proba(X.loc[f == i, cols])[:, 1]
scores["logistic"] = logit; curves["logistic"] = W.curve(logit); at["logistic"] = W.budget(logit)
curve_plot(["bedside rule", "logistic", "everything"], "logistic_vs_trees", f"At 0.1 false alarms per bed per day: bedside rule {at['bedside rule']['hours']:.2f} hours, logistic regression {at['logistic']['hours']:.2f}, boosted trees on everything {at['everything']['hours']:.2f}.", cols={**COL, "logistic": "black"})

# %% [markdown]
# ## 2. The central comparison: what does the model listen to?
# * **values, gaps filled**: what the body showed. Blanks are filled with random real values.
# * **values, gaps left in**: the usual way. A blank stays blank, so the tree can read "nobody ordered this".
# * **ordering only**: not a single measured value. Only which tests were taken and when.
# * **ordering, counts only**: just how many of each in the last 24 hours, so the length of the stay is mostly hidden.
# * **no clock inputs**: filled values, 24 hour counts, age and sex. My attempt at a model that cannot lean on the length of the stay.
# * **everything**: values with gaps, ordering counts, clock, age and sex.

# %%
SEC = "6. Values against ordering"
main = ["clock only", "values, gaps filled", "values, gaps left in", "ordering only", "ordering, counts only", "no clock inputs", "everything"]
curve_plot(main, "budget_curves", f"At the 0.1 budget: " + ", ".join(f"{n} {at[n]['hours']:.2f} h" for n in main) + ".", sec=SEC)
curve_plot(main, "caught_curves", "Share of sepsis patients warned before onset at the 0.1 budget: " + ", ".join(f"{n} {at[n]['caught']:.0%}" for n in main) + ".", key="caught", ylabel="share of sepsis patients warned", sec=SEC)
fig, ax = panel(7.5, 3.6)
v = pd.Series({n: at[n]["hours"] for n in ["random alarms", "bedside rule", "logistic"] + main}).sort_values()
ax.barh(v.index, v.values, color=[COL.get(n, "black") for n in v.index]); ax.set_xlabel("warning hours at 0.1 false alarms per bed per day")
for i, val in enumerate(v.values): ax.text(val, i, f" {val:.2f}", va="center", fontsize=8)
ax.margins(x=.12)
share = at["ordering only"]["hours"] / at["everything"]["hours"]
rep.result("ordering only share of everything hours (dev)", float(share))
for n, r in at.items():
    rep.result(f"dev hours at 0.1: {n}", float(r["hours"])); rep.result(f"dev caught at 0.1: {n}", float(r["caught"]))
rep.fig(fig, "hours_at_budget", f"A model that sees no measured value reaches {share:.0%} of the warning hours of everything. Much of that comes from the hours-since columns, which grow with the stay: with 24 hour counts alone it gets {at['ordering, counts only']['hours']:.2f} hours, against {at['values, gaps filled']['hours']:.2f} for filled values.", SEC)

# %% [markdown]
# **Guess 5 (written before the runs above were read):** ordering alone reaches at least half of the warning hours of everything.
# **Guess 6:** leaving blanks in the values gives more warning hours than filling them, because the blank itself says something.

# %%
verdict("5", "ordering alone reaches half of the warning hours of everything", share >= .5, f"{at['ordering only']['hours']:.2f} of {at['everything']['hours']:.2f} hours ({share:.0%}).")
verdict("6", "blanks left in buy extra warning", at["values, gaps left in"]["hours"] > 1.05 * at["values, gaps filled"]["hours"], f"{at['values, gaps left in']['hours']:.2f} hours with blanks left in, {at['values, gaps filled']['hours']:.2f} with blanks filled. RIGHT needs at least 5% more.")

# %% [markdown]
# ## 3. Why an hourly AUC can mislead
# AUC asks how often a random pre-onset hour scores above a random other hour. It never asks how many alarms a ward gets.

# %%
tt = pd.DataFrame({"AUC": {n: roc_auc_score(y, scores[n]) for n in main}, "hours": {n: at[n]["hours"] for n in main}})
fig, ax = panel(7.5, 4.2)
for n, r in tt.iterrows():
    ax.scatter(r.AUC, r.hours, color=COL[n], s=60, label=n)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
ax.set_xlabel("hourly AUC"); ax.set_ylabel("warning hours at 0.1 budget"); ax.margins(.25)
best_auc, best_h = tt.AUC.idxmax(), tt.hours.idxmax()
rep.fig(fig, "auc_vs_hours", f"AUC ranges from {tt.AUC.min():.3f} to {tt.AUC.max():.3f} while warning hours range from {tt.hours.min():.2f} to {tt.hours.max():.2f}. Best by AUC: {best_auc}; best by hours: {best_h}.", SEC)

# %% [markdown]
# ## 4. When do the alarms come?

# %%
SEC = "7. Timing of alarms"
def first_leads(score, thr):
    warn, _ = W.per_patient(score, thr)
    return warn[W.sepsis]
for n, key in [("everything", "everything"), ("values, gaps filled", "values"), ("ordering only", "ordering")]:
    w_ = first_leads(scores[n], at[n]["thr"])
    fig, ax = panel(6.5, 3)
    ax.hist(w_[w_ > 0], bins=np.arange(.5, 13.5, 1), color=COL[n]); ax.set_xlabel(f"hours before onset of the first useful alarm ({n})"); ax.set_ylabel("sepsis patients")
    rep.fig(fig, f"lead_times_{key}", f"With {n}, {(w_ > 0).sum()} of {len(w_)} sepsis patients are warned, median {np.median(w_[w_ > 0]):.0f} hours ahead; {(w_ == 0).sum()} get nothing.", SEC)

fig, ax = panel()
for n in main:
    w_ = first_leads(scores[n], at[n]["thr"])
    ax.step(np.arange(1, 13), [(w_ >= h).mean() * 100 for h in range(1, 13)], where="mid", color=COL[n], label=n)
ax.set_xlabel("at least this many hours of warning"); ax.set_ylabel("percent of sepsis patients"); ax.legend(fontsize=8)
w_ = first_leads(scores["everything"], at["everything"]["thr"])
rep.fig(fig, "warning_survival", f"With everything, {(w_ >= 6).mean():.0%} of sepsis patients get 6 hours or more of warning and {(w_ >= 1).mean():.0%} get at least 1 hour.", SEC)

# %% [markdown]
# Do first useful alarms follow a lab burst? A burst here means 5 or more lab results in one hour, in the 6 hours up to the alarm.
# The comparison is every hour of the useful window, whether an alarm fired or not.

# %%
burst = (X.labs_now >= 5).astype(float).groupby(x.Patient_ID).rolling(6, min_periods=1).max().to_numpy() > 0
after = {}
for n in ["values, gaps filled", "ordering only", "everything"]:
    a = S.alarms(scores[n], M, at[n]["thr"])
    a = a[W.useful[a]]
    a = a[np.unique(M["pid"][a], return_index=True)[1]]
    after[n] = float(burst[a].mean())
base_rate = float(burst[W.useful].mean())
fig, ax = panel(6.5, 3)
ax.bar(list(after) + ["any hour in\nthe window"], np.array(list(after.values()) + [base_rate]) * 100, color=[COL[n] for n in after] + [GREY])
ax.set_ylabel("percent with a lab burst\nin the last 6 hours"); ax.tick_params(axis="x", labelsize=8)
rep.result("alarms after a lab burst: ordering only", after["ordering only"]); rep.result("hours after a lab burst: base", base_rate)
gap = after["ordering only"] - base_rate
rep.fig(fig, "alarms_after_burst", f"{after['ordering only']:.0%} of first useful alarms from the ordering model follow a lab burst, against {base_rate:.0%} of all hours in the window" + (": it leans toward moments when the staff have just acted." if gap > .05 else ": it does not wait for a fresh burst.") + f" For everything it is {after['everything']:.0%}.", SEC)

# %% [markdown]
# ## 5. Where do the warnings come from as onset gets close?
# Median score percentile of pre-onset hours, hour by hour. 50 means no better than a random hour.

# %%
lead = W.lead
fig, ax = panel()
med = {}
for n in ["values, gaps filled", "ordering only", "everything"]:
    rank = pd.Series(scores[n]).rank(pct=True).to_numpy()
    med[n] = pd.Series(rank[lead <= 48] * 100).groupby(lead[lead <= 48]).median()
    ax.plot(-med[n].index, med[n].values, color=COL[n], label=n)
ax.axhline(50, color=GREY, ls=":"); ax.set_xlabel("hours relative to onset"); ax.set_ylabel("median score percentile"); ax.legend(fontsize=8)
rise = med["everything"].loc[1] - med["everything"].loc[24]
rep.fig(fig, "score_rise", f"One hour before onset the typical septic hour sits at percentile {med['everything'].loc[1]:.0f} for everything; 24 hours before it sat at {med['everything'].loc[24]:.0f}, a change of {rise:+.0f}. For filled values the change is {med['values, gaps filled'].loc[1] - med['values, gaps filled'].loc[24]:+.0f}." + (" The everything score marks who is at risk and barely says when." if abs(rise) < 5 else ""), SEC)

# %% [markdown]
# ## 6. How much do my assumptions matter?
# Quiet time after an alarm, and the length of the useful window.

# %%
SEC = "8. Testing my own choices"
res = {n: [S.Ward(M).budget(scores[n], refractory=r)["hours"] for r in (1, 4, 8, 12, 24)] for n in main}
fig, ax = panel()
for n, v in res.items(): ax.plot([1, 4, 8, 12, 24], v, "o-", color=COL[n], label=n)
ax.set_xlabel("quiet hours after an alarm"); ax.set_ylabel("warning hours at 0.1 budget"); ax.legend(fontsize=8)
rep.fig(fig, "quiet_time", "Warning hours with 1, 4, 8, 12 and 24 quiet hours. Everything: " + ", ".join(f"{v:.2f}" for v in res["everything"]) + "; clock only: " + ", ".join(f"{v:.2f}" for v in res["clock only"]) + ". The alarm policy changes the answer as much as the choice of input.", SEC)
hz = [6, 12, 24, 48]
res_h = {n: [S.Ward(M, horizon=h).budget(scores[n]) for h in hz] for n in main}
for key, name, lab in [("hours", "window_hours", "warning hours"), ("caught", "window_caught", "share of sepsis patients warned")]:
    fig, ax = panel()
    for n in main: ax.plot(hz, [r[key] for r in res_h[n]], "o-", color=COL[n], label=n)
    ax.set_xticks(hz); ax.set_xlabel("useful window before onset (hours)"); ax.set_ylabel(lab); ax.legend(fontsize=8)
    v = res_h["everything"]
    fmt = "{:.2f}" if key == "hours" else "{:.0%}"
    rep.fig(fig, name, f"Counting alarms as useful from 6, 12, 24 or 48 hours ahead gives {lab} of " + ", ".join(fmt.format(r[key]) for r in v) + " for everything. A longer window makes any model look better, so the window must be stated.", SEC)

# %% [markdown]
# ## 7. Ablations: which part of the input matters?

# %%
SEC = "9. Taking pieces away"
vit = [c for c in SETS["values, gaps filled"] if c.split("_")[0] in S.VITALS or c in G["person"]]
lab_vals = [c for c in SETS["values, gaps filled"] if c.split("_")[0] not in S.VITALS]
abl = {"everything": SETS["everything"],
       "everything without clock": [c for c in SETS["everything"] if c not in G["clock"]],
       "everything without ordering": [c for c in SETS["everything"] if c not in G["ordering"]],
       "vitals only, gaps filled": vit,
       "lab values only, gaps filled": lab_vals,
       "values filled + ordering": SETS["values, gaps filled"] + G["ordering"]}
abl_res = {}
for n, cols in abl.items():
    s = scores[n] if n in scores else S.cv_score(X, y, pid, cols)
    abl_res[n] = W.budget(s)
    rep.result(f"dev hours at 0.1: {n}", float(abl_res[n]["hours"]))
v = pd.Series({n: r["hours"] for n, r in abl_res.items()}).sort_values()
fig, ax = panel(7.5, 3.6); ax.barh(v.index, v.values, color=BLUE); ax.set_xlabel("warning hours at 0.1 budget")
for i, val in enumerate(v.values): ax.text(val, i, f" {val:.2f}", va="center", fontsize=8)
ax.margins(x=.12)
rep.fig(fig, "ablations", f"Removing the clock moves everything from {v['everything']:.2f} to {v['everything without clock']:.2f} hours; removing ordering counts (blanks still in) gives {v['everything without ordering']:.2f}. Vitals alone give {v['vitals only, gaps filled']:.2f}.", SEC)

# %% [markdown]
# ## 8. Tuning, folds and data size

# %%
SEC = "10. Tuning and stability"
cols = SETS["everything"]
grid = {}
for leaves in (7, 31, 127):
    for trees in (80, 150, 300):
        if (leaves, trees) == (31, 150):
            grid[(leaves, trees)] = at["everything"]["hours"]
        elif leaves == 31 or trees == 150:
            grid[(leaves, trees)] = W.budget(S.cv_score(X, y, pid, cols, leaves=leaves, trees=trees))["hours"]
g = pd.Series(grid).unstack()
fig, ax = panel(6, 3.4)
im = ax.imshow(g, cmap="viridis"); ax.grid(False)
ax.set_xticks(range(g.shape[1]), g.columns); ax.set_yticks(range(g.shape[0]), g.index); ax.set_xlabel("trees"); ax.set_ylabel("leaves per tree")
for i in range(g.shape[0]):
    for j in range(g.shape[1]):
        if not np.isnan(g.iloc[i, j]): ax.text(j, i, f"{g.iloc[i, j]:.2f}", ha="center", va="center", color="white")
fig.colorbar(im, ax=ax, label="warning hours")
rep.fig(fig, "tuning_grid", f"Across the five settings tried (a cross through the default) warning hours stay between {np.nanmin(g.values):.2f} and {np.nanmax(g.values):.2f}. I keep 31 leaves and 150 trees for the exam.", SEC)

f = S.folds(pid)
per = {}
for n in main:
    per[n] = []
    for i in range(3):
        mk = f == i
        mm = {k: v[mk] for k, v in M.items()}
        per[n].append(S.Ward(mm).budget(scores[n][mk])["hours"])
fig, ax = panel(7.5, 3.4)
for j, n in enumerate(main): ax.scatter([j] * 3, per[n], color=COL[n], s=40)
ax.set_xticks(range(len(main)), main, rotation=15, fontsize=8); ax.set_ylabel("warning hours, one dot per fold")
spread = max(max(v) - min(v) for v in per.values())
rep.fig(fig, "fold_spread", f"The same input scored on three separate patient groups differs by up to {spread:.2f} hours. Gaps smaller than that are noise.", SEC)

codes, uniq = pd.factorize(pid)
order = np.random.default_rng(S.SEED).permutation(len(uniq))
fracs, lc = [.1, .25, .5, 1.0], []
tr_all, te = f != 0, f == 0
mm = {k: v[te] for k, v in M.items()}
wt = S.Ward(mm)
for fr in fracs:
    tr = tr_all & np.isin(codes, order[: int(fr * len(uniq))])
    mdl = S.fit(X[tr], y[tr], cols)
    lc.append(wt.budget(S.score(mdl, X[te]))["hours"])
fig, ax = panel(6.5, 3.2); ax.plot([f"{int(f_ * 100)}%" for f_ in fracs], lc, "o-", color=GREEN); ax.set_xlabel("share of training patients used"); ax.set_ylabel("warning hours on fold 1")
rep.fig(fig, "learning_curve", f"On one fold, warning hours go {', '.join(f'{v:.2f}' for v in lc)} as training patients grow from 10% to all of them.", SEC)

# %%
rate = []
thr = at["everything"]["thr"]
a = S.alarms(scores["everything"], M, thr)
a = a[~W.useful[a]]
hour = np.clip(M["t"][a], 0, 120)
all_h = np.clip(M["t"][~W.useful], 0, 120)
bins = np.arange(0, 121, 12)
fa = np.histogram(hour, bins)[0] / (np.histogram(all_h, bins)[0] / 24)
fig, ax = panel(); ax.bar(bins[:-1] + 6, fa, width=10, color=GREEN); ax.axhline(S.BUDGET, color="black", ls=":"); ax.set_xlabel("hour in ICU"); ax.set_ylabel("false alarms per bed per day")
rep.fig(fig, "false_alarms_by_hour", f"The budget holds on average, yet it is uneven: {fa.min():.2f} to {fa.max():.2f} false alarms per bed per day across 12 hour blocks of a stay.", SEC)
