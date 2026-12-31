# %% [markdown]
# # Sepsis early warning, part 3: the final exam and what the model learned
#
# Two sealed sets are opened here:
# * **A exam**: patients of hospital A that no earlier step touched.
# * **B**: all of hospital B. Models trained on A meet a hospital they never saw.
#
# One honest warning: I ran this notebook more than once. After the first look I added the inputs "ordering, counts only" and
# "no clock inputs" and the random alarm baseline. Read those three as follow-up checks. Model settings and carried thresholds were never
# tuned on the sealed sets. The "re-set" thresholds do use exam labels, to compare inputs at equal false alarm cost. The README lists the runs.
#
# Thresholds are fixed on hospital A development patients with 3-fold scores, then **carried over** unchanged. That is what would happen
# if a ward bought a model built elsewhere. I also show what happens if the threshold is re-set using the new hospital's own alarms.

# %%
import sys, pathlib
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path.insert(0, str(PROJ / "src"))
from nbutil import *
import pandas as pd
from sklearn.metrics import roc_auc_score
import sepsis as S

d = S.raw()
p = S.patients(d)
def load_split(name, fill):
    x = S.rows(d, p, name)
    X, G = S.build(x, fill)
    return x, X, G, S.meta(x, p)

x, X, G, M = load_split("A dev", S.rows(d, p, "A dev"))
pool = x[S.VITALS + S.LABS]
SETS = S.sets(G)
names = list(SETS)
W = S.Ward(M)
thr, models, oof = {}, {}, {}
for n, cols in SETS.items():
    oof[n] = S.cv_score(X, M["y"], M["pid"], cols)
    thr[n] = W.budget(oof[n])["thr"]
    models[n] = S.fit(X, M["y"], cols)
rule_thr = W.budget(S.rule_score(x))["thr"]
print("thresholds fixed")

# %%
exam = {}
for split in ["A exam", "B"]:
    xe, Xe, _, Me = load_split(split, pool)
    sc = {n: S.score(models[n], Xe) for n in names}
    sc["bedside rule"] = S.rule_score(xe)
    sc["random alarms"] = np.random.default_rng(S.SEED).random(len(xe))
    exam[split] = {"x": xe, "X": Xe, "M": Me, "W": S.Ward(Me), "s": sc}
    print(split, len(xe), "hours")
thr["bedside rule"] = rule_thr
thr["random alarms"] = W.budget(np.random.default_rng(S.SEED + 1).random(len(x)))["thr"]
ALL = ["random alarms", "bedside rule"] + names
for split, e in exam.items():
    e["carried"] = {n: e["W"].at(e["s"][n], thr[n]) for n in ALL}
    e["retuned"] = {n: e["W"].budget(e["s"][n]) for n in ALL}
    for n in ALL:
        rep.result(f"{split} hours, threshold retuned: {n}", float(e["retuned"][n]["hours"]))
        rep.result(f"{split} caught, threshold retuned: {n}", float(e["retuned"][n]["caught"]))
        rep.result(f"{split} hours, threshold carried: {n}", float(e["carried"][n]["hours"]))
        rep.result(f"{split} false per bed day, threshold carried: {n}", float(e["carried"][n]["false_per_bed_day"]))
        rep.result(f"{split} AUC: {n}", float(roc_auc_score(e["M"]["y"], e["s"][n])))
    rep.result(f"{split} sepsis patients", int(e["W"].sepsis.sum())); rep.result(f"{split} patients", int(len(e["W"].ids)))

# %% [markdown]
# ## 1. Open the exam
# Same alarm budget of 0.1 false alarms per bed per day.

# %%
SEC = "11. Final exam"
LAB = {"A exam": "hospital A, new patients", "B": "hospital B, never seen"}
for split, key in [("A exam", "a"), ("B", "b")]:
    e = exam[split]
    fig, ax = panel(7.5, 4.6)
    for n in ALL:
        c = e["W"].curve(e["s"][n]); ax.plot(c.false_per_bed_day, c.hours, color=COL[n], label=n)
    ax.axvline(S.BUDGET, color="black", ls=":"); budget_axis(ax); ax.legend(fontsize=8)
    r = e["retuned"]
    rep.fig(fig, f"exam_curves_{key}", f"On {LAB[split]}, at a true 0.1 budget: " + ", ".join(f"{n} {r[n]['hours']:.2f} h" for n in ALL) + ".", SEC)

# %% [markdown]
# **Guess 7:** a threshold carried to hospital B misses the 0.1 budget by more than a quarter.
# **Guess 8:** ordering only loses a larger share of its warning hours in hospital B than values with gaps filled, because ordering habits are local.

# %%
fig, ax = panel(7.5, 5.2)
yy = np.arange(len(ALL))
for off, split, c in [(-.2, "A exam", BLUE), (.2, "B", GOLD)]:
    ax.barh(yy + off, [exam[split]["carried"][n]["false_per_bed_day"] for n in ALL], .4, color=c, label=LAB[split])
ax.axvline(S.BUDGET, color="black", ls=":"); ax.set_yticks(yy, ALL); ax.set_xlabel("false alarms per bed per day with the carried threshold"); ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(.4, 1.1))
fb = {n: exam["B"]["carried"][n]["false_per_bed_day"] for n in ALL}
rep.fig(fig, "budget_drift", f"With thresholds set in hospital A, hospital B gets from {min(fb.values()):.2f} to {max(fb.values()):.2f} false alarms per bed per day where 0.1 was bought. Everything gives {fb['everything']:.2f}, ordering only {fb['ordering only']:.2f}.", SEC)
off_by = max(abs(fb[n] / S.BUDGET - 1) for n in names)
verdict("7", "a carried threshold misses the budget by more than a quarter in hospital B", abs(fb["everything"] / S.BUDGET - 1) > .25, f"Everything gets {fb['everything']:.3f} false alarms per bed per day against a budget of 0.1 ({fb['everything'] / S.BUDGET - 1:+.0%}). The largest miss among all the fitted inputs is {off_by:.0%}.")

keep = {n: exam["B"]["retuned"][n]["hours"] / max(exam["A exam"]["retuned"][n]["hours"], 1e-9) for n in ALL}
fig, ax = panel(7.5, 5)
for off, split, c in [(-.2, "A exam", BLUE), (.2, "B", GOLD)]:
    ax.barh(yy + off, [exam[split]["retuned"][n]["hours"] for n in ALL], .4, color=c, label=LAB[split])
ax.set_yticks(yy, ALL); ax.set_xlabel("warning hours at a true 0.1 budget"); ax.legend(fontsize=8)
rep.fig(fig, "transfer_hours", "Share of the hospital A warning hours that survive the move to B: " + ", ".join(f"{n} {keep[n]:.0%}" for n in names) + ".", SEC)
verdict("8", "ordering only travels worse than filled values", keep["ordering only"] < keep["values, gaps filled"], f"Ordering only keeps {keep['ordering only']:.0%} of its hours, filled values keep {keep['values, gaps filled']:.0%}.")

fig, ax = panel(7.5, 5)
for off, split, c in [(-.2, "A exam", BLUE), (.2, "B", GOLD)]:
    ax.barh(yy + off, [rep.res[f"{split} AUC: {n}"] for n in ALL], .4, color=c, label=LAB[split])
ax.set_xlim(.4, .9); ax.set_yticks(yy, ALL); ax.set_xlabel("hourly AUC"); ax.legend(fontsize=8)
rep.fig(fig, "exam_auc", f"Hourly AUC for everything is {rep.res['A exam AUC: everything']:.3f} on A and {rep.res['B AUC: everything']:.3f} on B; for ordering only {rep.res['A exam AUC: ordering only']:.3f} and {rep.res['B AUC: ordering only']:.3f}.", SEC)

# %% [markdown]
# ## 2. How sure are these numbers?
# Patients are resampled 300 times (bootstrap), whole patients at a time.

# %%
for split, key in [("A exam", "a"), ("B", "b")]:
    e = exam[split]
    bs = S.bootstrap(e["W"], [e["s"][n] for n in ALL], [e["retuned"][n]["thr"] for n in ALL])
    for j, n in enumerate(ALL):
        lo, hi = np.quantile(bs[:, j, 0], [.025, .975])
        rep.result(f"{split} hours range low: {n}", float(lo)); rep.result(f"{split} hours range high: {n}", float(hi))
    fig, ax = panel(7.5, 5)
    mid = [e["retuned"][n]["hours"] for n in ALL]
    lows = np.quantile(bs[:, :, 0], .025, axis=0); highs = np.quantile(bs[:, :, 0], .975, axis=0)
    for i, n in enumerate(ALL): ax.plot([lows[i], highs[i]], [i, i], color=COL[n], lw=4); ax.plot(mid[i], i, "o", color="black")
    ax.set_yticks(range(len(ALL)), ALL); ax.set_xlabel(f"warning hours, 95% range ({LAB[split]})")
    i = ALL.index("everything")
    rep.fig(fig, f"ranges_{key}", f"On {LAB[split]}, everything gives {mid[i]:.2f} hours (95% range {lows[i]:.2f} to {highs[i]:.2f}).", SEC)
    diff = bs[:, ALL.index("everything"), 0] - bs[:, ALL.index("values, gaps filled"), 0]
    fig, ax = panel(6.5, 3); ax.hist(diff, bins=30, color=BLUE); ax.axvline(0, color="black"); ax.set_xlabel(f"hours: everything minus filled values ({LAB[split]})"); ax.set_ylabel("resamples")
    lo, hi = np.quantile(diff, [.025, .975])
    clk = bs[:, ALL.index("everything"), 0] - bs[:, ALL.index("clock only"), 0]
    clo, chi = np.quantile(clk, [.025, .975])
    rep.result(f"{split} everything minus clock only low", float(clo)); rep.result(f"{split} everything minus clock only high", float(chi))
    rep.result(f"{split} everything minus filled values low", float(lo)); rep.result(f"{split} everything minus filled values high", float(hi))
    rep.fig(fig, f"gain_from_behaviour_{key}", f"On {LAB[split]}, adding gaps, ordering and clock to filled values adds {np.median(diff):+.2f} hours (95% range {lo:+.2f} to {hi:+.2f}). Against the clock alone, everything adds {np.median(clk):+.2f} ({clo:+.2f} to {chi:+.2f}).", SEC)

# %% [markdown]
# ## 3. The other direction: train on B, test on A
# B has its own development model; the threshold comes from B and is carried to the A exam patients.

# %%
SEC = "12. The other direction"
xb, Xb, _, Mb = load_split("B", S.rows(d, p, "B"))
xa2, Xa2, _, Ma2 = load_split("A exam", xb[S.VITALS + S.LABS])
Wb, Wa2 = S.Ward(Mb), S.Ward(Ma2)
rev = {}
for n, cols in SETS.items():
    s_oof = S.cv_score(Xb, Mb["y"], Mb["pid"], cols)
    mdl = S.fit(Xb, Mb["y"], cols)
    s = S.score(mdl, Xa2)
    rev[n] = {"home": Wb.budget(s_oof), "carried": Wa2.at(s, Wb.budget(s_oof)["thr"]), "retuned": Wa2.budget(s)}
    rep.result(f"B to A hours, retuned: {n}", float(rev[n]["retuned"]["hours"]))
    rep.result(f"B to A false per bed day, carried: {n}", float(rev[n]["carried"]["false_per_bed_day"]))
del Xb, xb, xa2, Xa2
nn = names
yy = np.arange(len(nn))
fig, ax = panel(7.5, 4.6)
ax.barh(yy - .2, [rev[n]["home"]["hours"] for n in nn], .4, color=GOLD, label="trained and tested in B")
ax.barh(yy + .2, [rev[n]["retuned"]["hours"] for n in nn], .4, color=BLUE, label="trained in B, tested in A")
ax.set_yticks(yy, nn); ax.set_xlabel("warning hours at 0.1 budget"); ax.legend(fontsize=8)
rep.fig(fig, "b_to_a_hours", "Going from B to A, warning hours move: " + ", ".join(f"{n} {rev[n]['home']['hours']:.2f} to {rev[n]['retuned']['hours']:.2f}" for n in nn) + ".", SEC)
fig, ax = panel(7.5, 4.6)
ax.barh(yy, [rev[n]["carried"]["false_per_bed_day"] for n in nn], color=[COL[n] for n in nn]); ax.axvline(S.BUDGET, color="black", ls=":"); ax.set_yticks(yy, nn); ax.set_xlabel("false alarms per bed per day in A with B's threshold")
rep.fig(fig, "b_to_a_budget", "Thresholds set in B and used in A give: " + ", ".join(f"{n} {rev[n]['carried']['false_per_bed_day']:.2f}" for n in nn) + " false alarms per bed per day, against 0.1 bought.", SEC)

table = pd.DataFrame({"A to A": {n: exam["A exam"]["retuned"][n]["hours"] for n in nn}, "A to B": {n: exam["B"]["retuned"][n]["hours"] for n in nn},
                      "B to B": {n: rev[n]["home"]["hours"] for n in nn}, "B to A": {n: rev[n]["retuned"]["hours"] for n in nn}})
fig, ax = panel(7, 3.8)
ax.imshow(table, cmap="viridis", aspect="auto"); ax.grid(False)
ax.set_xticks(range(4), table.columns); ax.set_yticks(range(len(nn)), nn); ax.set_xlabel("trained in, then tested in")
for i in range(len(nn)):
    for j in range(4): ax.text(j, i, f"{table.iloc[i, j]:.2f}", ha="center", va="center", color="black" if table.iloc[i, j] > 2 else "white")
rep.fig(fig, "transfer_matrix", f"Warning hours for every train and test pair. Everything runs from {table.loc['everything'].min():.2f} to {table.loc['everything'].max():.2f}.", SEC)

# %% [markdown]
# ## 4. Why the hospitals differ

# %%
SEC = "13. What differs between hospitals"
ra = d[d.hosp == "A"][S.VITALS + S.LABS].notna().mean(); rb = d[d.hosp == "B"][S.VITALS + S.LABS].notna().mean()
gap = (rb - ra)
top = gap.abs().sort_values().tail(12).index
fig, ax = panel(7.5, 5)
yy = np.arange(len(top))
ax.barh(yy - .2, ra[top] * 100, .4, color=BLUE, label="hospital A"); ax.barh(yy + .2, rb[top] * 100, .4, color=GOLD, label="hospital B")
ax.set_yticks(yy, top); ax.set_xlabel("percent of hours measured"); ax.legend()
big = top[-1]
rep.fig(fig, "measuring_a_vs_b", f"The two hospitals measure differently. Biggest gap: {big} is filled in {ra[big]:.1%} of hours in A and {rb[big]:.1%} in B.", SEC)
for c, name in [("labs_last24", "labs_per_day"), ("labs_now", "labs_per_hour")]:
    fig, ax = panel()
    cap = np.quantile(X[c], .99)
    bins = np.linspace(0, cap, 25) if c == "labs_last24" else np.arange(0, 22)
    for Xx, col, lab in [(exam["A exam"]["X"], BLUE, "A"), (exam["B"]["X"], GOLD, "B")]:
        ax.hist(Xx[c].clip(upper=bins[-1]), bins=bins, density=True, alpha=.55, color=col, label=f"hospital {lab}")
    if c == "labs_now": ax.set_yscale("log")
    ax.set_xlabel("lab results in the last 24 hours" if c == "labs_last24" else "lab results in one hour"); ax.set_ylabel("share of hours"); ax.legend()
    rep.fig(fig, name, f"Mean {'lab results in the last 24 hours' if c == 'labs_last24' else 'lab results per hour'}: {exam['A exam']['X'][c].mean():.2f} in A and {exam['B']['X'][c].mean():.2f} in B.", SEC)

# %% [markdown]
# ## 5. Is the risk number honest?
# Calibration: among hours given a 3% risk, do about 3% really sit in a pre-onset window?

# %%
SEC = "14. Calibration"
for split, key in [("A exam", "a"), ("B", "b")]:
    e = exam[split]
    s, yv = e["s"]["everything"], e["M"]["y"]
    q = pd.qcut(s, 10, duplicates="drop")
    g = pd.DataFrame({"p": s, "y": yv}).groupby(q, observed=True).mean()
    fig, ax = panel(5, 4)
    top_ = max(g.p.max(), g.y.max()) * 1.1
    ax.plot([0, top_ * 100], [0, top_ * 100], color=GREY, ls=":"); ax.plot(g.p * 100, g.y * 100, "o-", color=GREEN)
    ax.set_xlabel("predicted risk, percent"); ax.set_ylabel("observed share, percent")
    rep.result(f"{split} mean predicted risk", float(s.mean())); rep.result(f"{split} observed share", float(yv.mean()))
    rep.fig(fig, f"calibration_{key}", f"On {LAB[split]} the mean predicted risk is {s.mean():.2%} and the observed share {yv.mean():.2%}; in the highest tenth, {g.p.iloc[-1]:.1%} predicted against {g.y.iloc[-1]:.1%} seen.", SEC)

# %% [markdown]
# ## 6. Who gets missed?

# %%
SEC = "15. Subgroups and misses"
def by_group(split, key_fn, order, name, label):
    e = exam[split]
    warn, _ = e["W"].per_patient(e["s"]["everything"], e["retuned"]["everything"]["thr"])
    info = p.loc[e["W"].ids].copy()
    info["warn"] = warn; info["g"] = key_fn(info)
    s = info[info.sepsis == 1].groupby("g", observed=True).warn.agg(["mean", "size", lambda v: (v > 0).mean()])
    s.columns = ["hours", "n", "caught"]; s = s.reindex(order).dropna()
    fig, ax = panel(7, 3.2)
    ax.bar([str(i) for i in s.index], s.hours, color=BLUE)
    for i, r in enumerate(s.itertuples()): ax.text(i, r.hours, f"n={int(r.n)}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("warning hours"); ax.set_xlabel(label); ax.margins(y=.15)
    rep.fig(fig, name, f"By {label} ({LAB[split]}): " + ", ".join(f"{i} {r.hours:.2f} h" for i, r in zip(s.index, s.itertuples())) + ". Small groups are noisy.", SEC)

for split, key in [("B", "b")]:
    by_group(split, lambda i: pd.cut(i.age, [0, 50, 65, 75, 200], labels=["under 50", "50 to 65", "65 to 75", "over 75"]), ["under 50", "50 to 65", "65 to 75", "over 75"], f"by_age_{key}", "age")
by_group("B", lambda i: np.where(i.male == 1, "male", "female"), ["female", "male"], "by_sex_b", "sex")
by_group("B", lambda i: np.where(i.micu == 1, "medical", np.where(i.sicu == 1, "surgical", "not recorded")), ["medical", "surgical", "not recorded"], "by_unit_b", "ICU unit")
by_group("B", lambda i: pd.cut(i.onset, [0, 12, 48, 120, 10000], labels=["by hour 12", "hour 13 to 48", "hour 49 to 120", "after hour 120"]), ["by hour 12", "hour 13 to 48", "hour 49 to 120", "after hour 120"], "by_onset_b", "onset time")

e = exam["B"]
shown = ["clock only", "values, gaps filled", "no clock inputs", "everything"]
late = pd.cut(e["W"].onset[e["W"].sepsis], [0, 12, 48, 120, 10000], labels=["by hour 12", "hour 13 to 48", "hour 49 to 120", "after hour 120"])
bt = pd.DataFrame({n: pd.Series(e["W"].per_patient(e["s"][n], e["retuned"][n]["thr"])[0][e["W"].sepsis]).groupby(late, observed=False).mean() for n in shown})
fig, ax = panel(7.5, 3.8)
for j, n in enumerate(shown): ax.bar(np.arange(len(bt)) + (j - 1.5) * .2, bt[n], .2, color=COL[n], label=n)
ax.set_xticks(range(len(bt)), bt.index); ax.set_xlabel("onset time (hospital B)"); ax.set_ylabel("warning hours"); ax.legend(fontsize=8)
for n in shown:
    for k in bt.index: rep.result(f"B hours, onset {k}: {n}", float(bt.loc[k, n]))
rep.fig(fig, "onset_time_by_input", "Hospital B, patients with onset by hour 48, best of the two early groups in warning hours: " + ", ".join(f"{n} {bt[n].iloc[:2].max():.2f}" for n in shown) + ". After hour 120: " + ", ".join(f"{n} {bt[n].iloc[-1]:.2f}" for n in shown) + ".", SEC)

e = exam["B"]
warn, _ = e["W"].per_patient(e["s"]["everything"], e["retuned"]["everything"]["thr"])
hit = pd.Series(warn > 0, index=e["W"].ids)[e["W"].sepsis]
feat = e["X"][["labs_last24", "raw_HR_last", "raw_Resp_last", "raw_Temp_last"]].copy()
feat["pid"] = e["M"]["pid"]; feat = feat[e["W"].useful].groupby("pid").mean()
feat["group"] = np.where(hit.reindex(feat.index), "warned", "missed")
m_ = feat.groupby("group").mean()
for c, name, label in [("labs_last24", "missed_labs", "lab results in the last 24 hours")]:
    fig, ax = panel(5.5, 3); ax.bar(m_.index, m_[c], color=[RED, GREEN]); ax.set_ylabel(f"mean {label}")
    rep.fig(fig, name, f"In the useful window, missed patients averaged {m_.loc['missed', c]:.1f} for {label} and warned patients {m_.loc['warned', c]:.1f}.", SEC)

# %% [markdown]
# ## 7. What did the model learn? Two methods
# **Method 1, shuffle a whole family** of columns among hours and see how many warning hours vanish.
# **Method 2, SHAP** (LightGBM's built-in contributions): how much each column pushed each score up or down.

# %%
SEC = "16. What the model learned"
e = exam["A exam"]
mdl = models["everything"]
cols = SETS["everything"]
fam = {"vital values": [c for c in G["raw"] if c.split("_")[1] in S.VITALS], "lab values (with gaps)": [c for c in G["raw"] if c.split("_")[1] not in S.VITALS],
       "ordering counts": G["ordering"], "clock": G["clock"], "age and sex": G["person"]}
rng = np.random.default_rng(S.SEED)
base_h = e["retuned"]["everything"]["hours"]
drop = {}
for k, cs in fam.items():
    Xs = e["X"][cols].copy()
    perm = rng.permutation(len(Xs))
    for c in cs: Xs[c] = Xs[c].to_numpy()[perm]
    drop[k] = base_h - e["W"].budget(S.score(mdl, Xs))["hours"]
    rep.result(f"hours lost when shuffled: {k}", float(drop[k]))
v = pd.Series(drop).sort_values()
fig, ax = panel(7, 3.2); ax.barh(v.index, v.values, color=BLUE); ax.set_xlabel("warning hours lost when the family is shuffled (A exam)")
others = v.drop("clock")
rep.fig(fig, "shuffle_families", f"Shuffling the clock costs {v['clock']:.2f} warning hours. Shuffling any other family changes the total by {others.min():+.2f} to {others.max():+.2f} hours (a negative number means the model did slightly better without it).", SEC)

idx = rng.choice(len(e["X"]), 3000, replace=False)
pre = np.flatnonzero(e["W"].useful)
idx = np.unique(np.r_[idx, rng.choice(pre, min(1000, len(pre)), replace=False)])
contrib = mdl[0].predict_proba(e["X"][cols].iloc[idx], pred_contrib=True)[:, :-1]
contrib = pd.DataFrame(contrib, columns=cols)
rand = contrib.iloc[np.isin(idx, rng.choice(len(e["X"]), 3000, replace=False)) | ~e["W"].useful[idx]]
top = rand.abs().mean().sort_values().tail(15)
famof = {c: k for k, cs in fam.items() for c in cs}
fcol = {"vital values": BLUE, "lab values (with gaps)": GOLD, "ordering counts": RED, "clock": GREY, "age and sex": GREEN}
fig, ax = panel(7.5, 5.2)
ax.barh([c.replace("raw_", "") for c in top.index], top.values, color=[fcol[famof[c]] for c in top.index]); ax.set_xlabel("mean size of push on the score (log odds)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in fcol.values()], labels=list(fcol), fontsize=7)
rep.fig(fig, "shap_top", f"The strongest column is {top.index[-1].replace('raw_', '')} ({famof[top.index[-1]]}), then {top.index[-2].replace('raw_', '')} ({famof[top.index[-2]]}).", SEC)
share_abs = pd.Series({k: rand[cs].abs().sum(axis=1).mean() for k, cs in fam.items()}); share_abs /= share_abs.sum()
rep.result("shap share: ordering counts", float(share_abs["ordering counts"])); rep.result("shap share: clock", float(share_abs["clock"]))
fig, ax = panel(7, 3.2); v = share_abs.sort_values(); ax.barh(v.index, v.values * 100, color=[fcol[k] for k in v.index]); ax.set_xlabel("percent of all pushes")
rep.fig(fig, "shap_families", "Share of all pushes by family: " + ", ".join(f"{k} {val:.0%}" for k, val in v[::-1].items()) + ". Blanks inside the lab values also carry ordering information.", SEC)

sel = e["W"].lead[idx]
bins = {"25 to 48 h before": (24, 48), "13 to 24 h": (12, 24), "7 to 12 h": (6, 12), "1 to 6 h": (0, 6)}
push = pd.DataFrame({lab: {k: contrib.loc[(sel > lo) & (sel <= hi), cs].sum(axis=1).mean() for k, cs in fam.items()} for lab, (lo, hi) in bins.items()}).T
fig, ax = panel()
for k in fam: ax.plot(push.index, push[k], "o-", color=fcol[k], label=k)
ax.axhline(0, color="black", lw=1); ax.set_ylabel("mean push toward alarm (log odds)"); ax.legend(fontsize=7)
rep.fig(fig, "shap_over_time", f"In the last 6 hours the mean push is " + ", ".join(f"{k} {push.loc['1 to 6 h', k]:+.2f}" for k in fam) + ".", SEC)

blank = e["X"]["raw_Lactate_last"].iloc[idx].isna().to_numpy()
c_ = contrib["raw_Lactate_last"]
fig, ax = panel(5.5, 3); ax.bar(["no lactate yet", "lactate measured"], [c_[blank].mean(), c_[~blank].mean()], color=[GREY, GOLD]); ax.axhline(0, color="black", lw=1); ax.set_ylabel("mean push from lactate (log odds)")
rep.fig(fig, "lactate_blank_push", f"A blank lactate pushes the score by {c_[blank].mean():+.3f} and a measured one by {c_[~blank].mean():+.3f} on average: the model reads whether the test was ordered.", SEC)

# %% [markdown]
# ## 8. A counterfactual: what if the staff had ordered nothing new?
# Take the exam hours and set every ordering count to "nothing in the last 24 hours", keeping body values. Same threshold.

# %%
SEC = "17. Counterfactual"
Xc = e["X"][cols].copy()
for c in G["ordering"]:
    Xc[c] = 0.0 if (c.endswith("count24") or c.startswith("labs_")) else np.nan
sc = S.score(mdl, Xc)
r0, r1 = e["carried"]["everything"], e["W"].at(sc, thr["everything"])
r2 = e["W"].budget(sc)
rep.result("counterfactual hours, same threshold", float(r1["hours"])); rep.result("counterfactual hours, retuned", float(r2["hours"]))
fig, ax = panel(7, 3.2)
vals = [r0["hours"], r1["hours"], r2["hours"]]
ax.bar(["real ordering", "quiet ordering,\nsame threshold", "quiet ordering,\nthreshold re-set"], vals, color=[GREEN, RED, GOLD])
for i, val in enumerate(vals): ax.text(i, val, f"{val:.2f}", ha="center", va="bottom")
ax.set_ylabel("warning hours"); ax.margins(y=.15)
rep.fig(fig, "quiet_ordering", f"With the same alarm setting, real ordering gives {r0['hours']:.2f} hours at {r0['false_per_bed_day']:.2f} false alarms per bed per day, and quiet ordering gives {r1['hours']:.2f} at {r1['false_per_bed_day']:.2f}. With the threshold re-set to 0.1, quiet ordering gives {r2['hours']:.2f} against {e['retuned']['everything']['hours']:.2f} for real ordering. Silencing the ordering columns moves the result little.", SEC)

# %% [markdown]
# ## 9. Summary

# %%
SEC = "18. Summary"
fig, ax = panel(8, 4)
for n in ALL:
    a, b = exam["A exam"]["retuned"][n], exam["B"]["retuned"][n]
    ax.plot([0, 1], [a["hours"], b["hours"]], "o-", color=COL[n], label=n)
ax.set_xticks([0, 1], ["hospital A, new patients", "hospital B, never seen"]); ax.set_ylabel("warning hours at 0.1 budget"); ax.set_xlim(-.2, 1.9); ax.legend(fontsize=8, loc="center right")
rep.fig(fig, "summary_slope", f"Trained on A at a 0.1 budget, everything gives {exam['A exam']['retuned']['everything']['hours']:.2f} hours at home and {exam['B']['retuned']['everything']['hours']:.2f} away; filled values give {exam['A exam']['retuned']['values, gaps filled']['hours']:.2f} and {exam['B']['retuned']['values, gaps filled']['hours']:.2f}.", SEC)
