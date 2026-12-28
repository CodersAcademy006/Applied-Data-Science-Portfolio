# %% [markdown]
# # Diabetes readmissions, part 1: audit, cleaning, and what goes with coming back
#
# Part 0 listed the traps. Here I test each one with numbers, clean the table with every removal counted, and then look at which facts about a stay go with a return within 30 days.
#
# **Why this order:** cleaning rules should come from evidence, so first I check the traps (died or hospice patients, hidden `?` values, repeat patients), then I look at the clean table. Every "guess" below is written before I compute the answer, and the verdict line is printed by code so the words cannot drift away from the numbers.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import statsmodels.formula.api as smf
from sklearn.metrics import mutual_info_score
from reportkit import Report, stage
from nbutil import SMOKE, paths, load, say, verdict, rate_by, rate_bars, wilson
from data import EXPIRED, HOSPICE, AGE_ORDER
from features import NUM
pd.set_option("display.width", 170, "display.max_columns", 60)
PROJ, OUT = paths(HERE)
rep = Report(OUT)
raw, df, log, f = load(PROJ)
base = df.y.mean()
print("smoke run" if SMOKE else "full run", raw.shape, "->", df.shape, "base rate", round(base, 4))
C1, C2, RED = "#5c7c8a", "#9db4c0", "#c0504d"

# %% [markdown]
# ## 1. The traps from part 0, tested one by one

# %% [markdown]
# ### 1.1 Do patients who died or went to hospice have a `readmitted` value that makes sense?
# **Why:** if the data says a patient who died came back within 30 days, either the label is wrong or the code is. If it says "never came back", the label is true but meaningless, because death is the reason and not the care.

# %%
kind = np.where(raw.discharge_disposition_id.isin(EXPIRED), "died", np.where(raw.discharge_disposition_id.isin(HOSPICE), "hospice", "everyone else"))
tab = pd.crosstab(kind, raw.readmitted, normalize="index").mul(100).reindex(["died", "hospice", "everyone else"])[["<30", ">30", "NO"]]
cnt = pd.Series(kind).value_counts()
print(tab.round(1).assign(stays=cnt.reindex(tab.index)))
fig, ax = plt.subplots(figsize=(8, 3.4)); tab.plot.barh(stacked=True, ax=ax, color=[RED, C1, C2]); ax.set_xlabel("% of stays"); ax.set_ylabel(""); ax.legend(title="readmitted", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False); ax.invert_yaxis()
died_ret = tab.loc["died", "<30"] + tab.loc["died", ">30"]; hos_30 = tab.loc["hospice", "<30"]
rep.fig(fig, "ended_stays_labels", f"Among {cnt['died']:,} stays that ended in death, {tab.loc['died','NO']:.0f}% are labelled 'NO' and {tab.loc['died','<30']:.1f}% are labelled as returning within 30 days. Among {cnt['hospice']:,} hospice stays, {hos_30:.1f}% carry a '<30' label against {tab.loc['everyone else','<30']:.1f}% for everyone else.", "1. Cleaning and the target")
verdict("a patient who died should never be labelled as a readmission.", died_ret < 1, f"{tab.loc['died','<30']:.1f}% of the stays that ended in death carry '<30' and {tab.loc['died','>30']:.1f}% carry '>30'. " + ("A dead patient cannot return, so these few labels are record errors and the rows have to go." if died_ret >= 1 else "The labels are consistent, yet the rows are still useless because death says nothing about care."))

# %% [markdown]
# **Note 1.1.** Either way the rows cannot teach a model anything about care quality, so they are removed. The hospice rows have a much lower return rate too (people there are not meant to return), and keeping them would teach the model "this discharge code means no return" for the wrong reason. Part 2 measures how much keeping them would change the score.

# %% [markdown]
# ### 1.2 The cleaning log
# **Why:** every row I drop has to be countable. The waterfall shows how many rows each rule removes. Columns are dropped too, and the log says which.

# %%
rows = len(raw); steps = [("raw table", rows)]
for name, n in log[:3]:
    rows -= n; steps.append((name.split(" (")[0], rows))
for name, n in log: print(f"{n:>7,}  {name}")
fig, ax = plt.subplots(figsize=(8.5, 3.8)); lab = [s[0] for s in steps]; val = [s[1] for s in steps]
ax.bar(lab, val, color=[C1] + [C2] * (len(val) - 1)); ax.set_ylim(min(val) * .96, max(val) * 1.01); ax.set_ylabel("rows left")
for i, v in enumerate(val): ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
removed = len(raw) - len(df)
rep.fig(fig, "cleaning_waterfall", f"Cleaning removes {removed:,} of {len(raw):,} rows ({100*removed/len(raw):.1f}%): {log[0][1]:,} who died, {log[1][1]:,} sent to hospice and {log[2][1]:,} with an invalid gender. {len(df):,} stays are left, and the figure axis starts above zero to make the small drops visible.", "1. Cleaning and the target")
rep.result("rows after cleaning", len(df)); rep.result("rows removed", removed)
rep.result("died stays removed", log[0][1]); rep.result("hospice stays removed", log[1][1])

# %% [markdown]
# **Note 1.2.** Beyond the rows, `weight` is dropped (97% `?`) together with columns that hold a single value for every stay (a column that never changes cannot explain anything). For race, payer and specialty the `?` is kept as its own category called Unknown or Missing, because the next check asks whether being missing carries information. For diagnosis codes the `?` becomes an empty value and later falls into a "Missing" disease group.

# %% [markdown]
# ### 1.3 The target
# **Why this definition:** hospitals are judged on returns within 30 days, and the lookup says `<30` means exactly that. So `y = 1` when `readmitted == "<30"`, else 0. The `>30` stays count as 0 because the patient did come back but outside the 30-day window that policy looks at.

# %%
vc = df.readmitted.value_counts()
alt = (df.readmitted != "NO").mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].bar(["NO", ">30", "<30"], [vc["NO"], vc[">30"], vc["<30"]], color=[C2, C1, RED]); ax[0].set_ylabel("stays"); ax[0].set_title("Clean table, three raw labels")
for i, k in enumerate(["NO", ">30", "<30"]): ax[0].text(i, vc[k], f"{100*vc[k]/len(df):.1f}%", ha="center", va="bottom")
ax[1].bar(["our target:\nreturn within 30 days", "any return"], [100 * base, 100 * alt], color=[RED, C1]); ax[1].set_ylabel("% of stays"); ax[1].set_title("Two ways to define the target")
for i, v in enumerate([100 * base, 100 * alt]): ax[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom")
rep.fig(fig, "target_definition", f"After cleaning, {100*base:.1f}% of stays are a 30-day return ({vc['<30']:,} of {len(df):,}). A looser target (any return at all) would make {100*alt:.1f}% positive, about {alt/base:.1f} times as many, and it would mix in patients who came back a year later.", "1. Cleaning and the target")
rep.result("30-day readmission rate (clean)", 100 * base)
say(f"**Note 1.3.** About 1 stay in {1/base:.0f} is a positive. A model that answers 'no return' every time would be right {100*(1-base):.1f}% of the time and catch nobody, which is why accuracy is dropped as a measure.")

# %% [markdown]
# ### 1.4 Does being missing carry information?
# **Guess:** the stays with a missing specialty or payer are a different kind of stay, so their return rate differs from the rest. **Why it matters:** if the answer is yes, then replacing the `?` with a typical value would erase a signal, so I keep "Missing" as its own category.

# %%
miss = [("race", "Unknown"), ("payer_code", "Missing"), ("medical_specialty", "Missing")]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True); out = []
for a, (c, lab) in zip(ax, miss):
    g = df.assign(grp=np.where(df[c] == lab, "missing", "known")).groupby("grp").y.agg(["size", "sum"]); g.columns = ["n", "k"]; g["rate"] = g.k / g.n; g["lo"], g["hi"] = wilson(g.k, g.n); g = g.reindex(["known", "missing"])
    rate_bars(a, g, base, c, color=[C2, RED]); a.set_title(f"{c}: {100*g.n['missing']/g.n.sum():.1f}% missing"); out.append((c, g))
    a.set_ylabel("30-day readmission rate (%)" if c == "race" else "")
msg = "; ".join(f"{c}: missing {100*g.rate['missing']:.1f}% vs known {100*g.rate['known']:.1f}%" for c, g in out)
rep.fig(fig, "missing_vs_outcome", f"Return rate for stays where the value is missing vs known. {msg}. Whiskers are 95% ranges.", "1. Cleaning and the target")
sp = dict(out)["medical_specialty"]; sig = sp.hi["missing"] < sp.lo["known"] or sp.lo["missing"] > sp.hi["known"]
verdict("missing specialty marks a different kind of stay with its own return rate.", sig, f"Missing {100*sp.rate['missing']:.1f}% vs known {100*sp.rate['known']:.1f}%, and the 95% ranges {'do not overlap' if sig else 'overlap'}.")

# %% [markdown]
# ### 1.5 Repeat patients
# **Guess:** a patient who has been in hospital many times is more likely to come back again. **Why:** it tests two things at once. First, whether patient history matters for the model. Second, how much the "same patient on both sides of the split" trap can inflate scores, since people with several stays resemble themselves.

# %%
d = df.copy(); d["n_stays"] = d.groupby("patient_nbr").encounter_id.transform("size"); d["order"] = d.groupby("patient_nbr").encounter_id.rank(method="first").astype(int)
d["stays_b"] = pd.cut(d.n_stays, [0, 1, 2, 3, 5, 1000], labels=["1", "2", "3", "4-5", "6+"]); d["order_b"] = pd.cut(d["order"], [0, 1, 2, 3, 1000], labels=["1st", "2nd", "3rd", "4th+"])
t1 = rate_by(d, "stays_b"); t2 = rate_by(d, "order_b")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); rate_bars(ax[0], t1, base, "stays this patient has in the data"); rate_bars(ax[1], t2, base, "which of the patient's stays (by encounter id)")
ax[0].set_title("By how many stays the patient has"); ax[1].set_title("By the order of the stay")
rep.fig(fig, "repeat_patients", f"Patients with 6 or more stays return within 30 days {100*t1.rate['6+']:.1f}% of the time vs {100*t1.rate['1']:.1f}% for one-stay patients. The first stay of a patient returns {100*t2.rate['1st']:.1f}% and stays from the 4th on {100*t2.rate['4th+']:.1f}%.", "1. Cleaning and the target")
verdict("patients with more stays come back more often.", t1.rate["6+"] > t1.rate["1"], f"{100*t1.rate['6+']:.1f}% for 6+ stays vs {100*t1.rate['1']:.1f}% for one stay. One caution: a patient who is already known to have many stays has, by construction, had more chances to be flagged, so this bar mixes cause and bookkeeping and I use `number_inpatient` (earlier stays before this one) as the feature instead.")
rep.result("share of stays from repeat patients (%)", 100 * (d.n_stays > 1).mean())

# %% [markdown]
# **Note 1.5.** In the model I never use "how many stays this patient has in the whole table", because that counts stays that happen after the one being predicted (the future). The split in part 2 puts all of a patient's stays on one side.

# %% [markdown]
# ## 2. What goes with a 30-day return
# One chart per question. Bars show the return rate in each group, whiskers are 95% ranges (they widen when a group is small), the dashed line is the overall rate. Every group has at least 30 stays.

# %% [markdown]
# ### 2.1 Which disease was the main diagnosis?
# **Why:** the ICD-9 codes are grouped into families (circulatory, respiratory, diabetes and so on) following the grouping of the paper that published this data. **Guess:** diabetes itself is the riskiest main diagnosis, since the whole group has diabetes and that is the case where it is out of control.

# %%
t = rate_by(f, "dx1_group").sort_values("rate", ascending=False)
fig, ax = plt.subplots(figsize=(9, 4.2)); rate_bars(ax, t, base, "main diagnosis group", horizontal=True)
rep.fig(fig, "dx1_groups", f"By main diagnosis group, the return rate runs from {100*t.rate.iloc[-1]:.1f}% ({t.index[-1]}) to {100*t.rate.iloc[0]:.1f}% ({t.index[0]}). Diabetes as the main diagnosis returns {100*t.rate['Diabetes']:.1f}% (n={t.n['Diabetes']:,}).", "2. What goes with a return")
rk = list(t.index).index("Diabetes") + 1
verdict("diabetes as the main diagnosis has the highest return rate.", t.index[0] == "Diabetes", f"Diabetes ranks {rk} of {len(t)} groups; the top group is {t.index[0]} at {100*t.rate.iloc[0]:.1f}%.")

# %% [markdown]
# ### 2.2 Age
# **Guess:** older patients return more.

# %%
t = rate_by(f, "age", order=AGE_ORDER, min_n=30)
fig, ax = plt.subplots(figsize=(9, 3.8)); rate_bars(ax, t, base, "age band"); plt.setp(ax.get_xticklabels(), rotation=20)
rep.fig(fig, "age_rate", f"Return rate by age band runs from {100*t.rate.min():.1f}% ({t.rate.idxmin()}) to {100*t.rate.max():.1f}% ({t.rate.idxmax()}). Between 60 and 100 the rates are {', '.join(f'{100*v:.1f}%' for v in t.rate.loc['[60-70)':'[90-100)'])}. Bands under 30 hold few stays and have wide whiskers.", "2. What goes with a return")
old = f[f.age_mid >= 65].y.mean(); yng = f[f.age_mid < 65].y.mean()
verdict("older patients return more.", old > yng + .005, f"Patients in bands from 60 up return {100*old:.1f}% vs {100*yng:.1f}% below that. The difference is {100*(old-yng):+.1f} points, which is {'a real but small step' if abs(old-yng)<.03 else 'a clear step'}.")

# %% [markdown]
# ### 2.3 Earlier hospital use
# **Guess:** the best clue is how often the patient was admitted as an inpatient in the year before. **Why:** a patient who keeps coming back is the one most likely to come back again.

# %%
d = f.assign(inp=f.number_inpatient.clip(upper=5).astype(str).replace({"5": "5+"}), emer=f.number_emergency.clip(upper=4).astype(str).replace({"4": "4+"}), outp=f.number_outpatient.clip(upper=5).astype(str).replace({"5": "5+"}))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.7), sharey=True)
ti = rate_by(d, "inp", order=["0", "1", "2", "3", "4", "5+"]); te = rate_by(d, "emer", order=["0", "1", "2", "3", "4+"]); to = rate_by(d, "outp", order=["0", "1", "2", "3", "4", "5+"])
for a, t, x in zip(ax, [ti, te, to], ["inpatient stays last year", "emergency visits last year", "outpatient visits last year"]): rate_bars(a, t, base, x)
for a in ax[1:]: a.set_ylabel("")
rep.fig(fig, "prior_visits_rate", f"Return rate climbs with earlier inpatient stays: {100*ti.rate['0']:.1f}% with none, {100*ti.rate['1']:.1f}% with one, {100*ti.rate['5+']:.1f}% with 5 or more. Emergency visits go from {100*te.rate['0']:.1f}% (none) to {100*te.rate.iloc[-1]:.1f}% (4 or more). Outpatient visits go from {100*to.rate['0']:.1f}% (none) to {100*to.rate.iloc[-1]:.1f}% (5 or more).", "2. What goes with a return")
verdict("earlier inpatient stays are the clearest clue.", (ti.rate.iloc[-1] - ti.rate.iloc[0]) > (to.rate.iloc[-1] - to.rate.iloc[0]), f"Spread from the lowest to highest group is {100*(ti.rate.iloc[-1]-ti.rate.iloc[0]):.1f} points for inpatient and {100*(to.rate.iloc[-1]-to.rate.iloc[0]):.1f} for outpatient.")

# %%
hm = f.assign(inp=f.number_inpatient.clip(upper=3), emer=f.number_emergency.clip(upper=3)).groupby(["inp", "emer"]).y.agg(["mean", "size"]).reset_index()
r = hm.pivot(index="inp", columns="emer", values="mean") * 100; n = hm.pivot(index="inp", columns="emer", values="size")
fig, ax = plt.subplots(figsize=(6.5, 4.6)); ann = r.round(1).astype(str) + "\nn=" + n.astype(int).map("{:,}".format)
sns.heatmap(r, annot=ann, fmt="", cmap="Reds", ax=ax, cbar_kws={"label": "30-day readmission rate (%)"}); ax.set_xlabel("emergency visits last year (3 = 3+)"); ax.set_ylabel("inpatient stays last year (3 = 3+)")
rep.fig(fig, "inpatient_emergency_heatmap", f"With both axes combined, the rate goes from {r.iloc[0,0]:.1f}% (no earlier inpatient and no emergency visits, n={n.iloc[0,0]:,}) to {r.iloc[-1,-1]:.1f}% (3 or more of each, n={n.iloc[-1,-1]:,}). The two clues add up, though the corner cell is small.", "2. What goes with a return")

# %% [markdown]
# ### 2.4 This stay: length, busyness
# **Guess:** longer stays and more diagnoses and medications mean a sicker patient, so more returns.

# %%
d = f.assign(los=f.time_in_hospital.clip(upper=12).astype(str).replace({"12": "12+"}), ndx=f.number_diagnoses.clip(lower=3, upper=9).astype(str).replace({"9": "9+", "3": "<=3"}),
             nmed=pd.qcut(f.num_medications, 6, duplicates="drop").astype(str), nlab=pd.qcut(f.num_lab_procedures, 6, duplicates="drop").astype(str))
tl = rate_by(d, "los", order=[str(i) for i in range(1, 12)] + ["12+"]); tdx = rate_by(d, "ndx", order=["<=3", "4", "5", "6", "7", "8", "9+"])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7), sharey=True); rate_bars(ax[0], tl, base, "days in hospital"); rate_bars(ax[1], tdx, base, "number of diagnoses recorded"); ax[1].set_ylabel("")
rep.fig(fig, "stay_length_diagnoses", f"Return rate by stay length goes from {100*tl.rate.iloc[0]:.1f}% (1 day) to {100*tl.rate.iloc[-1]:.1f}% (12+ days). By number of diagnoses it goes from {100*tdx.rate.iloc[0]:.1f}% (3 or fewer) to {100*tdx.rate.iloc[-1]:.1f}% (9 or more).", "2. What goes with a return")
verdict("longer stays mean more returns.", tl.rate.iloc[-3:].mean() > tl.rate.iloc[:3].mean() + .005, f"Stays of 10 days or more average {100*tl.rate.iloc[-3:].mean():.1f}% vs {100*tl.rate.iloc[:3].mean():.1f}% for 1 to 3 days.")

# %%
qm = d.assign(nmed=pd.qcut(f.num_medications, 6, duplicates="drop")); ql = d.assign(nlab=pd.qcut(f.num_lab_procedures, 6, duplicates="drop"))
tm = qm.groupby("nmed", observed=True).y.agg(["size", "sum"]).rename(columns={"size": "n", "sum": "k"}); tm["rate"] = tm.k / tm.n; tm["lo"], tm["hi"] = wilson(tm.k, tm.n); tm.index = [f"{int(i.left)+1}-{int(i.right)}" for i in tm.index]
tb = ql.groupby("nlab", observed=True).y.agg(["size", "sum"]).rename(columns={"size": "n", "sum": "k"}); tb["rate"] = tb.k / tb.n; tb["lo"], tb["hi"] = wilson(tb.k, tb.n); tb.index = [f"{int(i.left)+1}-{int(i.right)}" for i in tb.index]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7), sharey=True); rate_bars(ax[0], tm, base, "medications given (six equal-sized groups)"); rate_bars(ax[1], tb, base, "lab procedures (six equal-sized groups)"); ax[1].set_ylabel("")
rep.fig(fig, "meds_labs_rate", f"Return rate across six equal-sized groups of medications runs from {100*tm.rate.min():.1f}% to {100*tm.rate.max():.1f}% and across lab procedures from {100*tb.rate.min():.1f}% to {100*tb.rate.max():.1f}%. The spread across the six groups is {100*(tm.rate.max()-tm.rate.min()):.1f} points for medications and {100*(tb.rate.max()-tb.rate.min()):.1f} for labs, against {100*(ti.rate.max()-ti.rate.min()):.1f} for earlier inpatient stays.", "2. What goes with a return")

# %% [markdown]
# ### 2.5 Where the patient went next, and how they arrived
# **Guess:** patients sent to a nursing facility or another institution return more than patients who went home, since they are frailer and more often moved around.

# %%
t = rate_by(f, "disp_group").sort_values("rate", ascending=False)
fig, ax = plt.subplots(figsize=(9, 3.6)); rate_bars(ax, t, base, "discharged to", horizontal=True)
rep.fig(fig, "discharge_destination_rate", f"Return rate by where the patient went: {t.index[0]} {100*t.rate.iloc[0]:.1f}% at the top, {t.index[-1]} {100*t.rate.iloc[-1]:.1f}% at the bottom. Home is {100*t.rate['Home']:.1f}% (n={t.n['Home']:,}).", "2. What goes with a return")
inst = f[f.disp_group.isin(["Nursing, rehab or long-term care", "Other hospital or institution"])].y.mean(); home = f[f.disp_group == "Home"].y.mean()
verdict("patients sent to a facility return more than those who went home.", inst > home + .005, f"{100*inst:.1f}% for facility groups vs {100*home:.1f}% for home.")

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
ta = rate_by(f, "type_group").sort_values("rate", ascending=False); ts = rate_by(f, "source_group").sort_values("rate", ascending=False)
rate_bars(ax[0], ta, base, "admission type"); rate_bars(ax[1], ts, base, "how the patient arrived"); ax[1].set_ylabel(""); plt.setp(ax[0].get_xticklabels(), rotation=15); plt.setp(ax[1].get_xticklabels(), rotation=15, ha="right")
rep.fig(fig, "admission_type_source", f"By admission type the rate is {100*ta.rate.iloc[0]:.1f}% for {ta.index[0]} and {100*ta.rate.iloc[-1]:.1f}% for {ta.index[-1]}. By arrival route it is {100*ts.rate.iloc[0]:.1f}% for '{ts.index[0]}' and {100*ts.rate.iloc[-1]:.1f}% for '{ts.index[-1]}'. The biggest gap between groups is {100*max(ta.rate.max()-ta.rate.min(), ts.rate.max()-ts.rate.min()):.1f} points, against {100*(ti.rate.max()-ti.rate.min()):.1f} for earlier inpatient stays.", "2. What goes with a return")

# %% [markdown]
# ### 2.6 Diabetes care on this stay
# **Guess:** a changed medication or an unmanaged blood sugar level goes with more returns. **Why:** the original paper asked whether the HbA1c blood-sugar test (A1c) during the stay changes the outcome, and I check the raw pattern.

# %%
d = f.assign(a1c=f.A1Cresult.replace({"None": "not tested", "Norm": "normal", ">7": "above 7", ">8": "above 8"}), care=np.where(f.diabetesMed == "No", "no diabetes drug", np.where(f.change == "Ch", "drug changed", "drug unchanged")))
ta = rate_by(d, "a1c", order=["not tested", "normal", "above 7", "above 8"]); tc = rate_by(d, "care", order=["no diabetes drug", "drug unchanged", "drug changed"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True); rate_bars(ax[0], ta, base, "A1c blood-sugar test result"); rate_bars(ax[1], tc, base, "diabetes drugs during the stay"); ax[1].set_ylabel("")
rep.fig(fig, "a1c_and_med_change", f"A1c result: not tested {100*ta.rate['not tested']:.1f}% (n={ta.n['not tested']:,}), normal {100*ta.rate['normal']:.1f}%, above 7 {100*ta.rate['above 7']:.1f}%, above 8 {100*ta.rate['above 8']:.1f}%. Drug changed {100*tc.rate['drug changed']:.1f}% vs unchanged {100*tc.rate['drug unchanged']:.1f}% vs no diabetes drug {100*tc.rate['no diabetes drug']:.1f}%.", "2. What goes with a return")
verdict("changing the diabetes drugs during the stay goes with more returns.", tc.rate["drug changed"] > tc.rate["drug unchanged"] + .003, f"Changed {100*tc.rate['drug changed']:.1f}% vs unchanged {100*tc.rate['drug unchanged']:.1f}%. " + ("Doctors change drugs for sicker patients, so this shows who is sick and says nothing about whether a change causes returns." if tc.rate["drug changed"] > tc.rate["drug unchanged"] + .003 else "The two groups are level, so the raw table shows no link."))

# %%
dr = f.assign(n_on=f.n_drugs_on.clip(upper=5).astype(str).replace({"5": "5+"})); tn = rate_by(dr, "n_on", order=["0", "1", "2", "3", "4", "5+"])
fig, ax = plt.subplots(figsize=(6.5, 3.6)); rate_bars(ax, tn, base, "number of diabetes drugs given")
rep.fig(fig, "n_drugs_rate", f"Return rate by how many of the 23 diabetes drugs were given: {100*tn.rate.iloc[0]:.1f}% with none, {100*tn.rate.iloc[-1]:.1f}% with 5 or more (only {tn.n.iloc[-1]:,} stays, so its whisker is very wide). Most patients get {int(f.n_drugs_on.mode()[0])} (the most common count).", "2. What goes with a return")

# %% [markdown]
# ### 2.7 Who is the patient: gender, race, specialty
# **Why:** these are the groups part 3 checks for fairness. If the raw rates already differ here, a model that learned the pattern could treat groups differently, so I want to see it first.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True); tg = rate_by(f, "gender"); tr = rate_by(f, "race").sort_values("rate", ascending=False)
rate_bars(ax[0], tg, base, "gender"); rate_bars(ax[1], tr, base, "race (as recorded)"); ax[1].set_ylabel(""); plt.setp(ax[1].get_xticklabels(), rotation=25, ha="right")
rep.fig(fig, "gender_race_rate", f"Return rate by gender: {100*tg.rate.iloc[0]:.1f}% ({tg.index[0]}) vs {100*tg.rate.iloc[1]:.1f}% ({tg.index[1]}). By race it runs from {100*tr.rate.iloc[-1]:.1f}% ({tr.index[-1]}, n={tr.n.iloc[-1]:,}) to {100*tr.rate.iloc[0]:.1f}% ({tr.index[0]}, n={tr.n.iloc[0]:,}); the smaller groups have wide whiskers.", "2. What goes with a return")

# %%
t = rate_by(f.assign(sp=f.medical_specialty), "sp", min_n=300).sort_values("rate", ascending=False).head(14)
fig, ax = plt.subplots(figsize=(9, 5)); rate_bars(ax, t, base, "admitting specialty (14 largest groups with 300+ stays)", horizontal=True)
rep.fig(fig, "specialty_rate", f"Among specialties with 300 or more stays, the rate runs from {100*t.rate.iloc[-1]:.1f}% ({t.index[-1]}) to {100*t.rate.iloc[0]:.1f}% ({t.index[0]}). The 'Missing' group ({100*t.rate.get('Missing', np.nan):.1f}%) is the largest at n={t.n.get('Missing', 0):,}.", "2. What goes with a return")

# %% [markdown]
# ## 3. Putting the clues side by side

# %% [markdown]
# ### 3.1 Do the number columns move together?
# **Why:** if two columns say the same thing, a model can use either, and importance charts later get shared between them. The last row is the target.

# %%
cols = ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "n_drugs_on", "n_drugs_changed", "y"]
cm = f[cols].corr(method="spearman").mask(np.eye(len(cols), dtype=bool))
fig, ax = plt.subplots(figsize=(8.5, 7)); sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-.7, vmax=.7, ax=ax, annot_kws={"fontsize": 7}); 
pair = cm.drop(columns="y").drop(index="y").abs().stack().sort_values(ascending=False); a1, a2 = pair.index[0]
rep.fig(fig, "correlation_heatmap", f"The strongest pair is {a1} with {a2} (rank correlation {cm.loc[a1,a2]:+.2f}). The target's strongest partner is {cm.y.drop('y').abs().idxmax()} at {cm.y.drop('y')[cm.y.drop('y').abs().idxmax()]:+.2f}, which is {'small' if cm.y.drop('y').abs().max() < .2 else 'moderate'} (1.0 would be a perfect match).", "3. Putting it together")
rep.result("strongest single-column rank correlation with target", float(cm.y.drop("y").abs().max()))

# %% [markdown]
# ### 3.2 Which columns share the most information with the target?
# **Why:** mutual information measures how much knowing a column shrinks the uncertainty about the answer, and it also catches curved or grouped patterns that correlation misses. Number columns are cut into 8 equal-sized bins first. Units are thousandths of a nat (a unit of information).

# %%
from features import make_X
X = make_X(f); mi = {}
for c in X.columns:
    s = X[c]
    if str(s.dtype) == "category": z = s.cat.codes
    else: z = pd.qcut(s, 8, labels=False, duplicates="drop") if s.nunique() > 8 else s
    mi[c] = 1000 * mutual_info_score(z, f.y)
mi = pd.Series(mi).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 7)); mi.head(22)[::-1].plot.barh(ax=ax, color=C1); ax.set_xlabel("mutual information with the target (thousandths of a nat)")
rep.fig(fig, "mutual_information", f"Top columns by shared information: {', '.join(mi.index[:4])}. The top one holds {mi.iloc[0]:.1f} units and the 10th holds {mi.iloc[9]:.1f}. For scale, the target's own uncertainty is {1000*mutual_info_score(f.y, f.y):.0f} units, so even the top column explains {100*mi.iloc[0]/(1000*mutual_info_score(f.y, f.y)):.1f}% of it.", "3. Putting it together")
rep.result("top column by mutual information", mi.index[0])

# %% [markdown]
# ### 3.3 Which clues survive when the others are held fixed?
# **Why:** raw bars mix effects. Sicker patients are older, stay longer, take more drugs, and so on. A logistic regression with all the clues at once gives each one an **odds ratio** (the factor by which the odds of a return are multiplied, 1.0 meaning no effect). Number columns are scaled so that 1 means "one standard step up", which makes the bars comparable. Standard errors allow for the same patient appearing several times (clustered by patient), otherwise the ranges would look too tight.

# %%
d = f.copy()
for c in ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]: d[c] = (d[c] - d[c].mean()) / d[c].std()
d["a1c"] = d.A1Cresult.replace({">7": "gt7", ">8": "gt8"}); d["disp"] = d.disp_group.str.replace(r"\W+", "_", regex=True)
d["dx1"] = d.dx1_group.str.replace(r"\W+", "_", regex=True); d["sex"] = d.gender; d["rc"] = d.race
fm = ("y ~ age_mid + time_in_hospital + num_lab_procedures + num_procedures + num_medications + number_outpatient + number_emergency + number_inpatient + number_diagnoses"
      " + C(sex) + C(rc, Treatment('Caucasian')) + C(disp, Treatment('Home')) + C(dx1, Treatment('Circulatory')) + C(a1c, Treatment('None')) + med_change + on_diabetes_med")
with stage("logit", 300): m = smf.logit(fm, d).fit(cov_type="cluster", cov_kwds={"groups": d.patient_nbr}, disp=0, maxiter=100)
ci = np.exp(m.conf_int()); orr = pd.DataFrame({"OR": np.exp(m.params), "lo": ci[0], "hi": ci[1], "p": m.pvalues}).drop("Intercept")
orr.index = [i.replace("C(rc, Treatment('Caucasian'))[T.", "race: ").replace("C(disp, Treatment('Home'))[T.", "to: ").replace("C(dx1, Treatment('Circulatory'))[T.", "dx: ").replace("C(a1c, Treatment('None'))[T.", "A1c: ").replace("C(sex)[T.", "gender: ").rstrip("]") for i in orr.index]
orr = orr.sort_values("OR")
fig, ax = plt.subplots(figsize=(8.5, 9)); y = np.arange(len(orr)); ax.errorbar(orr.OR, y, xerr=[orr.OR - orr.lo, orr.hi - orr.OR], fmt="o", color=C1, ecolor=C2, capsize=2, ms=4)
ax.axvline(1, c="k", ls="--", lw=1); ax.set_yticks(y); ax.set_yticklabels(orr.index, fontsize=8); ax.set_xscale("log"); ax.set_xticks([.25, .5, 1, 2, 4]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"]); ax.minorticks_off(); ax.set_xlabel("adjusted odds ratio (log scale, 95% range)")
sigs = orr[(orr.lo > 1) | (orr.hi < 1)]; top = orr.loc[orr.OR.sub(1).abs().sort_values(ascending=False).index[:1]]
rep.fig(fig, "adjusted_odds_ratios", f"After holding the others fixed, {len(sigs)} of {len(orr)} terms have a 95% range that excludes 1. The largest point estimate is '{top.index[0]}' at {top.OR.iloc[0]:.2f}{' (its range is very wide and includes 1)' if (top.lo.iloc[0] < 1 < top.hi.iloc[0]) else ''}; the largest effect with a range clear of 1 is '{sigs.OR.sub(1).abs().idxmax()}' at {sigs.OR[sigs.OR.sub(1).abs().idxmax()]:.2f}. One standard step more earlier inpatient stays multiplies the odds by {orr.OR['number_inpatient']:.2f} (range {orr.lo['number_inpatient']:.2f} to {orr.hi['number_inpatient']:.2f}).", "3. Putting it together")
rep.result("adjusted odds ratio, +1 SD earlier inpatient stays", float(orr.OR["number_inpatient"]))
verdict("earlier inpatient stays stay important after adjusting for everything else.", orr.lo["number_inpatient"] > 1, f"Odds ratio {orr.OR['number_inpatient']:.2f} with the whole range above 1.")

# %% [markdown]
# ### 3.4 A one-line rule, as a yardstick for the models
# **Why:** a model should beat something simple. The rule "flag any patient with an inpatient stay in the last year" needs no training. Part 2 compares the models to it.

# %%
rule = (f.number_inpatient >= 1); prec = f.y[rule].mean(); rec = f.y[rule].sum() / f.y.sum(); share = rule.mean()
fig, ax = plt.subplots(figsize=(7, 3.8)); bars = [100 * share, 100 * prec, 100 * rec, 100 * base]
ax.bar(["share of stays\nflagged", "precision\n(flagged who\nreturn)", "recall\n(returners\nflagged)", "overall rate"], bars, color=[C2, RED, C1, "gray"]); ax.set_ylabel("%")
for i, v in enumerate(bars): ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom")
rep.fig(fig, "one_line_rule", f"The rule 'any inpatient stay last year' flags {100*share:.1f}% of stays, {100*prec:.1f}% of them return (the overall rate is {100*base:.1f}%, so {prec/base:.1f} times as many) and it catches {100*rec:.1f}% of all returners.", "3. Putting it together")
rep.result("one-line rule precision (%)", 100 * prec); rep.result("one-line rule recall (%)", 100 * rec)

# %% [markdown]
# ## 4. What part 2 takes from here
# * The clean table, target `<30`, and the rule of keeping whole patients on one side of every split.
# * Earlier inpatient stays are the strongest clue; the rest are weak, so expect modest scores and a small gain over the one-line rule.
# * Missing specialty and payer stay as their own categories (the missing-value check in 1.4 gives the evidence).
# * Medication change is one clue among many; it shows who is sick and says nothing about cause.

# %%
print("figures so far:", rep.count()); rep.res_f.exists() and print(len(rep.res), "results saved")
