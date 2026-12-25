# %% [markdown]
# # Mexico COVID-19, part 1: the door, the clock and the patterns
#
# **The job.** Measure the two filters from notebook 0 and then look at the usual risk patterns (age, sex, illnesses) with those filters in mind. I write every guess down **before testing it**; the verdict line is computed from the data, so a wrong guess shows as wrong.
#
# **Rule.** Only the development part is used here (symptoms started before 11 May 2020). The exam part was cut off in notebook 0 and stays sealed until notebook 3.
#
# **Two outcomes, side by side.**
# - **Naive death**: the file shows a death date. This is what most public notebooks call the label.
# - **14-day death**: died within 14 days of first symptoms. People whose row was written before day 14 and who had not died yet cannot be labelled (they may die later), so they get weight 0, and everyone else gets a weight that counts them for the missing people like them (inverse probability of censoring weighting, "IPCW"). In plain words: if only 1 in 4 similar people can still be followed to day 14, each one who can be followed counts four times. The weights come from a Kaplan-Meier curve of "row written" times, fitted separately for people sent home and people kept in hospital because their rows are written on different clocks.
#
# Plain-word glossary: **AUC** = chance that a randomly chosen person who died got a higher risk score than a randomly chosen person who did not (0.5 is a coin flip, 1 is perfect). **Range** = a 95% confidence band.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from reportkit import Report
from nbutil import SMOKE, paths, say, verdict, rate_ci, wrate, auc, Results
from data import load_raw, prepare, split, censor_curves, y14, time_folds, COMORB, COMORB_NAMES, H
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
plt.rcParams["figure.constrained_layout.use"] = True
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
dev, exam = split(prepare(load_raw())); dev = dev.reset_index(drop=True)
Gs = censor_curves(dev); dev["y"], dev["w"] = y14(dev, Gs)
dev["wk"] = dev.onset.dt.to_period("W").dt.start_time
AGEB = [-1, 17, 29, 39, 49, 59, 69, 79, 130]; AGEL = ["0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
dev["ageb"] = pd.cut(dev.EDAD, AGEB, labels=AGEL)
EP = [("to 31 Mar", "1900-01-01", "2020-03-31"), ("1-15 Apr", "2020-04-01", "2020-04-15"), ("16-30 Apr", "2020-04-16", "2020-04-30"), ("1-10 May", "2020-05-01", "2020-05-10")]
dev["epoch"] = ""
for n, a, b in EP: dev.loc[(dev.onset >= a) & (dev.onset <= b), "epoch"] = n
weeks = dev.groupby("wk").size(); weeks = weeks[weeks >= 300].index; weeks = weeks[(weeks >= "2020-03-02")]
R["people used for 14-day label"] = int((dev.w > 0).sum()); R["naive death share (development)"] = float(dev.dead.mean())
R["14-day death share (weighted, development)"] = wrate(dev.y, dev.w)[0]
print("smoke run" if SMOKE else "full run", "| development", len(dev), "| labelled for 14 days", int((dev.w > 0).sum()), "| max weight", round(dev.w.max(), 2))

# %% [markdown]
# ## 1. My guesses, written before any test
# | # | Guess |
# |---|---|
# | H1 | The share of tested people who are positive rises from the first March week to the first May week (testing reached beyond the sickest). |
# | H2 | The naive death share falls from the end of March (symptoms started 23 Mar to 5 Apr) to early May (4 to 10 May). |
# | H3 | After correcting for the clock (14-day death, weighted), the fall over the same two windows is less than half of the naive fall. |
# | H4 | The hospital share among tested people falls from April to May as milder cases got tested. |
# | H5 | Sentinel clinics send a higher share of their tested people to hospital than other clinics. |
# | H6 | Among hospitalised people, the naive death share at 22 or more days of follow-up is at least 3 times the share at 0 to 2 days. |
# | H7 | Test-negative people still die: their 14-day death share is at least a quarter of the positives' share. |
# | H8 | Age is the strongest single column for 14-day death: its AUC beats every illness flag and pneumonia. |
# | H9 | Men have a higher 14-day death share than women in every age band from 40 up. |
# | H10 | Among hospitalised people, the ICU share is lower at 80 and over than at 50 to 69 (older patients are less often sent to intensive care). |

# %% [markdown]
# ## 2. The door, part 1: who gets tested, week by week (H1, H4, H5)
# **Why:** if the tested crowd changes, a "death rate among the tested" changes with it even if the virus did not. I follow the share positive, the hospital share and the sentinel share by week of first symptoms.

# %%
wk = dev.groupby("wk").agg(n=("y", "size"), pos=("positive", "mean"), hosp=("hospitalized", "mean"), sent=("sentinel", "mean"), age=("EDAD", "median")).loc[weeks]
fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(wk.index, wk.n, width=6, color="#dfe8ef"); ax.set_ylabel("people tested (bars)"); ax2 = ax.twinx(); ax2.plot(wk.index, wk.pos, "o-", color=RED); ax2.set_ylabel("share positive (line)"); ax2.set_ylim(0, .6); ax2.grid(False); ax.tick_params(axis="x", rotation=30)
h1 = bool(wk.pos.iloc[-1] > wk.pos.iloc[0]); R["share positive first week"] = float(wk.pos.iloc[0]); R["share positive last dev week"] = float(wk.pos.iloc[-1])
rep.fig(fig, "positive_share_by_week", f"The share positive goes from {wk.pos.iloc[0]:.0%} in the week of {wk.index[0]:%d %b} to {wk.pos.iloc[-1]:.0%} in the week of {wk.index[-1]:%d %b} (highest: {wk.pos.max():.0%}), while the number tested grows {wk.n.iloc[-1]/wk.n.iloc[0]:.0f} times.", "1. The door")
verdict("Share positive rises from the first March week to the first May week.", h1, f"{wk.pos.iloc[0]:.1%} then, {wk.pos.iloc[-1]:.1%} now.")
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, c, t, col in zip(axs, ["hosp", "sent", "age"], ["share kept in hospital", "share from sentinel clinics", "median age"], [RED, BLUE, GREEN]):
    ax.plot(wk.index, wk[c], "o-", color=col); ax.set_ylabel(t); ax.tick_params(axis="x", rotation=40, labelsize=8)
a_ = wk.loc["2020-04-06":"2020-04-19", "hosp"].mean(); m_ = wk.loc["2020-05-04":, "hosp"].mean(); h4 = bool(m_ < a_)
R["hospital share 6-19 Apr"] = float(a_); R["hospital share from 4 May"] = float(m_)
rep.fig(fig, "door_mix_by_week", f"Hospital share was {a_:.0%} for 6 to 19 April and {m_:.0%} from 4 May. Sentinel share moved between {wk.sent.min():.0%} and {wk.sent.max():.0%}, median age between {wk.age.min():.0f} and {wk.age.max():.0f}.", "1. The door")
verdict("The hospital share among tested people falls from April to May.", h4, f"{a_:.1%} (6 to 19 April) against {m_:.1%} (4 to 10 May).")

# %%
g = dev.groupby("sentinel").agg(n=("y", "size"), hosp=("hospitalized", "mean"), pos=("positive", "mean"), dead=("dead", "mean"), age=("EDAD", "median"))
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, c, t in zip(axs, ["hosp", "pos", "dead"], ["share kept in hospital", "share positive", "naive death share"]):
    ax.bar(["other clinics", "sentinel"], [g.loc[0.0, c], g.loc[1.0, c]], color=[GREY, BLUE]); ax.set_ylabel(t)
h5 = bool(g.loc[1.0, "hosp"] > g.loc[0.0, "hosp"]); R["hospital share sentinel"] = float(g.loc[1.0, "hosp"]); R["hospital share other clinics"] = float(g.loc[0.0, "hosp"])
rep.fig(fig, "sentinel_vs_other", f"Sentinel clinics keep {g.loc[1.0,'hosp']:.0%} of their tested people in hospital against {g.loc[0.0,'hosp']:.0%} elsewhere, and {g.loc[1.0,'dead']:.1%} of them have a death date against {g.loc[0.0,'dead']:.1%}. Sentinel makes up {g.loc[1.0,'n']/g.n.sum():.0%} of the file.", "1. The door")
verdict("Sentinel clinics send a higher share of their tested people to hospital.", h5, f"{g.loc[1.0,'hosp']:.1%} against {g.loc[0.0,'hosp']:.1%}.")

# %% [markdown]
# ## 3. The door, part 2: admission by age and period
# **Why:** if the share of old people kept in hospital changes by period, the testing and admission rules changed, and a model of "risk among the tested" learns those rules too.

# %%
adm = dev.groupby(["epoch", "ageb"], observed=True).hospitalized.mean().unstack(0)[[e[0] for e in EP]]
fig, ax = plt.subplots(figsize=(8, 4)); 
for c, col in zip(adm.columns, [GREY, GOLD, GREEN, BLUE]): ax.plot(range(len(adm)), adm[c], "o-", label=c, color=col)
ax.set_xticks(range(len(adm))); ax.set_xticklabels(adm.index); ax.set_xlabel("age band"); ax.set_ylabel("share kept in hospital"); ax.legend(title="symptoms started")
d80 = adm.loc["80+"]; R["hospital share age 80+ first epoch"] = float(d80.iloc[0]); R["hospital share age 80+ last epoch"] = float(d80.iloc[-1])
rep.fig(fig, "admission_by_age_and_epoch", f"For people 80 and over the hospital share was {d80.iloc[0]:.0%} up to 31 March and {d80.iloc[-1]:.0%} in early May. For ages 18 to 29 it went from {adm.loc['18-29'].iloc[0]:.0%} to {adm.loc['18-29'].iloc[-1]:.0%}.", "1. The door")
pa = dev.groupby("ageb", observed=True).positive.mean()
fig, ax = plt.subplots(figsize=(7, 3.6)); 
for nm, sub, col in [("kept in hospital", dev[dev.hospitalized == 1], RED), ("sent home", dev[dev.hospitalized == 0], BLUE)]:
    s = sub.groupby("ageb", observed=True).positive.mean(); ax.plot(range(len(s)), s.values, "o-", color=col, label=nm)
ax.set_xticks(range(len(pa))); ax.set_xticklabels(AGEL); ax.set_ylabel("share positive"); ax.legend(); ax.set_xlabel("age band")
ph, pm = dev[dev.hospitalized == 1].positive.mean(), dev[dev.hospitalized == 0].positive.mean()
rep.fig(fig, "positive_by_age_and_stay", f"{ph:.0%} of people kept in hospital test positive against {pm:.0%} of people sent home. The test result and the stay are linked, so 'risk if positive' also contains 'who was sick enough to be admitted'.", "1. The door")
R["share positive in hospital"] = float(ph); R["share positive sent home"] = float(pm)

# %% [markdown]
# ## 4. The clock (H2, H3, H6)
# **Why:** the death date only exists if death came before the record day. I check how the naive death share depends on how many days passed between first symptoms and the record day, then redo the time trend with the 14-day outcome.

# %%
bands = [-1, 2, 4, 7, 10, 14, 21, 400]; bl = ["0-2", "3-4", "5-7", "8-10", "11-14", "15-21", "22+"]
dev["fub"] = pd.cut(dev.fu, bands, labels=bl)
fig, ax = plt.subplots(figsize=(8, 4)); out = {}
for nm, sub, col in [("everybody", dev, GREY), ("kept in hospital", dev[dev.hospitalized == 1], RED), ("sent home", dev[dev.hospitalized == 0], BLUE)]:
    k = sub.groupby("fub", observed=True).dead.agg(["sum", "size"]); p, lo, hi = rate_ci(k["sum"], k["size"]); out[nm] = p
    ax.errorbar(range(len(p)), p, yerr=[p - lo, hi - p], fmt="o-", color=col, capsize=3, label=nm)
ax.set_xticks(range(len(bl))); ax.set_xticklabels(bl); ax.set_xlabel("days between first symptoms and the record day"); ax.set_ylabel("naive death share"); ax.legend()
hq = out["kept in hospital"]; h6 = bool(hq[-1] >= 3 * hq[0]); R["hospital naive death share 0-2 days"] = float(hq[0]); R["hospital naive death share 22+ days"] = float(hq[-1])
rep.fig(fig, "death_share_by_follow_up", f"Among people kept in hospital the naive death share is {hq[0]:.1%} when the row was written within 2 days of onset and {hq[-1]:.1%} at 22 or more days ({hq[-1]/hq[0]:.1f} times). Rows written later simply had more time to show a death.", "2. The clock")
verdict("Among hospitalised people the naive death share at 22+ days is at least 3 times that at 0-2 days.", h6, f"{hq[-1]:.1%} against {hq[0]:.1%}, a factor of {hq[-1]/hq[0]:.1f}.")

# %%
fig, ax = plt.subplots(figsize=(8, 4)); km = {}
for nm, mask, col in [("kept in hospital, positive", (dev.hospitalized == 1) & (dev.positive == 1), RED), ("kept in hospital, negative", (dev.hospitalized == 1) & (dev.positive == 0), GOLD), ("sent home, positive", (dev.hospitalized == 0) & (dev.positive == 1), BLUE), ("sent home, negative", (dev.hospitalized == 0) & (dev.positive == 0), GREY)]:
    k = KaplanMeierFitter().fit(dev.t[mask], dev.dead[mask], label=nm); k.plot_cumulative_density(ax=ax, ci_show=False, color=col); km[nm] = float(k.cumulative_density_at_times(14).iloc[0])
ax.set_xlim(0, 40); ax.set_xlabel("days since first symptoms"); ax.set_ylabel("chance of having died by this day"); ax.legend(fontsize=8)
for k_, v_ in km.items(): R[f"Kaplan-Meier death by day 14, {k_}"] = v_
rep.fig(fig, "km_death_curves", f"Counting people who are still in view as 'at risk' (Kaplan-Meier), the chance of death by day 14 is {km['kept in hospital, positive']:.1%} for positive people kept in hospital, {km['kept in hospital, negative']:.1%} for negative people kept in hospital, {km['sent home, positive']:.2%} for positive people sent home and {km['sent home, negative']:.2%} for negative people sent home.", "2. The clock")
naive_h = dev[dev.hospitalized == 1].dead.mean(); R["hospital naive death share"] = float(naive_h)
say(f"For people kept in hospital the naive death share is {naive_h:.1%}; the Kaplan-Meier chance at day 14 is {km['kept in hospital, positive']:.1%} (positives) and {km['kept in hospital, negative']:.1%} (negatives), and the curves keep climbing past day 14. **Naive death share understates risk, and by a different amount for every group.**")

# %%
tw = dev.loc[dev.wk.isin(weeks)].groupby("wk")
nv = tw.dead.mean(); wt = tw.apply(lambda g: wrate(g.y, g.w)[0]); wl = tw.apply(lambda g: wrate(g.y, g.w)[1]); wh = tw.apply(lambda g: wrate(g.y, g.w)[2])
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(nv.index, nv, "o-", color=GREY, label="naive: has a death date"); ax.plot(wt.index, wt, "o-", color=RED, label="14-day death, weighted"); ax.fill_between(wt.index, wl, wh, color=RED, alpha=.15)
ax.set_ylabel("death share"); ax.legend(); ax.tick_params(axis="x", rotation=30)
mar = weeks[(weeks >= "2020-03-23") & (weeks <= "2020-03-30")]; fall_n = 1 - nv.iloc[-1] / nv.loc[mar].mean(); fall_w = 1 - wt.iloc[-1] / wt.loc[mar].mean()
h2 = bool(fall_n > 0); h3 = bool(fall_w < fall_n / 2)
pk_n, pk_w = nv.idxmax(), wt.idxmax(); pkfall_n = 1 - nv.iloc[-1] / nv.max(); pkfall_w = 1 - wt.iloc[-1] / wt.max()
R["naive death share peak week"] = str(pk_n.date()); R["14-day weighted peak week"] = str(pk_w.date()); R["naive fall peak to last week"] = float(pkfall_n); R["14-day weighted fall peak to last week"] = float(pkfall_w)
R["naive fall end March to early May"] = float(fall_n); R["14-day weighted fall end March to early May"] = float(fall_w)
rep.fig(fig, "death_trend_naive_vs_weighted", f"From the weeks of 23 and 30 March to the week of {weeks[-1]:%d %b}, the naive death share changes by {-fall_n:+.0%} while the 14-day weighted share changes by {-fall_w:+.0%}. Peak to last week: naive {-pkfall_n:+.0%} (peak week of {pk_n:%d %b}), weighted {-pkfall_w:+.0%} (peak week of {pk_w:%d %b}). Shaded: 95% range of the weighted line.", "2. The clock")
verdict("The naive death share falls from the end of March to early May.", h2, f"It changes by {-fall_n:+.0%}.")
verdict("After the clock fix the fall is less than half the naive fall.", h3, f"Naive change {-fall_n:+.0%}, weighted change {-fall_w:+.0%} (the verdict depends on the two windows chosen; the peak-to-last numbers in the caption of figure 17 give a second view)." + ("" if h3 else " Most of the naive fall survives the fix, so the clock explains only part of it."))

# %%
wgt = dev.w[dev.w > 0]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6)); axs[0].hist(wgt.clip(upper=8), bins=40, color=BLUE); axs[0].set_xlabel("weight of a labelled person (8 means 8 or more)"); axs[0].set_ylabel("people")
lab = dev.groupby("ageb", observed=True).apply(lambda g: (g.w > 0).mean()); axs[1].bar(range(len(lab)), lab.values, color=GREEN); axs[1].set_xticks(range(len(lab))); axs[1].set_xticklabels(AGEL, fontsize=8); axs[1].set_ylabel("share of people who can be labelled")
R["share labelled for 14-day"] = float((dev.w > 0).mean()); R["effective sample size of weights"] = float(wgt.sum() ** 2 / (wgt ** 2).sum())
rep.fig(fig, "weights_and_labelled_share", f"Only {(dev.w>0).mean():.0%} of development people can be labelled for the 14-day outcome. Their weights run from {wgt.min():.1f} to {wgt.max():.1f} (mean {wgt.mean():.1f}); the weighting behaves like {wgt.sum()**2/(wgt**2).sum():,.0f} fully independent people.", "2. The clock")

# %% [markdown]
# ## 5. A negative control: people who tested negative (H7)
# **Why:** a negative test means the person had symptoms and a negative result for this virus. If these people also die at a noticeable rate, a part of "risk of dying" in this file belongs to being sick, old and inside the health system, and only the rest belongs to COVID itself. The size of that first part tells how much of any model's score is general frailty.

# %%
rp = wrate(dev.y[dev.positive == 1], dev.w[dev.positive == 1]); rn = wrate(dev.y[dev.positive == 0], dev.w[dev.positive == 0])
fig, ax = plt.subplots(figsize=(8, 4)); ap, an_ = [], []
for a in AGEL:
    s = dev[dev.ageb == a]; ap.append(wrate(s.y[s.positive == 1], s.w[s.positive == 1])); an_.append(wrate(s.y[s.positive == 0], s.w[s.positive == 0]))
ap, an_ = np.array(ap), np.array(an_)
for arr, nm, col in [(ap, "tested positive", RED), (an_, "tested negative", BLUE)]:
    ax.errorbar(range(8), arr[:, 0], yerr=[arr[:, 0] - arr[:, 1], arr[:, 2] - arr[:, 0]], fmt="o-", color=col, capsize=3, label=nm)
ax.set_xticks(range(8)); ax.set_xticklabels(AGEL); ax.set_yscale("log"); ax.set_xlabel("age band"); ax.set_ylabel("14-day death share (log scale)"); ax.legend()
h7 = bool(rn[0] >= rp[0] / 4); R["14-day death share positives"] = rp[0]; R["14-day death share negatives"] = rn[0]
rep.fig(fig, "negative_control_by_age", f"Overall 14-day death share is {rp[0]:.1%} for positives and {rn[0]:.1%} for negatives. In the 80+ band the negatives' share is {an_[-1,0]:.1%} against {ap[-1,0]:.1%} for positives, so negatives reach {an_[-1,0]/ap[-1,0]:.0%} of the positives' share there.", "3. Negative control")
verdict("Test-negative people's 14-day death share is at least a quarter of the positives'.", h7, f"{rn[0]:.2%} against {rp[0]:.2%}, a ratio of {rn[0]/rp[0]:.2f}.")
ratio = an_[:, 0] / ap[:, 0]
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.bar(range(8), ratio, color=GOLD); ax.set_xticks(range(8)); ax.set_xticklabels(AGEL); ax.axhline(1, color=GREY, ls="--"); ax.set_ylabel("negatives' share / positives' share"); ax.set_xlabel("age band")
R["negative to positive ratio, age 80+"] = float(ratio[-1])
rep.fig(fig, "negative_to_positive_ratio", f"Negatives die at {ratio.min():.2f} to {ratio.max():.2f} times the positives' rate depending on age band (80 and over: {ratio[-1]:.2f}). A ratio near 1 means a positive result adds little over what the person already carries.", "3. Negative control")

# %% [markdown]
# ## 6. The usual patterns, one column at a time (H8, H9, H10)

# %%
def one_auc(c, sub=dev):
    s = sub[sub.w > 0]; v = s[c].fillna(s[c].median()); a = auc(s.y, v, s.w); return max(a, 1 - a)
cols = ["EDAD"] + COMORB + ["pneumonia", "hospitalized", "male", "positive", "sentinel", "admit_delay"]
names = {c: n for c, n in zip(COMORB, COMORB_NAMES)}; names.update({"EDAD": "age", "pneumonia": "pneumonia", "hospitalized": "kept in hospital", "male": "male", "positive": "test positive", "sentinel": "sentinel clinic", "admit_delay": "days to admission"})
au = pd.Series({names[c]: one_auc(c) for c in cols}).sort_values()
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(au.index, au.values - 0.5, left=0.5, color=[RED if i == "age" else BLUE for i in au.index]); ax.axvline(.5, color="k", lw=.8); ax.set_xlabel("AUC of the column alone for 14-day death (weighted)")
top = au.index[-1]; others = au.drop(["age", "kept in hospital", "test positive"], errors="ignore")
h8 = bool(au["age"] > au.drop("age").loc[[names[c] for c in COMORB] + ["pneumonia"]].max())
R["AUC age alone"] = float(au["age"]); R["AUC hospital alone"] = float(au["kept in hospital"]); R["AUC pneumonia alone"] = float(au["pneumonia"])
rep.fig(fig, "single_column_auc", f"Age alone scores {au['age']:.3f}, kept in hospital {au['kept in hospital']:.3f}, pneumonia {au['pneumonia']:.3f}; the best illness flag is {others.drop(['pneumonia','male','sentinel clinic','days to admission','test positive'],errors='ignore').idxmax()} at {others.drop(['pneumonia','male','sentinel clinic','days to admission','test positive'],errors='ignore').max():.3f}. Test positive alone: {au['test positive']:.3f}.", "4. Usual patterns")
verdict("Age is the strongest single column among age, illness flags and pneumonia.", h8, f"Age {au['age']:.3f} against the best illness flag or pneumonia {au.drop(['age','kept in hospital','male','test positive','sentinel clinic','days to admission']).max():.3f}.")

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
rr = []
for c, n in zip(COMORB, COMORB_NAMES):
    row = []
    for pos in (1, 0):
        s = dev[(dev.positive == pos) & (dev.w > 0)]; a = wrate(s.y[s[c] == 1], s.w[s[c] == 1])[0]; b = wrate(s.y[s[c] == 0], s.w[s[c] == 0])[0]; row.append(a / b)
    rr.append(row)
rr = pd.DataFrame(rr, index=COMORB_NAMES, columns=["positive", "negative"]).sort_values("positive")
x = np.arange(len(rr)); axs[0].barh(x - .2, rr.positive, .4, color=RED, label="tested positive"); axs[0].barh(x + .2, rr.negative, .4, color=BLUE, label="tested negative"); axs[0].set_yticks(x); axs[0].set_yticklabels(rr.index); axs[0].axvline(1, color="k", lw=.8); axs[0].set_xlabel("14-day death share, with illness / without"); axs[0].legend(fontsize=8)
R["raw risk ratio diabetes positives"] = float(rr.loc["diabetes", "positive"]); R["raw risk ratio diabetes negatives"] = float(rr.loc["diabetes", "negative"])
sx = dev.groupby(["ageb", "male"], observed=True).apply(lambda g: wrate(g.y, g.w)[0]).unstack()
axs[1].plot(range(8), sx[0.0], "o-", color=GOLD, label="women"); axs[1].plot(range(8), sx[1.0], "o-", color=BLUE, label="men"); axs[1].set_yscale("log"); axs[1].set_xticks(range(8)); axs[1].set_xticklabels(AGEL, fontsize=8); axs[1].set_xlabel("age band"); axs[1].set_ylabel("14-day death share (log scale)"); axs[1].legend()
up = [a for a in AGEL[3:]]; h9 = bool(all(sx.loc[a, 1.0] > sx.loc[a, 0.0] for a in up)); R["men to women ratio 60-69"] = float(sx.loc["60-69", 1.0] / sx.loc["60-69", 0.0])
rep.fig(fig, "illness_and_sex_risk", f"Raw risk ratios (not adjusted for age): kidney disease {rr.loc['chronic kidney','positive']:.1f} (positives) and {rr.loc['chronic kidney','negative']:.1f} (negatives); diabetes {rr.loc['diabetes','positive']:.1f} and {rr.loc['diabetes','negative']:.1f}. Right: men to women ratio at 60-69 is {sx.loc['60-69',1.0]/sx.loc['60-69',0.0]:.2f}.", "4. Usual patterns")
verdict("Men have a higher 14-day death share than women in every age band from 40 up.", h9, "Ratios men/women by band: " + ", ".join(f"{a} {sx.loc[a,1.0]/sx.loc[a,0.0]:.2f}" for a in up) + ".")

# %%
hs = dev[dev.hospitalized == 1].groupby("ageb", observed=True).agg(icu=("icu", "mean"), n=("icu", "count"), dead=("dead", "mean"), nn=("dead", "size"))
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(range(8), hs.icu, "o-", color=BLUE, label="share sent to ICU"); ax.plot(range(8), hs.dead, "o-", color=RED, label="naive death share"); ax.set_xticks(range(8)); ax.set_xticklabels(AGEL); ax.set_xlabel("age band"); ax.set_ylabel("share of people kept in hospital"); ax.legend()
mid = dev[(dev.hospitalized == 1) & dev.EDAD.between(50, 69)].icu.mean(); old = dev[(dev.hospitalized == 1) & (dev.EDAD >= 80)].icu.mean(); h10 = bool(old < mid)
R["ICU share hospital 50-69"] = float(mid); R["ICU share hospital 80+"] = float(old)
rep.fig(fig, "icu_and_death_by_age_in_hospital", f"Among people kept in hospital, {mid:.1%} aged 50 to 69 were sent to ICU and {old:.1%} aged 80 and over, while the naive death share rises from {hs.dead.iloc[4]:.1%} to {hs.dead.iloc[-1]:.1%}. Older patients die more and enter ICU less.", "4. Usual patterns")
verdict("ICU share is lower at 80 and over than at 50 to 69.", h10, f"{old:.1%} against {mid:.1%}. The ICU flag also depends on beds and choices, which is one reason ICU is not used as an input for death.")

# %% [markdown]
# ## 7. More about the door: states, institutions and delay to admission

# %%
sg = dev.groupby("state_name").agg(n=("y", "size"), pos=("positive", "mean"), hosp=("hospitalized", "mean"))
sg = sg[sg.n >= 1000]
fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(sg.hosp, sg.pos, s=sg.n / 150, color=BLUE, alpha=.7)
for nm, r_ in sg.nlargest(6, "n").iterrows(): ax.annotate(nm, (r_.hosp, r_.pos), fontsize=7)
ax.set_xlabel("share kept in hospital"); ax.set_ylabel("share positive")
cc = np.corrcoef(sg.hosp, sg.pos)[0, 1]; R["states plotted"] = len(sg); R["correlation state hospital share vs positive share"] = float(cc)
rep.fig(fig, "states_door_scatter", f"Across {len(sg)} states with 1,000+ rows, hospital share runs from {sg.hosp.min():.0%} to {sg.hosp.max():.0%} and positive share from {sg.pos.min():.0%} to {sg.pos.max():.0%}; correlation between the two is {cc:.2f}. Bubble size is people tested.", "5. More door")
sc = dev.groupby("sector").agg(n=("y", "size"), pos=("positive", "mean"), hosp=("hospitalized", "mean"), dead=("dead", "mean")); sc = sc[sc.n >= 1500].sort_values("n", ascending=False)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, c, t in zip(axs, ["pos", "hosp", "dead"], ["share positive", "share kept in hospital", "naive death share"]):
    ax.bar(sc.index.astype(int).astype(str), sc[c], color=BLUE); ax.set_xlabel("institution sector code"); ax.set_ylabel(t)
R["sectors plotted"] = len(sc)
rep.fig(fig, "sector_door", f"The {len(sc)} biggest institution types differ a lot: share kept in hospital from {sc.hosp.min():.0%} to {sc.hosp.max():.0%}, naive death share from {sc.dead.min():.1%} to {sc.dead.max():.1%}. Sector 12 (the biggest, {sc.n.iloc[0]/len(dev):.0%} of rows) has {sc.loc[12.0,'hosp']:.0%} in hospital." if 12.0 in sc.index else "sector chart", "5. More door")
ad = dev[dev.w > 0].groupby(pd.cut(dev.admit_delay, [-1, 0, 1, 2, 4, 7, 30]), observed=True).apply(lambda g: wrate(g.y, g.w))
ad = pd.DataFrame(ad.tolist(), index=["0", "1", "2", "3-4", "5-7", "8+"], columns=["p", "lo", "hi"])
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.errorbar(range(len(ad)), ad.p, yerr=[ad.p - ad.lo, ad.hi - ad.p], fmt="o-", color=RED, capsize=3); ax.set_xticks(range(len(ad))); ax.set_xticklabels(ad.index); ax.set_xlabel("days from first symptoms to the clinic"); ax.set_ylabel("14-day death share")
R["14-day death share clinic after 8+ days"] = float(ad.p.iloc[-1]); R["14-day death share clinic same day"] = float(ad.p.iloc[0])
rep.fig(fig, "death_by_delay_to_clinic", f"People who reach a clinic on the day symptoms start have a 14-day death share of {ad.p.iloc[0]:.1%}; those who arrive after 8 or more days have {ad.p.iloc[-1]:.1%}. A late arrival can mean a sicker person, or a different kind of clinic.", "5. More door")

# %%
lg = dev.groupby("positive").fu.describe()[["25%", "50%", "75%"]]
fig, ax = plt.subplots(figsize=(7, 3.6)); 
for pos, col, nm in [(1.0, RED, "positive"), (0.0, BLUE, "negative")]:
    s = dev[dev.positive == pos].fu.clip(upper=30); ax.hist(s, bins=31, alpha=.55, color=col, label=nm, density=True)
ax.set_xlabel("days from first symptoms to the record day (30 = 30 or more)"); ax.set_ylabel("share of people"); ax.legend()
R["median follow-up positives"] = float(lg.loc[1.0, "50%"]); R["median follow-up negatives"] = float(lg.loc[0.0, "50%"])
rep.fig(fig, "record_lag_by_result", f"Positive people have a median of {lg.loc[1.0,'50%']:.0f} days between onset and record day, negatives {lg.loc[0.0,'50%']:.0f}. Different result groups sit on different clocks, so comparing their naive death shares mixes two effects.", "5. More door")
say("**Reading the patterns.** The usual strongest columns (age, kidney disease, diabetes, pneumonia, hospital stay) hold up, but 1) their strength is nearly as large among negatives, and 2) every death share here depends on who was tested and when the row was written. Notebook 2 builds models that keep both filters in view.")
