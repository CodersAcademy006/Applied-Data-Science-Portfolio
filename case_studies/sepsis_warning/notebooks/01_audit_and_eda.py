# %% [markdown]
# # Sepsis early warning, part 1: audit and first look (hospital A development patients only)
#
# Hospital A is split by patient: about 80% for development and 20% sealed as an exam. Hospital B is sealed too.
# A patient is always fully on one side, because hours of one patient look alike and would leak otherwise.

# %%
import sys, pathlib
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path.insert(0, str(PROJ / "src"))
from nbutil import *
import pandas as pd
import sepsis as S

d = S.raw()
p = S.patients(d)
dev = p[p.split == "A dev"]
x_all = d[d.Patient_ID.isin(dev.index)]
SEC = "1. Audit and clean"

# %% [markdown]
# ## 1. Audit
# Repeated rows, gaps in the hour counter, and values a living person cannot have.

# %%
dups = int(x_all.duplicated(["Patient_ID", "ICULOS"]).sum())
jumps = int((x_all.groupby("Patient_ID").ICULOS.diff().dropna() != 1).sum())
limits = {"HR": (20, 260), "O2Sat": (40, 100), "Temp": (30, 43), "SBP": (40, 280), "MAP": (20, 250), "DBP": (15, 200), "Resp": (4, 70), "FiO2": (0.2, 1), "pH": (6.6, 7.8)}
bad = pd.Series({c: int(((x_all[c] < lo) | (x_all[c] > hi)).sum()) for c, (lo, hi) in limits.items()}).sort_values()
rep.result("repeated patient hours", dups); rep.result("jumps in the hour counter", jumps); rep.result("impossible values", int(bad.sum()))
fig, ax = panel(7, 3.4)
ax.barh(bad.index, bad.values, color=RED); ax.set_xlabel("values outside a generous human range (development hours)")
for i, v in enumerate(bad.values): ax.text(v, i, f" {v:,}", va="center", fontsize=8)
ax.margins(x=.12)
rep.fig(fig, "impossible_values", f"{int(bad.sum()):,} values fall outside generous limits, most in {bad.index[-1]} ({bad.iloc[-1]:,}). There are {dups} repeated patient hours and {jumps} jumps in the hour counter. I keep the values: trees handle odd numbers and a ward system would see them too.", SEC)

# %% [markdown]
# ## 2. Patients whose onset cannot be trusted
# If the label is already on in a patient's first row, sepsis began before or right at arrival. There is nothing to warn about
# and no honest onset hour, so those patients leave the study. For everyone else, hours from onset onwards are dropped:
# an alarm after onset is no warning. That also removes the odd fact that sepsis records stop a few hours after onset.

# %%
n_sep = int(dev.sepsis.sum()); n_early = int(dev.early.sum())
rep.result("dev patients", int((~dev.early).sum())); rep.result("dev sepsis patients used", n_sep - n_early); rep.result("dev early label patients dropped", n_early)
fig, ax = panel(6, 3)
vals = [len(dev) - n_sep, n_sep - n_early, n_early]
ax.bar(["no sepsis", "sepsis with\na clear onset", "label on from\nthe first row"], vals, color=[BLUE, RED, GREY])
for i, v in enumerate(vals): ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set_ylabel("development patients"); ax.margins(y=.15)
rep.fig(fig, "who_stays", f"{n_early} of {n_sep} development patients with sepsis ({n_early / n_sep:.0%}) arrive with the label already on and are dropped; {n_sep - n_early} remain.", SEC)

sick = dev[(dev.sepsis == 1) & ~dev.early]
fig, ax = panel()
ax.hist(sick.onset.clip(upper=200), bins=np.arange(0, 205, 6), color=RED); ax.set_xlabel("onset hour in ICU (capped at 200)"); ax.set_ylabel("patients")
rep.fig(fig, "onset_hour", f"Median onset is ICU hour {sick.onset.median():.0f}. {(sick.onset <= 12).mean():.0%} of onsets fall within the first 12 hours, where little history exists.", SEC)

# %% [markdown]
# ## 3. Guesses, written before looking
# 1. **The clock carries information.** The chance that onset happens in the next hour changes a lot with hours spent in the ICU.
# 2. **Staff order more before onset.** In the 12 hours before onset, patients who become septic get more lab results than others at the same ICU hour.
# 3. **Vitals drift up.** Heart rate and breathing rate are higher in the last 6 hours before onset than the same patient's values 13 to 24 hours before.
# 4. **Ordering a test is itself a signal.** Patients with a lactate test in their first 12 hours turn septic more often than patients without one.

# %%
SEC = "2. Guesses and what turned out"
horizon_h = np.arange(1, 121)
end = np.where(sick.onset.reindex(dev.index).notna(), sick.onset.reindex(dev.index), dev.hours + dev.first_icu)[~dev.early.values]
onsets = sick.onset.values
at_risk = np.array([(end >= h).sum() for h in horizon_h])
haz = np.array([(onsets == h).sum() for h in horizon_h]) / at_risk
smooth = pd.Series(haz).rolling(6, center=True, min_periods=1).mean()
fig, ax = panel()
ax.plot(horizon_h, smooth * 1000, color=RED); ax.set_xlabel("hour in ICU"); ax.set_ylabel("onsets per 1,000 patients still at risk")
lo, hi = float(smooth.iloc[12:120].min()), float(smooth.iloc[12:120].max())
rep.fig(fig, "hazard_by_hour", f"The hourly chance of onset (6 hour average) runs from {lo*1000:.1f} to {hi*1000:.1f} per 1,000 between hour 13 and 120, so time in the ICU alone says something about risk.", SEC)
verdict("1", "the clock carries information", hi > 2 * lo, f"Between ICU hour 13 and 120 the hourly onset risk varies by a factor of {hi / max(lo, 1e-9):.1f}.")

# %%
dv = x_all[~x_all.Patient_ID.isin(dev.index[dev.early])].copy()
dv["onset"] = dev.onset.reindex(dv.Patient_ID).to_numpy()
dv["labs"] = dv[S.LABS].notna().sum(axis=1)
# patients without sepsis get a pretend onset drawn from the real onset hours, so both groups sit at the same point of a stay
rng = np.random.default_rng(S.SEED)
fake = pd.Series(rng.choice(sick.onset.values, len(dev)), index=dev.index)
dv["ref"] = dv.onset.fillna(pd.Series(fake.reindex(dv.Patient_ID).to_numpy(), index=dv.index))
dv["rel"] = dv.ICULOS - dv.ref
dv["group"] = np.where(dv.onset.notna(), "sepsis", "no sepsis")
w = dv[(dv.rel >= -48) & (dv.rel < 0)]
def aligned(col, name, label, how="mean", sec=SEC):
    g = w.groupby(["group", "rel"])[col].agg(how).unstack(0)
    fig, ax = panel()
    for c, col_ in [("sepsis", RED), ("no sepsis", BLUE)]:
        ax.plot(g.index, g[c], color=col_, label=c)
    ax.axvline(-6, color=GREY, ls=":"); ax.set_xlabel("hours before onset (pretend onset for patients without sepsis)"); ax.set_ylabel(label); ax.legend()
    late, early_ = g.loc[-6:-1].mean(), g.loc[-48:-25].mean()
    rep.fig(fig, name, f"In the last 6 hours, {label} averages {late['sepsis']:.2f} for sepsis and {late['no sepsis']:.2f} for others; 25 to 48 hours earlier it was {early_['sepsis']:.2f} and {early_['no sepsis']:.2f}.", sec)
    return g

g_lab = aligned("labs", "labs_before_onset", "lab results per hour")
dv["any_lab"] = (dv.labs > 0).astype(float); w = dv[(dv.rel >= -48) & (dv.rel < 0)]
aligned("any_lab", "draws_before_onset", "share of hours with any lab result")
r12 = w[w.rel >= -12].groupby("group").labs.mean()
rep.result("labs per hour, last 12h, sepsis", float(r12["sepsis"])); rep.result("labs per hour, last 12h, others", float(r12["no sepsis"]))
verdict("2", "staff order more before onset", r12["sepsis"] > 1.1 * r12["no sepsis"], f"In the 12 hours before onset sepsis patients get {r12['sepsis']:.2f} lab results per hour against {r12['no sepsis']:.2f} for others at the same ICU hour.")

# %% [markdown]
# Which tests are ordered more? Share of patients with at least one result in the 12 hours before (pretend) onset.

# %%
last12 = w[w.rel >= -12]
got = last12.groupby(["group", "Patient_ID"])[S.LABS].count().gt(0).groupby(level=0).mean().T
got["ratio"] = got["sepsis"] / got["no sepsis"].clip(lower=1e-3)
got = got.sort_values("sepsis").tail(14)
fig, ax = panel(7.5, 4.8)
yy = np.arange(len(got))
ax.barh(yy - .2, got["no sepsis"] * 100, .4, color=BLUE, label="no sepsis"); ax.barh(yy + .2, got["sepsis"] * 100, .4, color=RED, label="sepsis")
ax.set_yticks(yy, got.index); ax.set_xlabel("percent of patients tested in the 12 hours before onset"); ax.legend()
top = got.ratio.idxmax()
rep.fig(fig, "tests_before_onset", f"Among the 14 most common tests, {top} shows the biggest gap: {got.loc[top, 'sepsis']:.0%} of sepsis patients tested against {got.loc[top, 'no sepsis']:.0%} of others.", SEC)

# %%
for c in ["HR", "Resp", "Temp", "MAP"]:
    aligned(c, f"{c.lower()}_before_onset", f"mean {c}", sec="3. Body signals before onset")
aligned("Lactate", "lactate_before_onset", "mean Lactate where measured", sec="3. Body signals before onset")

# %%
s = dv[dv.group == "sepsis"]
diff = {}
for c in ["HR", "Resp"]:
    a = s[(s.rel >= -6) & (s.rel < 0)].groupby("Patient_ID")[c].mean()
    b = s[(s.rel >= -24) & (s.rel < -12)].groupby("Patient_ID")[c].mean()
    diff[c] = (a - b).dropna()
for c, v in diff.items():
    fig, ax = panel(6.5, 3)
    ax.hist(v.clip(-30, 30), bins=40, color=BLUE); ax.axvline(0, color="black", lw=1); ax.axvline(v.median(), color=RED)
    ax.set_xlabel(f"change in {c} inside one patient (last 6 hours minus 13 to 24 hours before)"); ax.set_ylabel("patients")
    rep.fig(fig, f"{c.lower()}_change", f"Median change in {c} is {v.median():+.1f}; it rose in {(v > 0).mean():.0%} of {len(v)} patients with enough history and fell or stayed in the rest.", "3. Body signals before onset")
verdict("3", "heart and breathing rate drift up before onset", all(v.median() > 0 and (v > 0).mean() > .55 for v in diff.values()),
        "; ".join(f"{c}: median change {v.median():+.1f}, up in {(v > 0).mean():.0%} of patients" for c, v in diff.items()) + ". RIGHT needs a positive median and more than 55% of patients rising in both.")

# %%
SEC = "2. Guesses and what turned out"
first12 = x_all[x_all.ICULOS <= 12]
has = first12.groupby("Patient_ID").Lactate.count() > 0
base = dev[~dev.early & dev.index.isin(has.index)]
rates = base.groupby(has.reindex(base.index).values).sepsis.agg(["mean", "size"])
fig, ax = panel(5.5, 3)
ax.bar(["no lactate test", "lactate tested"], rates["mean"] * 100, color=[BLUE, RED])
for i, (m, n) in enumerate(rates.values): ax.text(i, m * 100, f"{m:.1%}\nof {n:,.0f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("percent later septic"); ax.margins(y=.3)
rep.fig(fig, "lactate_order_signal", f"Patients with a lactate test in their first 12 hours turn septic in {rates['mean'][True]:.1%} of cases, against {rates['mean'][False]:.1%} without one. Only the fact of ordering is used here, the result is ignored.", SEC)
verdict("4", "ordering a lactate test is a signal on its own", rates["mean"][True] > 1.2 * rates["mean"][False], f"{rates['mean'][True]:.1%} against {rates['mean'][False]:.1%}.")

# %% [markdown]
# ## 4. More about measuring habits
# Measuring follows the clock of the ward: rounds, morning bloods, the first hours after arrival.

# %%
SEC = "4. Measuring habits"
g = dv[dv.ICULOS <= 96].groupby("ICULOS")[["labs"]].mean()
fig, ax = panel(); ax.plot(g.index, g.labs, color=GOLD); ax.set_xlabel("hour in ICU"); ax.set_ylabel("lab results per patient hour")
rep.fig(fig, "labs_by_stay_hour", f"Lab results peak at ICU hour {g.labs.idxmax():.0f} ({g.labs.max():.1f} per patient) and settle near {g.labs.loc[48:96].mean():.1f} between hours 48 and 96.", SEC)

unit = np.where(dv.Unit1 == 1, "medical ICU", np.where(dv.Unit2 == 1, "surgical ICU", "unit not recorded"))
u = dv.groupby(unit).labs.mean()
fig, ax = panel(6, 3); ax.bar(u.index, u.values, color=BLUE); ax.set_ylabel("lab results per patient hour")
rep.fig(fig, "labs_by_unit", "Ordering differs by unit: " + ", ".join(f"{k} {v:.2f}" for k, v in u.items()) + " lab results per patient hour.", SEC)

m = dv[S.VITALS + S.LABS].notna().astype(float)
keep = m.mean().sort_values(ascending=False).head(20).index
c = m[keep].corr()
fig, ax = panel(7, 6)
im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(20), keep, rotation=90); ax.set_yticks(range(20), keep); fig.colorbar(im, ax=ax, label="correlation of 'was it measured'")
off = c.where(~np.eye(20, dtype=bool)).stack()
rep.fig(fig, "ordered_together", f"Tests arrive in packs: '{off.idxmax()[0]}' and '{off.idxmax()[1]}' are measured in the same hours with correlation {off.max():.2f}.", SEC)

n_hours = dv.groupby("Patient_ID").Lactate.count()
fig, ax = panel(6.5, 3)
grp = dev.sepsis.reindex(n_hours.index)
vals = [float((n_hours[grp == k] > 0).mean()) for k in (0, 1)]
ax.bar(["no sepsis", "sepsis"], np.array(vals) * 100, color=[BLUE, RED]); ax.set_ylabel("percent with any lactate result")
rep.fig(fig, "lactate_ever", f"{vals[1]:.0%} of sepsis patients ever have a lactate result against {vals[0]:.0%} of others. A blank lactate column already tells a model something.", SEC)

# %% [markdown]
# ## What I take into notebook 02
# * The measuring pattern carries signal on its own, so I will model **values** and **ordering** apart.
# * Letting blanks stay blank inside a tree model keeps the ordering signal inside the "values". I will also build values with the
#   blanks filled by random real values, to strip most of it.
# * The clock needs its own baseline.
