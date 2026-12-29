# %% [markdown]
# # Sepsis early warning, part 0: what is in these files?
#
# Sepsis is the body's runaway reaction to an infection. It can kill within hours, and treatment works better the earlier it starts.
# This study asks one question: **if a ward will put up with a fixed number of false alarms per bed per day, how many hours of warning can it buy?**
#
# The data is the public training set of the PhysioNet / Computing in Cardiology Challenge 2019 (CC BY 4.0).
# It holds one row per patient per hour in intensive care (ICU), from two hospitals, called A and B here.
# Each row has vital signs (heart rate and so on), blood test results, a few facts about the person, and a label.
#
# The label is defined from what doctors did: the onset time of sepsis comes from when they **suspected infection**
# (ordered blood cultures and antibiotics) together with signs of organ damage. It switches on 6 hours **before** onset.
# Keep that in mind: the things doctors order are part of how the label was made.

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
SEC = "0. What we have"

# %%
print(d.shape)
d[d.Patient_ID == d.Patient_ID.iloc[0]].head(8).T

# %% [markdown]
# Lots of blanks. A blank means nobody measured that thing in that hour. That fact will matter a lot.
#
# ## 1. The two hospitals
# Patients and hours per hospital, and how many patients get sepsis. Hospital B stays sealed for the final exam:
# here I only count its rows and labels.

# %%
t = p.groupby("hosp").agg(patients=("hours", "size"), hours=("hours", "sum"), sepsis=("sepsis", "mean"), early=("early", "sum"))
for k, v in [("patients", int(len(p))), ("patient hours", int(len(d)))]:
    rep.result(k, v)
for h in "AB":
    rep.result(f"patients {h}", int(t.patients[h])); rep.result(f"sepsis share {h}", float(t.sepsis[h]))
for col, label, fmt, name in [("patients", "patients", "{:,.0f}", "patients_per_hospital"), ("sepsis", "share of patients with sepsis", "{:.1%}", "sepsis_share")]:
    fig, ax = panel(5.5, 3)
    ax.bar(["hospital A", "hospital B"], t[col], color=[BLUE, GOLD])
    for i, v in enumerate(t[col]): ax.text(i, v, fmt.format(v), ha="center", va="bottom")
    ax.set_ylabel(label); ax.margins(y=0.15)
    text = (f"Hospital A has {t.patients.A:,} patients and {t.hours.A:,} hours; hospital B has {t.patients.B:,} and {t.hours.B:,}." if col == "patients"
            else f"Sepsis is more common in hospital A ({t.sepsis.A:.1%} of patients) than in B ({t.sepsis.B:.1%}), so a threshold tuned on A may behave differently on B.")
    rep.fig(fig, name, text, SEC)

# %% [markdown]
# ## 2. How long do patients stay in the file?

# %%
a = p[p.split == "A dev"]
fig, ax = panel()
bins = np.arange(0, 101, 4)
for s, c, lab in [(0, BLUE, "no sepsis"), (1, RED, "sepsis")]:
    ax.hist(a.hours[a.sepsis == s].clip(upper=100), bins=bins, density=True, alpha=.6, color=c, label=lab)
ax.set_xlabel("hours on record (hospital A development, capped at 100)"); ax.set_ylabel("share of patients per hour"); ax.legend()
rep.fig(fig, "record_length", f"Median record length is {a.hours[a.sepsis == 0].median():.0f} hours without sepsis and {a.hours[a.sepsis == 1].median():.0f} with it. The longest is {a.hours.max()} hours.", SEC)

# %% [markdown]
# ## 3. What gets measured
# For every column, the share of hours in hospital A that have a number.

# %%
ha = d[d.Patient_ID.isin(a.index)]
rate = ha[S.VITALS + S.LABS].notna().mean()
for cols, name, label in [(S.VITALS, "vitals_fill", "vital signs"), (S.LABS, "labs_fill", "blood tests and gas readings")]:
    v = rate[cols].sort_values()
    fig, ax = panel(7, max(3, len(cols) * .24))
    ax.barh(v.index, v * 100, color=BLUE); ax.set_xlabel(f"percent of hours with a value ({label}, hospital A)")
    rep.fig(fig, name, f"For {label}, {v.index[-1]} is filled most ({v.iloc[-1]:.0%} of hours) and {v.index[0]} least ({v.iloc[0]:.1%}). The median column is filled in {v.median():.0%} of hours.", SEC)

# %% [markdown]
# ## 4. Two patients, hour by hour
# One who develops sepsis and one who does not. The red band is the stretch where the file's label is on.

# %%
pa = a[~a.early]
sick = pa[(pa.sepsis == 1) & (pa.onset.between(40, 60))].index[0]
well = pa[(pa.sepsis == 0) & (pa.hours.between(45, 55))].index[0]
for pid, name in [(sick, "trace_sepsis"), (well, "trace_well")]:
    x = d[d.Patient_ID == pid]
    fig, axes = plt.subplots(4, 1, figsize=(8, 6), sharex=True, layout="constrained")
    for ax, c in zip(axes, ["HR", "Resp", "Temp"]):
        ax.plot(x.ICULOS, x[c], ".-", color=BLUE); ax.set_ylabel(c)
    n_lab = x[S.LABS].notna().sum(axis=1)
    axes[3].bar(x.ICULOS, n_lab, color=GOLD); axes[3].set_ylabel("lab results"); axes[3].set_xlabel("hour in ICU")
    on = x.ICULOS[x.SepsisLabel == 1]
    for ax in axes:
        if len(on): ax.axvspan(on.min(), on.max(), color=RED, alpha=.15)
    who = "A patient with sepsis" if pid == sick else "A patient without sepsis"
    extra = f"; the label is on from hour {on.min():.0f} and onset is hour {on.min() + 6:.0f}" if len(on) else ""
    rep.fig(fig, name, f"{who}: {len(x)} hours, {int(n_lab.sum())} lab results arriving in {int((n_lab > 0).sum())} of those hours{extra}. Vitals are near continuous, labs come in bursts.", SEC)

# %% [markdown]
# ## 5. The people
# Age first. Sex comes back later, when I check who gets missed.

# %%
for col, name in [("age", "age")]:
    fig, ax = panel(6, 3)
    if col == "age":
        ax.hist(a.age, bins=30, color=BLUE); ax.set_xlabel("age in years (hospital A development)"); ax.set_ylabel("patients")
        text = f"Half of hospital A development patients are between {a.age.quantile(.25):.0f} and {a.age.quantile(.75):.0f} years old, median {a.age.median():.0f}."
    else:
        v = a.male.value_counts().sort_index()
        ax.bar(["female", "male"], v.values, color=[GOLD, BLUE]); ax.set_ylabel("patients")
        text = f"{a.male.mean():.0%} of hospital A development patients are male."
    rep.fig(fig, name, text, SEC)

# %% [markdown]
# Source and licence: PhysioNet, "Early Prediction of Sepsis from Clinical Data: the PhysioNet/Computing in Cardiology
# Challenge 2019", version 1.0.0, CC BY 4.0, https://physionet.org/content/challenge-2019/1.0.0/ .
# `get_data.py` explains how the files are fetched.
