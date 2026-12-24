# %% [markdown]
# # Diabetes readmissions, part 0: what do we already have?
#
# **The question.** Which diabetes patients come back to the hospital within 30 days of leaving, and what does that say about hospital policy?
#
# **The data.** 101,766 hospital stays ("encounters") of patients with diabetes at 130 US hospitals, 1999 to 2008. It is real clinical data from the UCI repository (dataset 296, licence CC BY 4.0). Each row is one stay.
#
# Before building anything I want to answer three simple questions:
# 1. What exactly was handed to us (files, columns, what the maker says is in it)?
# 2. What does the raw table look like when I read rows with my own eyes, before any chart?
# 3. Which known traps of hospital data are in here, and how big is each one?
#
# **Why start here and not with a model?** A readmission model built on rows where readmission was impossible, or tested on patients it already studied, gives a flattering number that means nothing. Reading first means every later choice has a reason I can point to.
#
# I keep notes as I go (the cells marked **Note**). They are also saved in `NOTES.md`.

# %% [markdown]
# ### A few words I'll use (so nothing is a mystery)
# * **Encounter**: one hospital stay. One patient can have many.
# * **Readmitted within 30 days**: the same patient is admitted again less than 30 days after leaving. Hospitals are judged on this number, so it is the thing we try to predict.
# * **Train and test**: I teach the model on most patients (train) and quiz it on patients it has never seen (test).
# * **ROC-AUC**: if I pick one patient who came back and one who did not, the share of times the model gives the returning patient the higher risk. 0.5 is a coin flip, 1.0 is perfect.
# * **PR-AUC** (average precision): how good the model is at putting the true returners at the top of the list when returners are rare. A model with no skill scores about the share of returners in the data (the base rate).
# * **Recall at a stated precision**: pick the threshold where at least a stated share of the flagged patients really come back (precision), then ask what share of all returners we caught (recall).
# * **Class imbalance**: one outcome is much rarer than the other. Here most patients do not come back within 30 days.
# * **Calibration**: when the model says "20% risk", do about 20 in 100 such patients really come back?

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, load, say, read_ids
from data import audit, EXPIRED, HOSPICE, AGE_ORDER
pd.set_option("display.width", 170, "display.max_columns", 60)
PROJ, OUT = paths(HERE)
rep = Report(OUT)
raw, df, log, f = load(PROJ)
print("smoke run" if SMOKE else "full run", raw.shape)
print(sorted(p.name for p in (PROJ / "data").iterdir()))

# %% [markdown]
# ## A. What was handed to us
# There is no earlier project or notebook for this dataset in this repo, so nothing old to check. What exists is the table, a small code-lookup file (`IDS_mapping.csv`) and the dataset page. The page says: 130 hospitals, 10 years, 47 features, stays of 1 to 14 days where the patient had diabetes, had lab tests and was given medication.
#
# **Why read the lookup file:** columns like `discharge_disposition_id` hold numbers (1, 3, 11, ...). Without the file I would not know that 11 means "died".

# %%
adm_type, disch, adm_src = read_ids(PROJ / "data" / "IDS_mapping.csv")
print(len(adm_type), "admission types,", len(disch), "discharge codes,", len(adm_src), "admission sources")
pd.Series(disch, name="meaning").loc[[1, 3, 6, 11, 13, 14, 19, 20, 21, 18, 25, 26]].to_frame()

# %% [markdown]
# **Note A1.** The file has the information I need to find patients who could not come back: codes 11, 19, 20, 21 are all "expired" (died) and 13, 14 are hospice (end-of-life comfort care). Codes 18, 25 and 26 mean the hospital itself did not know ("NULL", "Not mapped", "Unknown/Invalid"), another form of hidden missing data.
#
# **Note A2.** The CSV has 50 columns, while the page says 47 features. The difference is three columns that are not features: the stay id, the patient id and the answer (`readmitted`). So the numbers agree.

# %% [markdown]
# ## B. Looking at the data with my own eyes
# **Why before any chart:** charts summarise, and summaries hide odd rows. Reading raw rows is how you notice strange values that a plot will smooth over.

# %%
raw.sample(8, random_state=3).T

# %% [markdown]
# **Note B1.** Reading one row top to bottom: ids, then race, gender, **age as a ten-year band** like `[70-80)` with no exact value, then `weight` which is `?`, then codes, counts of earlier visits, three diagnosis codes like `V57` or `414` (ICD-9, a coding system for diseases), then 23 medication columns whose values are `No`, `Steady`, `Up`, `Down`, and finally `readmitted`.
#
# **Note B2.** `?` appears as the text for "unknown". A normal "count the empty cells" check finds zero, because none of the cells are empty. This is hidden missing data and I have to count the question marks myself.

# %%
q = (raw == "?").sum(); q = q[q > 0].sort_values()
print(q.to_frame("question marks").assign(share=lambda d: (100 * d["question marks"] / len(raw)).round(1)))
print("\nempty cells the usual way:", int(raw.isna().sum().sum()) + int((raw == "").sum().sum()))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(q.index, 100 * q.values / len(raw), color="#c0504d")
for i, v in enumerate(q.values): ax.text(100 * v / len(raw), i, f" {100*v/len(raw):.1f}%", va="center")
ax.set_xlabel("share of rows that hold '?'"); ax.set_title("Hidden missing values (the usual empty-cell check finds none)")
rep.fig(fig, "question_marks", f"The usual check finds 0 empty cells, yet weight is '?' in {100*q['weight']/len(raw):.1f}% of rows, medical_specialty in {100*q['medical_specialty']/len(raw):.1f}% and payer_code in {100*q['payer_code']/len(raw):.1f}%. Race is '?' in {100*q['race']/len(raw):.1f}%.", "0. What we have")

# %% [markdown]
# **Note B3.** Weight is almost entirely missing, so it cannot be used. Specialty and payer (who pays: Medicare, insurance and so on) are missing for a large share of rows. Missingness here may carry meaning (for example, a stay with no recorded specialty may come from a different kind of ward), so I will test that later before deciding what to do.

# %%
vc = raw.readmitted.value_counts()
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(["NO", ">30", "<30"], [vc["NO"], vc[">30"], vc["<30"]], color=["#9db4c0", "#5c7c8a", "#c0504d"])
for i, k in enumerate(["NO", ">30", "<30"]): ax.text(i, vc[k], f"{vc[k]:,}\n{100*vc[k]/len(raw):.1f}%", ha="center", va="bottom")
ax.set_ylabel("stays"); ax.set_title("The answer column has three values"); ax.set_ylim(0, vc.max() * 1.18)
rep.fig(fig, "readmitted_three_values", f"Of {len(raw):,} stays, {100*vc['NO']/len(raw):.1f}% had no return, {100*vc['>30']/len(raw):.1f}% returned after more than 30 days and only {100*vc['<30']/len(raw):.1f}% returned within 30 days. The outcome we care about is rare, which is the class imbalance.", "0. What we have")

# %% [markdown]
# **Note B4.** The answer has three values: `<30` (back within 30 days), `>30` (back, but later) and `NO` (never seen again in the data). I will turn this into a yes/no target in part 1 and explain the choice there. The rare class is about one stay in nine, so a model that always says "no return" would be right about 89% of the time and be useless. That is why accuracy is not used in this project.

# %%
per = raw.groupby("patient_nbr").size()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
vcnt = per.clip(upper=10).value_counts().sort_index()
ax[0].bar(vcnt.index.astype(str).str.replace("10", "10+"), vcnt.values, color="#5c7c8a"); ax[0].set_xlabel("stays per patient"); ax[0].set_ylabel("patients"); ax[0].set_title("How many stays each patient has")
multi_rows = per[per > 1].sum()
ax[1].bar(["patients", "stays"], [100 * (per > 1).mean(), 100 * multi_rows / len(raw)], color=["#9db4c0", "#c0504d"]); ax[1].set_ylabel("% that involve a repeat patient"); ax[1].set_title("Repeat patients")
for i, v in enumerate([100 * (per > 1).mean(), 100 * multi_rows / len(raw)]): ax[1].text(i, v, f"{v:.0f}%", ha="center", va="bottom")
rep.fig(fig, "stays_per_patient", f"{len(raw):,} stays belong to only {len(per):,} patients. {100*(per>1).mean():.0f}% of patients appear more than once and they account for {100*multi_rows/len(raw):.0f}% of all rows. The busiest patient has {per.max()} stays.", "0. What we have")
rep.result("stays (raw)", len(raw)); rep.result("patients (raw)", int(len(per)))

# %% [markdown]
# **Note B5.** This is the biggest trap in the table. If I split rows at random into train and test, the same patient lands on both sides. The model then gets quizzed on a patient it already studied (same age, same habits, same diagnoses), and the score looks better than it deserves. **The split has to put whole patients on one side.** I will measure how big the inflation is in part 2.

# %%
ab = raw.age.value_counts().reindex(AGE_ORDER)
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar([a.strip("[)").replace("-", " to ") for a in AGE_ORDER], ab.values, color="#5c7c8a"); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
ax.set_xlabel("age band (the data gives only a ten-year band)"); ax.set_ylabel("stays"); ax.set_title("Age comes in ten-year bands")
rep.fig(fig, "age_bands", f"Age is only given as ten-year bands, so a '70 to 80' patient could be 70 or 79. The most common band is {AGE_ORDER[int(ab.values.argmax())]} with {ab.max():,} stays and {100*(raw.age.isin(AGE_ORDER[6:])).mean():.0f}% of stays are for patients 60 and over.", "0. What we have")

# %%
top = raw.discharge_disposition_id.value_counts().head(12)
fig, ax = plt.subplots(figsize=(9, 4.4))
labels = [f"{i}: {disch[i][:46]}" for i in top.index][::-1]
cols = ["#c0504d" if i in EXPIRED + HOSPICE else "#5c7c8a" for i in top.index][::-1]
ax.barh(labels, top.values[::-1], color=cols); ax.set_xlabel("stays"); ax.set_title("Where patients went when they left (12 most common codes)")
dead = int(raw.discharge_disposition_id.isin(EXPIRED).sum()); hos = int(raw.discharge_disposition_id.isin(HOSPICE).sum())
rep.fig(fig, "discharge_codes", f"{top.iloc[0]/len(raw)*100:.0f}% of stays end with the patient going home. The red bars are the trap: {dead:,} stays ended with the patient dying and {hos:,} with a hospice discharge, and none of these patients were expected to be readmitted.", "0. What we have")

# %% [markdown]
# **Note B6.** Red bars: patients who died or went to hospice are still in the table with a `readmitted` value. A dead patient cannot come back. If they are left in, the model learns "this code means no return" which is true for the wrong reason (because of death, which says nothing about care quality). They have to be removed, and I check what their `readmitted` values look like in part 1.

# %%
print("diagnosis codes, 10 random examples:", raw.diag_1.sample(10, random_state=1).tolist())
print("codes that start with V or E (supplementary classification):", int(raw.diag_1.str[0].isin(["V", "E"]).sum()), "of", len(raw))
print("distinct diag_1 codes:", raw.diag_1.nunique())
print("\nthe 8 patients with most stays"); display(per.sort_values().tail(8).to_frame("stays"))
print("most medication-heavy stays"); display(raw.sort_values("num_medications").tail(4)[["encounter_id", "patient_nbr", "age", "time_in_hospital", "num_medications", "number_inpatient", "readmitted"]])

# %% [markdown]
# **Note B7.** Diagnosis codes are text like `414` (heart disease) or `V57` (a care visit). There are hundreds of distinct values, too many to learn from directly. Doctors group them into broad families (circulatory, respiratory, diabetes and so on), so I will group them by the ICD-9 number ranges.
#
# **Note B8.** Extremes look real: stays go up to 14 days (the maker only kept 1 to 14), up to 81 medications, up to 21 earlier inpatient visits. One patient has dozens of stays. None of this looks like a typo, so I keep it.

# %% [markdown]
# ## C. What I'm taking into part 1, and why
# 1. Count and decide on every `?` column (B2, B3). *Why: bad or hidden missing values mislead the model.*
# 2. Remove stays that end in death or hospice (B6). *Why: readmission is impossible or not the plan there.*
# 3. Define the yes/no target and say why (B4). *Why: it decides what the whole project means.*
# 4. Split so that whole patients sit on one side (B5). *Why: otherwise the test score is inflated.*
# 5. Group the ICD-9 codes and handle age bands (B7, A2). *Why: so the model sees a handful of disease families.*
# 6. Judge with PR-AUC, recall at a stated precision and ROC-AUC, and leave accuracy out (B4). *Why: the outcome is rare.*
#
# Next: `01_audit_and_eda.ipynb` tests each of these properly.

# %%
a = audit(raw); rep.result("stays with a hidden '?' in weight (%)", 100 * a["weight is '?'"] / len(raw))
print("figures so far:", rep.count())
