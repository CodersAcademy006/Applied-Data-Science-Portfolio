# %% [markdown]
# # Mexico COVID-19, part 0: what is in the file
#
# **The job.** Before any chart about risk, find out what one row is, which columns are real, what the odd codes mean, and over which dates the file reaches. Nothing here is modelled.
#
# **The file.** OpenML data set 43428, "Mexico COVID-19 clinical data" (263,007 rows, 41 columns, licence CC0). It comes from the open data the Mexican health ministry published about people who were **tested** for the virus. A row is one person with a test result, some health facts, and a date of death if they had died.
#
# **The idea of this whole study.** Two filters sit on top of each other in this table:
# 1. **The door.** Only people who were tested are in the file, and who got tested changed from week to week and from clinic to clinic.
# 2. **The clock.** The death date is only filled in if the person had already died on the day the record was written. Someone who dies a week later still shows as "alive" in this row.
#
# Notebook 1 measures both filters, notebook 2 builds risk models that respect them, and notebook 3 opens a sealed exam from the latest period.
#
# Plain-word glossary: **record day** = the day the row was written into the file (column `FECHA_ARCHIVO`). **Onset** = the day symptoms started. **Sentinel clinic** = a clinic in the national monitoring network that tests only a sample of mild cases but all severe ones (column `ORIGEN` = 1).

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from nbutil import SMOKE, paths, say, verdict, rate_ci, Results
from data import load_raw, prepare, split, EXAM_START, COMORB
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
plt.rcParams["figure.constrained_layout.use"] = True
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
raw = load_raw(); d = prepare(raw)
R["rows"] = len(raw); R["columns"] = raw.shape[1]
print("smoke run" if SMOKE else "full run", "|", len(raw), "rows,", raw.shape[1], "columns")

# %% [markdown]
# ## 1. The columns and their codes
# **Why:** Mexican health data uses 97, 98 and 99 as "does not apply", "not known" and "not given" inside yes/no columns (1 = yes, 2 = no). If a model reads 97 as a number it learns nonsense. First count how common the codes are.

# %%
yn = ["NEUMONIA", "EMBARAZO", "HABLA_LENGUA_INDIG", "INTUBADO", "UCI", "OTRO_CASO", "MIGRANTE"] + COMORB
codes = pd.DataFrame({c: raw[c].map(lambda v: "none" if v not in (97, 98, 99) else str(v)).value_counts(normalize=True) for c in yn}).fillna(0).T
codes = codes[[c for c in ["97", "98", "99"] if c in codes.columns]].sort_values("97", ascending=False) if "97" in codes else codes
fig, ax = plt.subplots(figsize=(9, 5)); codes.plot.barh(stacked=True, ax=ax, color=[GREY, GOLD, RED][:codes.shape[1]]); ax.set_xlabel("share of rows"); ax.invert_yaxis()
a97 = codes["97"] if "97" in codes else pd.Series(dtype=float)
ill = codes.loc[[c for c in COMORB if c in codes.index]].sum(axis=1)
rep.fig(fig, "missing_codes_by_column", f"Codes 97 to 99 fill {codes.sum(axis=1).max():.0%} of the worst column ({codes.sum(axis=1).idxmax()}). Intubation and ICU are 97 for {a97.get('INTUBADO', 0):.0%} of rows because they only exist for people kept in hospital; the ten illness columns are missing for {ill.min():.1%} to {ill.max():.1%} of rows each.", "0. What we have")
R["share intubated column not applicable"] = float(a97.get("INTUBADO", 0))

# %% [markdown]
# ## 2. When were rows written, and when did illness start?
# **Why:** the file has several date columns. Which one is "time" decides how we can test a model later. I check three: record day, first-symptom day and death day.

# %%
per_day = d.archive.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.bar(per_day.index, per_day.values, color=BLUE, width=1); ax.set_ylabel("rows written that day"); ax.tick_params(axis="x", rotation=30)
first = per_day.index[0]
rep.fig(fig, "rows_per_record_day", f"Rows were written on {len(per_day)} days from {per_day.index.min():%d %b} to {per_day.index.max():%d %b %Y}. The first day alone holds {per_day.iloc[0]:,} rows ({per_day.iloc[0]/len(d):.0%} of the file), the usual day {per_day.median():,.0f}.", "0. What we have")
R["record days"] = len(per_day)
weekly = d.groupby(d.onset.dt.to_period("W").dt.start_time).size().loc["2020-02-17":]
fig, ax = plt.subplots(figsize=(9, 3.6)); colors = [RED if t >= EXAM_START - pd.Timedelta(days=6) and t >= pd.Timestamp("2020-05-11") else BLUE for t in weekly.index]
ax.bar(weekly.index, weekly.values, width=6, color=colors); ax.set_ylabel("people whose symptoms started that week"); ax.tick_params(axis="x", rotation=30)
peak = weekly.idxmax()
rep.fig(fig, "onset_per_week", f"Symptom starts run from Jan 2020 and peak in the week of {peak:%d %b} with {weekly.max():,} people. The red weeks (from 11 May) are the sealed exam: {d.is_exam.sum():,} people ({d.is_exam.mean():.0%} of the file).", "0. What we have")
R["peak onset week count"] = int(weekly.max()); R["exam share of file"] = float(d.is_exam.mean())

# %% [markdown]
# ## 3. The clock: how late is a death date compared with the record day?
# **Why:** if every death date is on or before the record day, then the file only knows deaths that had already happened when the row was written. I count how many deaths fall after the record day, and how many days before it.

# %%
dd = d[d.dead]; lag = (dd.archive - dd.died_on).dt.days
after = int((lag < 0).sum())
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(lag.clip(upper=40), bins=41, color=BLUE); ax.set_xlabel("record day minus death day (days, 40 means 40 or more)"); ax.set_ylabel("people who died")
rep.fig(fig, "death_to_record_gap", f"All {len(dd):,} deaths fall on or before the record day ({after} fall after it). The median death was {lag.median():.0f} days before the row was written, so a person who dies after their row was written shows as alive for good.", "0. What we have")
R["deaths in file"] = len(dd); R["deaths after record day"] = after; R["median days death before record"] = float(lag.median())
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(d.fu.clip(upper=40), bins=41, color=GOLD); ax.set_xlabel("record day minus first-symptom day (days, 40 means 40 or more)"); ax.set_ylabel("people")
rep.fig(fig, "follow_up_days", f"Half the rows were written within {d.fu.median():.0f} days of first symptoms and {(d.fu < 14).mean():.0%} within 14 days. For a person with a row written on day 5, any death on day 9 is invisible. Notebook 1 measures how much that matters.", "0. What we have")
R["median follow-up days"] = float(d.fu.median()); R["share follow-up under 14 days"] = float((d.fu < 14).mean())

# %% [markdown]
# ## 4. Who is in the file?
# **Why:** the rows are only people who were tested, so the age and sex mix says something about who the health system chose to test.

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8)); axs[0].hist(d.EDAD.clip(upper=100), bins=50, color=BLUE); axs[0].set_xlabel("age (years)"); axs[0].set_ylabel("people")
rr = d.groupby(pd.cut(d.EDAD, [-1, 17, 29, 39, 49, 59, 69, 79, 130]), observed=True).agg(n=("dead", "size"), pos=("positive", "mean"))
axs[1].bar(range(len(rr)), rr.pos, color=GREEN); axs[1].set_xticks(range(len(rr))); axs[1].set_xticklabels(["0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"], fontsize=8); axs[1].set_ylabel("share testing positive"); axs[1].set_xlabel("age band")
rep.fig(fig, "age_mix_and_positivity", f"The median person tested is {d.EDAD.median():.0f} years old and {(d.EDAD >= 60).mean():.0%} are 60 or older. Share testing positive runs from {rr.pos.min():.0%} to {rr.pos.max():.0%} across age bands ({rr.pos.idxmax()} is the highest).", "0. What we have")
R["median age"] = float(d.EDAD.median()); R["share 60 plus"] = float((d.EDAD >= 60).mean()); R["share positive"] = float(d.positive.mean()); R["share women"] = float(1 - d.male.mean())
st = d.state_name.value_counts().head(12)
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(st.index[::-1], st.values[::-1], color=BLUE); ax.set_xlabel("rows")
rep.fig(fig, "rows_by_state", f"{st.index[0]} has the most rows ({st.iloc[0]:,}, {st.iloc[0]/len(d):.0%} of the file); the top 12 states hold {st.sum()/len(d):.0%}. State is a testing-capacity question as much as an illness question.", "0. What we have")
R["states"] = int(d.state_name.nunique())

# %% [markdown]
# ## 5. Which columns do not carry information?
# **Why:** a column with one value, or a column that only repeats another, only wastes the model's time. I list columns with one value and the columns that stay out of the models.

# %%
const = [c for c in raw.columns if raw[c].nunique() <= 1]
nun = raw.nunique().sort_values()
fig, ax = plt.subplots(figsize=(8, 7)); ax.barh(nun.index, nun.values, color=[RED if v <= 1 else BLUE for v in nun.values]); ax.set_xscale("log"); ax.set_xlabel("number of distinct values (log scale)")
rep.fig(fig, "distinct_values_per_column", f"{len(const)} column has a single value ({', '.join(const)}). Columns like id and ID_REGISTRO are row labels with {raw.id.nunique():,} distinct values; the study never uses them as inputs.", "0. What we have")
R["constant columns"] = len(const)
say("**Columns used:** age, sex, pregnancy, the ten illness flags, pneumonia, hospital stay, days from symptoms to admission (the *door*), then clinic type, sector, state and test result (the *queue*). **Never used as inputs for death:** intubation and ICU (they happen after admission and are partly a result of how sick the person got), the three date columns, ids, nationality and migration columns (mostly 99).")

# %% [markdown]
# ## 6. The sealed exam
# **Why:** to learn whether a model works on a *later* period, I cut off everyone whose symptoms started on or after 11 May 2020 before any risk chart. Development rows are everything earlier. Notebook 3 opens the exam once.

# %%
dev, exam = split(d)
tab = pd.DataFrame({"people": [len(dev), len(exam)], "deaths seen": [int(dev.dead.sum()), int(exam.dead.sum())], "share positive": [dev.positive.mean(), exam.positive.mean()], "median follow-up days": [dev.fu.median(), exam.fu.median()]}, index=["development", "exam"])
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6)); axs[0].bar(tab.index, tab["deaths seen"] / tab.people, color=[BLUE, RED]); axs[0].set_ylabel("deaths seen per person")
axs[1].bar(tab.index, tab["median follow-up days"], color=[BLUE, RED]); axs[1].set_ylabel("median days between onset and record day")
rep.fig(fig, "dev_vs_exam_basics", f"Development has {len(dev):,} people and {int(dev.dead.sum()):,} deaths seen; the exam has {len(exam):,} people and {int(exam.dead.sum()):,}. Exam rows were written sooner after onset (median {exam.fu.median():.0f} days against {dev.fu.median():.0f}), so fewer deaths have shown up yet.", "0. What we have")
R["development rows"] = len(dev); R["exam rows (sealed)"] = len(exam); R["development deaths seen"] = int(dev.dead.sum()); R["exam deaths seen"] = int(exam.dead.sum())
say("| set | people | deaths seen | share positive | median follow-up (days) |\n|---|---|---|---|---|\n" + "\n".join(f"| {i} | {r.people:,} | {r['deaths seen']:,} | {r['share positive']:.1%} | {r['median follow-up days']:.0f} |" for i, r in tab.iterrows()))
