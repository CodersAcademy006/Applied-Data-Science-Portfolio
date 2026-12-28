# %% [markdown]
# # ACS PUMS, part 0: what is actually in this file?
#
# **The question.** The American Community Survey (ACS) asks about 1 in 40 US households each year about jobs, pay, schooling, family and the trip to work. The Census Bureau releases the answers as **PUMS**, a file with one row per person. I use the 2024 1-Year file for one state (Pennsylvania unless `ACS_STATE` says otherwise). What does pay look like, who commutes how, and does a pay model treat women and men, and different race groups, fairly?
#
# **Why start by reading rows.** Survey files carry codes, blanks that mean "does not apply", and weights. If I read real rows first, every later rule has a reason I can point to.
#
# **Words used in this notebook**
# * **Person weight (`PWGTP`).** One surveyed person stands for this many people in the state. A weight of 80 means "this answer speaks for about 80 people". Without weights, the people who were easier to reach count too much.
# * **Replicate weights (`PWGTP1` to `PWGTP80`).** 80 slightly different sets of weights. Re-computing any number 80 times, once per set, shows how much it would wobble from sample to sample. The spread of those 80 answers gives an honest error bar. I use it everywhere a plain formula would be too optimistic.
# * **PUMA.** A neighbourhood-sized area of at least 100,000 people, the smallest place the file names.
# * **Allocated (imputed) value.** When someone skips a question the Census fills in a guess. Flag columns starting with `F` mark those cells.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import load_raw, SMOKE, RAW, STATE, YEAR
import survey as S
from features import prepare, MODES
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 40)
rep = Report("/tmp/acs_smoke" if SMOKE else PROJ)
print("smoke sample" if SMOKE else "full data", "| reading", RAW.name)
raw = load_raw()
REPS = [f"PWGTP{i}" for i in range(1, 81)]
W = S.weights_matrix(raw)
print(raw.shape, "| estimated people represented:", f"{raw.PWGTP.sum():,.0f}")
raw.drop(columns=REPS).head(8)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows tell me what one row means.

# %%
raw.drop(columns=REPS).dtypes.to_frame("type").join(raw.drop(columns=REPS).isna().sum().rename("empty cells")).T

# %%
raw.drop(columns=REPS).sample(10, random_state=1)

# %% [markdown]
# **Note 1.** One row is one person. `SERIALNO` is the household, `SPORDER` the person number inside it. People in one household share a home, a car and often a job market, so they are not independent draws. This matters for error bars later, and it is why my train/test splits keep whole households together.
#
# **Note 2.** Many columns are empty for good reason. Pay questions skip children, the commute questions skip people who did not work last week. An empty cell here usually means "does not apply", so I never fill it with a zero.
#
# **Note 3.** `ADJINC` is a single number for the whole file. Money columns (`WAGP`, `PINCP`) are in the dollars of the survey year before adjustment, so every dollar figure in this study is multiplied by `ADJINC / 1,000,000`.

# %%
print("distinct ADJINC values:", raw.ADJINC.nunique(), "| factor:", raw.ADJINC.iloc[0] / 1e6)
d = prepare(raw)

# %% [markdown]
# ## 2. Households and who is in the file

# %%
per_hh = raw.groupby("SERIALNO").size()
vc = per_hh.clip(upper=8).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar(vc.index.astype(str), vc.values, color="#4c78a8")
ax.set_xlabel("people from one household in the file (8 = 8 or more)"); ax.set_ylabel("households"); ax.set_title("Household size in the file")
rep.fig(fig, "household_size", f"{len(per_hh):,} households hold {len(raw):,} people, {raw.shape[0] / len(per_hh):.2f} people per household on average. {(per_hh > 1).mean() * 100:.0f}% of households give more than one row, so rows are clustered and a plain row-by-row error bar would be too narrow.", "What we have")
rep.result("person rows", int(len(raw))); rep.result("households", int(len(per_hh))); rep.result("people represented (weighted)", float(raw.PWGTP.sum()))

# %%
miss = raw.drop(columns=REPS).isna().mean().sort_values(ascending=False).head(18)
fig, ax = plt.subplots(figsize=(7.5, 5)); ax.barh(miss.index[::-1], miss.values[::-1] * 100, color="#e45756")
ax.set_xlabel("% of rows empty"); ax.set_title("Columns with the most empty cells")
rep.fig(fig, "empty_cells", f"{miss.index[0]} is empty in {miss.iloc[0] * 100:.0f}% of rows and {(miss > .3).sum()} of the {raw.shape[1] - 80} kept columns are empty in more than 30%. Most gaps are 'question does not apply' (for example no job last week), so blanks are kept as blanks.", "What we have")

# %%
age_w = raw.groupby(pd.cut(raw.AGEP, np.arange(0, 100, 5), right=False)).PWGTP.sum(); age_n = raw.groupby(pd.cut(raw.AGEP, np.arange(0, 100, 5), right=False)).size()
fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(age_w))
ax.bar(x - .2, age_n / age_n.sum() * 100, .4, label="share of rows (no weights)", color="#bab0ac"); ax.bar(x + .2, age_w / age_w.sum() * 100, .4, label="share of people (weighted)", color="#4c78a8")
ax.set_xticks(x[::2]); ax.set_xticklabels([f"{int(i.left)}" for i in age_w.index][::2]); ax.set_xlabel("age (start of 5-year band)"); ax.set_ylabel("%"); ax.legend(); ax.set_title("Age profile, with and without weights")
gap = (age_n / age_n.sum() - age_w / age_w.sum()).abs() * 100; gi = gap.idxmax()
rep.fig(fig, "age_weighted_vs_rows", f"The biggest difference between rows and weighted people is in ages {int(gi.left)} to {int(gi.right) - 1}: {age_n[gi] / age_n.sum() * 100:.1f}% of rows against {age_w[gi] / age_w.sum() * 100:.1f}% of people. That is the weighting at work, undoing who happened to answer.", "What we have")

# %% [markdown]
# ## 3. What the weights look like

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(raw.PWGTP, bins=np.geomspace(max(1, raw.PWGTP.min()), raw.PWGTP.max(), 50), color="#4c78a8"); ax[0].set_xscale("log"); ax[0].set_xlabel("person weight"); ax[0].set_ylabel("rows"); ax[0].set_title("Person weights")
srt = np.sort(raw.PWGTP.to_numpy())[::-1]; cum = np.cumsum(srt) / srt.sum()
ax[1].plot(np.arange(1, len(srt) + 1) / len(srt) * 100, cum * 100, color="#e45756"); ax[1].plot([0, 100], [0, 100], "--", color="grey"); ax[1].set_xlabel("% of rows, heaviest first"); ax[1].set_ylabel("% of all weight"); ax[1].set_title("How concentrated is the weight?")
top10 = cum[int(len(srt) * .1) - 1] * 100
kish = srt.sum() ** 2 / (srt ** 2).sum()
rep.fig(fig, "weights", f"Weights run from {raw.PWGTP.min():.0f} to {raw.PWGTP.max():.0f} with a median of {raw.PWGTP.median():.0f}. The heaviest 10% of rows carry {top10:.0f}% of the weight. The weights act like {kish:,.0f} equally weighted rows out of {len(raw):,}, so a weighted estimate has about {kish / len(raw) * 100:.0f}% of the information a plain sample of that size would have.", "What we have")
rep.result("effective sample size from weights", float(kish))

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
mean_age_v = S.wmean_v(raw.AGEP.to_numpy(), W)
ax.hist(mean_age_v[1:], bins=20, color="#bab0ac", label="80 replicate answers"); ax.axvline(mean_age_v[0], color="#e45756", lw=2, label="main weight answer")
ax.set_xlabel("weighted mean age"); ax.set_ylabel("replicates"); ax.legend(); ax.set_title("Replicate weights in action: mean age re-computed 80 times")
e, s, lo, hi = S.summ(mean_age_v)
rep.fig(fig, "replicates_mean_age", f"The mean age is {e:.2f} years. The 80 replicate answers spread by a standard error of {s:.3f}, giving a 90% range of {lo:.2f} to {hi:.2f}. Any number in this study gets its error bar the same way.", "What we have")

# %% [markdown]
# **Note 4.** The weights add up to the state's population estimate, and one row stands for tens of people. Whole-state numbers need weights. A plain average of rows would mirror the sample design, which over-samples some groups.
#
# ## 4. Guessed answers (allocation flags)
# **Why check:** if a large share of the pay or commute answers were filled in by the Census, my later results partly describe the Census filling rule.

# %%
flags = {"wages (WAGP)": ("FWAGP", "WAGP"), "commute time (JWMNP)": ("FJWMNP", "JWMNP"), "transport mode (JWTRNS)": ("FJWTRNSP", "JWTRNS"), "occupation (OCCP)": ("FOCCP", "OCCP"), "hours per week (WKHP)": ("FWKHP", "WKHP"), "schooling (SCHL)": ("FSCHLP", "SCHL")}
rows = []
for k, (f, v) in flags.items():
    have = raw[v].notna() & (raw[f] >= 0)
    ev = S.wmean_v((raw.loc[have, f] == 1).astype(float).to_numpy(), W[have.to_numpy()]); rows.append((k, *S.summ(ev)[:1], S.se(ev), int(have.sum())))
fl = pd.DataFrame(rows, columns=["question", "share", "se", "answers"]).sort_values("share")
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(fl.question, fl.share * 100, xerr=np.clip(S.Z90 * fl.se * 100, 0, None), color="#f58518", capsize=3)
ax.set_xlabel("% of answers filled in by the Census (weighted, 90% range)"); ax.set_title("How much of each answer was guessed?")
rep.fig(fig, "allocation_flags", f"The most guessed answer is {fl.question.iloc[-1]} at {fl.share.iloc[-1] * 100:.1f}%; the least is {fl.question.iloc[0]} at {fl.share.iloc[0] * 100:.1f}%. {int((fl.share > .1).sum())} of {len(fl)} answers have more than 10% guessed cells, which I keep in the data and mention as a limit.", "What we have")
rep.result("share of wages filled in by the Census (%)", float(fl.set_index("question").loc["wages (WAGP)", "share"] * 100))

# %% [markdown]
# ## 5. Pay columns

# %%
wp = raw[raw.WAGP > 0]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(wp.WAGP, bins=np.geomspace(max(wp.WAGP.min(), 1), wp.WAGP.max(), 60), color="#4c78a8"); ax[0].set_xscale("log"); ax[0].set_xlabel("wages last 12 months, $ (log axis, positive wages only)"); ax[0].set_ylabel("rows"); ax[0].set_title("Wage and salary income")
zero_share = (raw.WAGP == 0).mean(); na_share = raw.WAGP.isna().mean()
ax[1].bar(["empty (under 16)", "zero", "positive"], [na_share * 100, zero_share * 100, (raw.WAGP > 0).mean() * 100], color=["#bab0ac", "#e45756", "#4c78a8"]); ax[1].set_ylabel("% of rows"); ax[1].set_title("What the wage column holds")
top_n = int((raw.WAGP >= raw.WAGP.max() * .99).sum())
rep.fig(fig, "wage_column", f"{na_share * 100:.0f}% of rows have no wage question (children), {zero_share * 100:.0f}% report zero and {(raw.WAGP > 0).mean() * 100:.0f}% report a positive wage, from ${wp.WAGP.min():,.0f} to ${wp.WAGP.max():,.0f}. {top_n} rows sit within 1% of the top value, which is where the Census caps very high wages, so the right tail is trimmed by design.", "What we have")

# %%
st = raw.groupby("ESR", dropna=False).apply(lambda g: pd.Series({"rows": len(g), "positive wage %": (g.WAGP > 0).mean() * 100}))
lab = {1: "employed, at work", 2: "employed, away", 3: "unemployed", 4: "armed forces, at work", 5: "armed forces, away", 6: "not in labour force"}
st.index = [lab.get(i, "not asked (under 16)") for i in st.index]
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(st.index, st["positive wage %"], color="#54a24b"); ax.set_xlabel("% with a positive wage"); ax.set_title("Employment status against having wages")
big = st[st.rows >= 100]
emp, nil = big.loc["employed, at work", "positive wage %"], big.loc["not in labour force", "positive wage %"] if "not in labour force" in big.index else float("nan")
zw = raw[(raw.ESR == 1) & (raw.WAGP == 0)]; se_share = (zw.SEMP.fillna(0) != 0).mean() * 100
rep.fig(fig, "esr_vs_wage", f"{emp:.0f}% of people employed and at work report a positive wage. Of the {len(zw):,} employed people with zero wages, {se_share:.0f}% report self-employment income instead. {nil:.0f}% of people outside the labour force still report wages earlier in the year. Employment status describes last week and the wage column describes the past 12 months, so I use both to define who is a wage worker.", "What we have")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(raw.WKHP.dropna(), bins=np.arange(0, 100, 2.5), color="#4c78a8"); ax[0].set_xlabel("usual hours per week"); ax[0].set_ylabel("rows"); ax[0].set_title("Hours")
ax[1].hist(raw.WKWN.dropna(), bins=np.arange(0, 54, 2), color="#72b7b2"); ax[1].set_xlabel("weeks worked last 12 months"); ax[1].set_title("Weeks")
h40 = (raw.WKHP.dropna() == 40).mean() * 100; w52 = (raw.WKWN.dropna() >= 50).mean() * 100
rep.fig(fig, "hours_weeks", f"{h40:.0f}% of people who answered report exactly 40 usual hours and {w52:.0f}% worked 50 to 52 weeks. People round their answers to neat numbers, so hourly pay (wages divided by hours times weeks) inherits that rounding.", "What we have")

# %% [markdown]
# ## 6. Commute codes and places

# %%
jw = raw.JWTRNS.dropna().astype(int).value_counts().sort_index()
names = {1: "car, truck, van", 2: "bus", 3: "subway or elevated", 4: "long-distance train", 5: "light rail", 6: "ferry", 7: "taxi", 8: "motorcycle", 9: "bicycle", 10: "walked", 11: "worked from home", 12: "other"}
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh([names.get(i, str(i)) for i in jw.index][::-1], jw.values[::-1], color="#b279a2"); ax.set_xscale("log"); ax.set_xlabel("rows (log axis)"); ax.set_title("Travel to work, raw codes")
rep.fig(fig, "commute_codes", f"{jw.sum():,} people answered the travel question. Code 1 (car, truck or van) holds {jw.loc[1] / jw.sum() * 100:.0f}% of them and the smallest code ({names[jw.idxmin()]}) has only {jw.min()} rows, so rare modes need merging before any model sees them.", "What we have")

# %%
pu = raw.groupby("PUMA").agg(rows=("PWGTP", "size"), people=("PWGTP", "sum"))
fig, ax = plt.subplots(figsize=(6.5, 4.5)); ax.scatter(pu.rows, pu.people / 1000, color="#4c78a8", s=25); ax.set_xlabel("rows in file"); ax.set_ylabel("people represented (thousands)"); ax.set_title("Each PUMA: rows against people represented")
pu["per_row"] = pu.people / pu.rows
rep.fig(fig, "puma_rows_vs_people", f"{len(pu)} PUMAs. People represented per row runs from {pu.per_row.min():.0f} to {pu.per_row.max():.0f} across areas (median {pu.per_row.median():.0f}), so some areas are sampled more densely than others and weights are needed even for area comparisons.", "What we have")
rep.result("number of PUMAs", int(len(pu)))

# %% [markdown]
# ## 7. What I carry forward
# * Wage workers: people aged 25 to 64, employed, working for someone else (not self-employed), with positive wages, hours and weeks.
# * Hourly pay = adjusted yearly wages / (usual hours x weeks). I keep $4 to $400 an hour and count what that removes.
# * Every statistic gets a replicate-weight error bar. Splits keep households together.

# %%
print("figures so far:", rep.count())
