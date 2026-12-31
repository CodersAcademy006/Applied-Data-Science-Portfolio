# %% [markdown]
# # Stack Overflow Developer Survey, part 0: what do we actually have?
#
# **The question for the whole study.** Two things people ask about this survey every year: *what does a developer earn?* and *what makes a developer happy at work?* This notebook does neither. It only looks at the raw file, row by row, and writes down what looks odd, because a survey is not a clean table. People skip questions, tick several boxes in one cell, type pay in their own currency and round their years of experience.
#
# **Data.** The public results file of the Stack Overflow Developer Survey, taken from the official StackExchange/Survey archive on GitHub (the same files linked from survey.stackoverflow.co). One row is one person who chose to fill in the survey. Nobody picked them at random. The licence is the Open Database Licence (ODbL).
#
# **How to read this notebook.** Each section shows a few raw rows or a count, then a chart, then one sentence under the chart. The sentences are computed from the data when the notebook runs, so they cannot drift away from the numbers.
#
# **Words I use**
# * **Multi-select cell**: one cell that holds every box a person ticked, joined by semicolons, for example `Python;SQL;Rust`.
# * **Skip logic**: the survey only shows a question to people who gave a certain earlier answer (students never see the salary question), so a blank can mean "not asked" or "chose not to answer". These are different things.
# * **Heaping**: people round. If many answers sit on 5, 10 and 20 years the number is a rough guess and not a measurement.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 60)
sns.set_palette("deep")
rep = Report("/tmp/so_smoke" if D.SMOKE else PROJ)
SEC = "00 What we have"
pct = lambda x: f"{100 * x:.0f}%"
with stage("load", 600): raw, d = D.load_prepared()
print(raw.shape, "smoke sample" if D.SMOKE else "full file")
rep.result("rows in raw file", int(len(raw))); rep.result("columns in raw file", int(raw.shape[1]))

# %% [markdown]
# ## 1. Eyeball a few raw rows
# **Why:** before any average, I want to see what a real answer looks like. Here are five random people, showing only columns I expect to matter.

# %%
cols = ["Age", "Employment", "Country", "Currency", "Compensation", "ConvertedCompYearly", "YearsCode", "WorkExp", "JobSat", "LanguagesHaveWorkedWith"]
display(raw[cols].sample(5, random_state=1).T)

# %% [markdown]
# Things I notice: pay comes in two columns (what the person typed, and a dollar version), several columns hold text with semicolons, and many cells are blank. Next, how the 200-plus columns group together.

# %%
fam = raw.columns.to_series().map(lambda c: "AI" if c.startswith("AI") else "Knowledge quiz" if c.startswith("Know") else "Job" if c.startswith("Job") else
                                     "Learning" if c.startswith("Learn") else "Tech stack" if c.endswith(("HaveWorkedWith", "WantToWorkWith", "Admired", "WantToUseNext6Months", "UsedInAgents", "UsedInAgenticWorkflows")) else
                                     "Community" if c.startswith(("SO", "Community", "Answers")) else "Profile and work")
fc = fam.value_counts()
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(fc.index[::-1], fc.values[::-1], color="#4c72b0")
for i, v in enumerate(fc.values[::-1]): ax.text(v, i, f" {v}", va="center")
ax.set_xlabel("number of columns"); ax.set_title("What the 200-plus columns are about")
rep.fig(fig, "column_families", f"The file has {raw.shape[1]} columns, and {fc.index[0].lower()} questions are the biggest family at {fc.iloc[0]} columns. This study only uses profile, work, pay, tech-stack and satisfaction columns, about {int(fc.get('Profile and work',0)+fc.get('Tech stack',0)+fc.get('Job',0))} of them.", SEC)

# %% [markdown]
# ## 2. Blanks: not asked, or skipped?
# **Why:** a blank in `JobSat` could mean "this person has no job" or "this person did not feel like answering". I check by splitting each column's answered share by employment group.

# %%
blocks = {"Pay (Compensation)": "Compensation", "Job satisfaction": "JobSat", "Company size": "OrgSize", "Years coding": "YearsCode",
          "Languages used": "LanguagesHaveWorkedWith", "Industry": "Industry", "AI sentiment": "AISentiment", "Country": "Country"}
emp_group = raw.Employment.fillna("blank").str.split(";").str[0].str.slice(0, 28)
top_groups = emp_group.value_counts().head(6).index
M = pd.DataFrame({b: raw[c].notna().groupby(emp_group).mean() for b, c in blocks.items()}).loc[top_groups]
fig, ax = plt.subplots(figsize=(9, 3.8)); sns.heatmap(M, annot=True, fmt=".0%", cmap="Blues", cbar=False, ax=ax)
ax.set_title("Share who answered each question, by employment group"); ax.set_ylabel("")
jr = M.loc[top_groups[0], "Job satisfaction"] if "Job satisfaction" in M else np.nan
stu = [g for g in M.index if g.lower().startswith("student")]
rep.fig(fig, "answered_by_group", f"Among '{top_groups[0]}' respondents {pct(jr)} answered the job-satisfaction question. " +
        (f"Among students only {pct(M.loc[stu[0], 'Job satisfaction'])} did, so a blank there mostly means the question was never shown, not that the person skipped it." if stu else ""), SEC)

# %%
share = raw.notna().mean().sort_values()
keep = [c for c in ["Compensation", "ConvertedCompYearly", "JobSat", "OrgSize", "Industry", "YearsCode", "WorkExp", "Country", "Gender", "Age", "Education", "LanguagesHaveWorkedWith", "AISentiment", "TechBudget"] if c in raw]
s2 = raw[keep].notna().mean().sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh(s2.index, s2.values, color="#55a868")
for i, v in enumerate(s2.values): ax.text(v, i, f" {pct(v)}", va="center")
ax.set_xlim(0, 1.1); ax.set_xlabel("share of all rows with an answer"); ax.set_title("Answer rates for the columns used later")
rep.fig(fig, "answer_rates", f"Across all {raw.shape[1]} columns, {int((share < 0.5).sum())} are answered by fewer than half of the people. Of the columns I need, pay is the thinnest at {pct(s2.iloc[0])} answered ({s2.index[0]}), so any pay study works with a minority of all respondents.", SEC)
rep.result("columns answered by under half", int((share < 0.5).sum()))

# %% [markdown]
# ## 3. Multi-select cells
# **Why:** `LanguagesHaveWorkedWith` is one text cell per person. To count Python users I must split it. I also need to remember that a person who skipped the question is not the same as a person who ticked no language.

# %%
ms = [c for c in raw.columns if raw[c].dtype == object and raw[c].dropna().astype(str).str.contains(";").mean() > 0.2]
info = []
for c in ms:
    s = raw[c].dropna().astype(str); toks = s.str.split(";").explode().str.strip()
    info.append((c, s.str.count(";").add(1).mean(), toks.nunique(), (toks.str.startswith("Other")).mean(), raw[c].notna().mean()))
mi = pd.DataFrame(info, columns=["column", "mean_ticked", "distinct_options", "other_share", "answered"]).sort_values("distinct_options", ascending=False)
print(len(ms), "multi-select columns found by the semicolon test")
display(raw["LanguagesHaveWorkedWith"].dropna().head(4).to_frame())
top = mi.head(14)
fig, ax = plt.subplots(figsize=(9, 4.4)); ax.barh(top.column[::-1], top.distinct_options[::-1], color="#8172b2")
ax.set_xlabel("distinct options in the column"); ax.set_title("Multi-select columns, by number of different options")
rep.fig(fig, "multiselect_columns", f"{len(ms)} columns hold semicolon lists. The widest is {top.column.iloc[0]} with {int(top.distinct_options.iloc[0])} different options; a person ticks {top.mean_ticked.iloc[0]:.1f} of them on average. Each option needs its own 0/1 column before any model can use it.", SEC)

# %%
lang = raw["LanguagesHaveWorkedWith"]; n_l = lang.dropna().str.count(";") + 1
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(n_l.clip(upper=30), bins=np.arange(0.5, 31.5), color="#4c72b0")
ax.set_xlabel("languages ticked per person (capped at 30)"); ax.set_ylabel("people"); ax.set_title("How many languages does one person tick?")
rep.fig(fig, "languages_per_person", f"The median person ticks {int(n_l.median())} languages and the top 5% tick {int(n_l.quantile(.95))} or more. {pct(lang.isna().mean())} of rows left the question blank, and I will keep those as 'unknown', never as 'zero languages'.", SEC)

# %% [markdown]
# ## 4. Junk codes and non-answers
# **Why:** tokens such as "Prefer not to say", "I don't know" and "Other, please specify" look like categories but carry no information. I count how much of each categorical column they take up.

# %%
junk = ("Prefer not", "I prefer not", "I don't know", "I don’t know", "Other, please", "Not sure", "Prefer to self")
rows = []
for c in ["Age", "Gender", "Education", "Employment", "OrgSize", "Industry", "WorkSetting", "TechBudget", "AISentiment", "ICorPM"]:
    if c in raw:
        s = raw[c].dropna().astype(str); rows.append((c, s.str.startswith(junk).mean()))
J = pd.DataFrame(rows, columns=["column", "junk_share"]).sort_values("junk_share")
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(J.column, J.junk_share, color="#c44e52")
for i, v in enumerate(J.junk_share): ax.text(v, i, f" {100*v:.1f}%", va="center")
ax.set_xlabel("share of answers that are 'prefer not to say', 'I don't know' or 'other'"); ax.set_title("Non-answers hiding inside answered columns")
rep.fig(fig, "junk_codes", f"The worst column for non-answers is {J.column.iloc[-1]} at {100*J.junk_share.iloc[-1]:.1f}% of its answers. These codes will become 'missing', not a category, so they do not look like a real group in a chart.", SEC)

# %% [markdown]
# ## 5. Pay: two columns, many currencies
# **Why:** pay is the target of the first half of the study. `Compensation` is what the person typed in their own currency; `ConvertedCompYearly` is Stack Overflow's dollar version. I check both, then check how the conversion behaves.

# %%
has = d[(d.comp > 0) & d.usd.notna()]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
axs[0].hist(np.log10(has.comp.clip(lower=1)), bins=60, color="#dd8452"); axs[0].set_title("As typed (mixed currencies)"); axs[0].set_xlabel("log10 of Compensation")
axs[1].hist(np.log10(has.usd.clip(lower=1)), bins=60, color="#4c72b0"); axs[1].set_title("Converted to US dollars per year"); axs[1].set_xlabel("log10 of ConvertedCompYearly")
axs[0].set_ylabel("people")
rep.fig(fig, "pay_typed_vs_usd", f"Typed pay spans {has.comp.min():,.0f} to {has.comp.max():,.0f} because currencies differ, while the dollar column runs {has.usd.min():,.0f} to {has.usd.max():,.0f}. The dollar column has a median of {has.usd.median():,.0f}. A few tiny and giant values remain on both sides, so I need rules (notebook 01).", SEC)

# %%
cc = d.cur.value_counts().head(14)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(cc.index, cc.values / d.cur.notna().sum(), color="#4c72b0")
ax.set_ylabel("share of rows with a currency"); ax.set_title("Which currencies do people report in?")
nonusd = 1 - (d.cur == "USD").sum() / d.cur.notna().sum()
rep.fig(fig, "currency_mix", f"{pct(nonusd)} of respondents who named a currency did not use US dollars; the top three currencies ({', '.join(cc.index[:3])}) cover {pct(cc.iloc[:3].sum() / d.cur.notna().sum())}. Pay has to be compared in one currency or the country effect would be a currency effect.", SEC)

# %%
xr, g = D.fx_audit(d)
top8 = g.head(8).index.tolist(); xr8 = xr[xr.cur.isin(top8)].copy(); xr8["rel"] = xr8.rate / xr8.groupby("cur").rate.transform("median") - 1
fig, ax = plt.subplots(figsize=(9, 3.8)); sns.stripplot(data=xr8, x="cur", y="rel", size=2, alpha=.4, order=top8, ax=ax, color="#4c72b0")
ax.set_ylim(-0.3, 0.3); ax.set_ylabel("rate vs the currency's median rate"); ax.set_xlabel(""); ax.set_title("Does the dollar conversion use one fixed rate per currency?")
off = xr.off.mean()
rep.fig(fig, "fx_rate_consistency", f"For the 8 biggest currencies the converted value equals typed pay times one rate for {100 * (1 - xr8.off.mean()):.2f}% of rows ({int(xr8.off.sum())} of {len(xr8):,} are off). {xr.off.sum()} rows ({100*off:.2f}% of all with pay) sit off that line by more than 2%, so the dollar column is almost a pure unit change and I can trust it as a target after I remove the odd rows.", SEC)

# %%
offrows = xr[xr.off]; fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(np.log10(xr.comp.clip(lower=0.5)), bins=50, alpha=.5, label="on the rate line", color="#4c72b0"); ax.hist(np.log10(offrows.comp.clip(lower=0.5)), bins=50, alpha=.8, label="off the line", color="#c44e52")
ax.set_xlabel("log10 of typed Compensation"); ax.set_ylabel("rows"); ax.legend(); ax.set_title("The rows that break the conversion")
rep.fig(fig, "fx_off_rows", f"The rows that break the conversion have a median typed pay of {offrows.comp.median():,.0f} (on-line rows: {xr[~xr.off].comp.median():,.0f}). {pct((offrows.comp < 1000).mean() if len(offrows) else 0)} of them typed less than 1,000, which looks like a rounding effect of the converter on tiny numbers.", SEC)
rep.result("rows off the fixed-rate line %", round(100 * off, 3))

# %% [markdown]
# ## 6. Experience: heaping and impossibility
# **Why:** years of coding and years of work are typed numbers. I check for round-number spikes and for people who worked longer than their age allows.

# %%
y = d.yrs.dropna().round().astype(int); y = y[(y >= 1) & (y <= 50)]; vc = y.value_counts().sort_index()
expected = vc.rolling(5, center=True, min_periods=2).mean()
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.bar(vc.index, vc.values, color="#4c72b0"); ax.plot(expected.index, expected.values, color="k", lw=1, label="local average")
ax.set_xlabel("years coding (as typed)"); ax.set_ylabel("people"); ax.legend(); ax.set_title("Years coding, one bar per year")
spike = float(vc.reindex([5, 10, 15, 20, 25, 30]).mean() / expected.reindex([5, 10, 15, 20, 25, 30]).mean())
rep.fig(fig, "years_heaping", f"Round years (5, 10, 15, 20, 25, 30) hold {spike:.2f} times as many people as the surrounding years. Experience is a rounded self-estimate, so a model should treat it as a smooth trend, not a precise number.", SEC)

# %%
imp = d[(d.exp > d.age_hi - 14)]
fig, ax = plt.subplots(figsize=(7.5, 4.2)); ok = d.dropna(subset=["exp", "age_mid"]); ax.scatter(ok.age_mid, ok.exp, s=3, alpha=.15, color="#4c72b0")
ax.scatter(imp.age_mid, imp.exp, s=8, color="#c44e52", label="work years above age minus 14"); ax.plot([14, 70], [0, 56], "k--", lw=1)
ax.set_xlabel("age (middle of the age band)"); ax.set_ylabel("years of work experience"); ax.legend(loc="upper left"); ax.set_title("Can they really have worked that long?")
rep.fig(fig, "experience_vs_age", f"{len(imp)} people ({100*len(imp)/max(len(ok),1):.1f}% of those with both answers) claim more work years than their age band allows. The largest claim is {d.exp.max():.0f} years. I will drop those rows from pay work because one of the two answers is wrong and I cannot tell which.", SEC)
rep.result("impossible experience rows", int(len(imp)))

# %% [markdown]
# ## 7. Who is in the sample?
# **Why:** the survey is open to anyone who finds it, so the group is self-selected. Before modelling I look at who is in the room.

# %%
cn = d.country.value_counts(); cum = cn.cumsum() / cn.sum()
fig, ax = plt.subplots(figsize=(9, 4.2)); t = cn.head(15); ax.barh(t.index[::-1], t.values[::-1] / cn.sum(), color="#4c72b0")
ax.set_xlabel("share of all respondents"); ax.set_title("Top 15 countries in the sample")
rep.fig(fig, "country_mix", f"{cn.index[0]} supplies {pct(cn.iloc[0] / cn.sum())} of all respondents and the top 5 countries supply {pct(cum.iloc[4])}. There are {len(cn)} countries in total and {int((cn < 20).sum())} of them have fewer than 20 people, which is why country effects need shrinkage later.", SEC)
rep.result("countries", int(len(cn)))

# %%
ag = raw.Age.value_counts(); order = [a for a in sorted(ag.index, key=lambda s: D.parse_range_mid(s)[0] if D.parse_range_mid(s)[0] == D.parse_range_mid(s)[0] else 99)]
gd = d.gender.value_counts(normalize=True)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6)); axs[0].bar([o.replace(" years old", "").replace(" years or older", "+").replace(" years", "").replace("Prefer not to say", "no answer") for o in order], ag[order] / ag.sum(), color="#4c72b0"); axs[0].tick_params(axis="x", rotation=45); axs[0].set_title("Age band"); axs[0].set_ylabel("share")
axs[1].bar(gd.index, gd.values, color="#55a868"); axs[1].set_title("Gender (as answered)")
rep.fig(fig, "age_gender", f"The biggest age band is {order[int(np.argmax(ag[order].values))]} at {pct(ag.max() / ag.sum())}. {pct(gd.get('man', 0))} of respondents say 'Man' and {pct(gd.get('woman', 0))} say 'Woman'. A self-selected sample this lopsided can describe developers who answer surveys, and it should not be read as all developers.", SEC)

# %%
js = d.jobsat.dropna().astype(int).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(js.index, js.values / js.sum(), color="#8172b2"); ax.set_xticks(range(0, 11))
ax.set_xlabel("job satisfaction (0 = lowest, 10 = highest)"); ax.set_ylabel("share"); ax.set_title("How happy are people at work?")
rep.fig(fig, "jobsat_dist", f"The most common answer is {int(js.idxmax())} out of 10 ({pct(js.max() / js.sum())}); the average is {d.jobsat.mean():.2f}. Only {pct((d.jobsat <= 3).sum() / d.jobsat.notna().sum())} give 3 or less, so the scale is squeezed into its top half and differences between groups will be small.", SEC)
rep.result("mean job satisfaction (all answers)", float(d.jobsat.mean()))

# %% [markdown]
# ## What I take into part 1
# * Pay needs rules for units, tiny values, giant values and impossible experience.
# * Blank pay is not random: part 1 measures who answers it and corrects for it.
# * Country has many tiny groups, so effects need shrinkage.
# * Multi-select cells become 0/1 columns, with unanswered kept as unknown.
# * The sample is self-selected, so every claim is about "people who answered", with ranges.
print(rep.count(), "figures so far")
