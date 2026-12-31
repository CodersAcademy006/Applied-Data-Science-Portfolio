# %% [markdown]
# # US hospital patient ratings, part 0: what we have
#
# **The question of this whole study:** when patients rate a hospital, are they rating the *hospital*, or the kind of place it is (its type, owner, state, size)? And how much of the rating we see is just luck of which patients answered the survey?
#
# **Where the data comes from.** CMS (the US Medicare agency) runs a survey called **HCAHPS** (say "H-caps") with patients who just left a hospital. The Kaggle dataset `abrambeyer/us-hospital-customer-satisfaction-20162020` (public domain, CC0) holds five yearly files. Each file is "long": one row per hospital and per survey question (about 250,000 rows a year). `get_data.py` turns this into one row per hospital and year (23,928 rows, 4,944 hospitals).
#
# **The number we study** is the share of patients who gave the hospital a **9 or 10 out of 10** ("top box"). I call it `top`. A hospital with `top = 72` means 72 out of 100 surveyed patients gave a 9 or 10.
#
# **Sealed parts (set here, opened only in notebook 3):** a random 20% of hospitals is locked away for good, and every hospital's 2020 row is locked away too. Everything in notebooks 0 to 2 uses only the other 80% of hospitals, years 2016 to 2019.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, Results
import hc
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9962b"
S = "0. What we have"
d = hc.load()
dev, sealed, exam = hc.split(d)
R["hospital-year rows"] = len(d); R["hospitals"] = int(d.fid.nunique())
R["development hospitals"] = int(dev.fid.nunique()); R["sealed hospitals"] = int(sealed.fid.nunique())
print("smoke run" if SMOKE else "full run", len(d), "rows")

# %% [markdown]
# ## 1. Size of the files and the shape we use
# The raw file stays long on purpose in the download, but one row per hospital and year is what every later step needs. The figure below counts hospitals per year and how many of them have a usable `top` score.

# %%
g = d.groupby("year").agg(h=("fid", "nunique"), t=("has_target", "sum"))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(g.index - .2, g.h, .4, color=GREY, label="hospitals in the file"); ax.bar(g.index + .2, g.t, .4, color=BLUE, label="with a usable top score")
ax.set_xlabel("file year"); ax.set_ylabel("hospitals"); ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01))
share = g.t.sum() / g.h.sum(); R["share of hospital-years with a top score"] = share
rep.fig(fig, "hospitals_per_year", f"Each year lists about {int(g.h.mean()):,} hospitals but only {share*100:.0f}% of hospital-years have a top score, the rest are mostly small, critical access or children's hospitals.", S)

# %% [markdown]
# ## 2. When were the patients surveyed?
# The year in the file name is the year CMS *published* the numbers. The patients behind them were discharged earlier, and the windows are not the same length each year. This matters: two files whose windows overlap contain some of the **same patients**.

# %%
w = d.groupby("year").agg(s=("start", lambda x: x.mode()[0]), e=("end", lambda x: x.mode()[0]))
fig, ax = plt.subplots(figsize=(8, 3.4))
for i, (y, r) in enumerate(w.iterrows()):
    ax.barh(i, (r.e - r.s).days, left=r.s.toordinal(), color=BLUE if y < 2020 else RED, height=.55)
    ax.text(r.e.toordinal() + 10, i, f"{r.s:%b %Y} to {r.e:%b %Y}", va="center", color="black", fontsize=8)
ax.set_yticks(range(len(w))); ax.set_yticklabels(w.index); ax.invert_yaxis(); ax.grid(axis="y", alpha=0)
ticks = [pd.Timestamp(f"{y}-01-01").toordinal() for y in range(2015, 2020)]
ax.set_xticks(ticks); ax.set_xticklabels(range(2015, 2020)); ax.set_xlim(pd.Timestamp("2015-01-01").toordinal(), pd.Timestamp("2020-06-30").toordinal()); ax.set_xlabel("discharge date of the surveyed patients")
ov = {}
yrs = list(w.index)
for a, b in zip(yrs[:-1], yrs[1:]):
    ov[f"{a}-{b}"] = max(0, (min(w.e[a], w.e[b]) - max(w.s[a], w.s[b])).days)
R["window overlap days (consecutive files)"] = ov
rep.fig(fig, "survey_windows", "Consecutive files overlap in survey window by " + ", ".join(f"{k}: {v} days" for k, v in ov.items()) + f". The 2020 file reuses {ov['2019-2020']/((w.e[2019]-w.s[2019]).days+1)*100:.0f}% of the 2019 window.", S)

# %% [markdown]
# ## 3. Do hospitals appear in every year?

# %%
pan = d.groupby("fid").year.nunique().value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6.5, 3.4)); ax.bar(pan.index, pan.values, color=BLUE)
for x, v in pan.items(): ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
ax.set_xlabel("number of the 5 files the hospital appears in"); ax.set_ylabel("hospitals")
R["hospitals in all 5 files"] = int(pan.get(5, 0))
rep.fig(fig, "panel_completeness", f"{pan.get(5,0)/pan.sum()*100:.0f}% of hospitals ({pan.get(5,0):,}) appear in all five files, so most hospitals can be followed through time.", S)

# %% [markdown]
# ## 4. What is missing, and where
# The columns below are checked on the development part only. Missing `top` is not random: the figures after this one show who is left out (children's hospitals, small critical access hospitals).

# %%
cols = ["top", "star", "n", "resp", "recommend", "pain", "discharge", "mortality", "safety", "readmit", "effective", "timely", "imaging"]
mis = dev[cols].isna().mean().sort_values()
fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(mis.index, mis.values * 100, color=[RED if v > .5 else BLUE for v in mis.values]); ax.set_xlabel("% of development rows missing")
ax.grid(axis="y", alpha=0)
rep.fig(fig, "missing_by_column", f"The target `top` is missing in {mis['top']*100:.0f}% of rows; the CMS quality comparisons are missing in {mis[['mortality','safety','readmit','effective','timely','imaging']].min()*100:.0f}% to {mis[['mortality','safety','readmit','effective','timely','imaging']].max()*100:.0f}% of rows.", S)

# %%
a = dev.groupby("htype", observed=True).has_target.mean() * 100
b = dev.groupby("own_group", observed=True).has_target.mean() * 100
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
ax[0].bar(a.index.astype(str), a.values, color=BLUE); ax[0].set_title("by hospital type"); ax[0].set_ylabel("% of hospital-years with a top score")
ax[1].bar(b.index.astype(str), b.values, color=GREEN); ax[1].set_title("by owner")
for x in ax: x.tick_params(axis="x", labelsize=8)
R["children's hospitals with a top score %"] = float(a.get("Childrens", np.nan))
rep.fig(fig, "who_has_target", f"Children's hospitals have a top score in {a.get('Childrens', np.nan):.0f}% of rows (so they drop out of every model here), critical access hospitals in {a.get('Critical Access Hospitals'):.0f}% and big acute care hospitals in {a.get('Acute Care Hospitals'):.0f}%.", S)

# %% [markdown]
# ## 5. How many patients answered?
# The number of completed surveys decides how noisy a hospital's percentage is. A hospital with 40 answers can swing by 15 points from luck alone.

# %%
t = dev.dropna(subset=["top"])
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(np.log10(t.n), bins=45, color=BLUE)
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)   # head room for the three numbers
for q, c in [(0.1, RED), (.5, GOLD), (.9, GREEN)]:
    v = t.n.quantile(q); ax.axvline(np.log10(v), color=c, ls="--"); ax.text(np.log10(v), ax.get_ylim()[1] * .92, f" {int(v)}", color=c)
ax.set_xticks([1.5, 2, 2.5, 3, 3.5, 4]); ax.set_xticklabels(["32", "100", "316", "1,000", "3,162", "10,000"]); ax.set_xlabel("completed surveys behind one hospital-year (log scale)"); ax.set_ylabel("hospital-years")
R["median surveys per hospital-year"] = float(t.n.median()); R["10th percentile surveys"] = float(t.n.quantile(.1)); R["90th percentile surveys"] = float(t.n.quantile(.9))
rep.fig(fig, "surveys_per_hospital", f"The median hospital-year has {int(t.n.median())} completed surveys, the smallest 10% have {int(t.n.quantile(.1))} or fewer and the largest 10% have {int(t.n.quantile(.9)):,} or more.", S)

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
for ty, c in [("Acute Care Hospitals", BLUE), ("Critical Access Hospitals", RED)]:
    x = t[t.htype == ty].resp.dropna(); ax.hist(x, bins=40, alpha=.6, color=c, label=ty, density=True)
ax.set_xlabel("survey response rate (%)"); ax.set_ylabel("density"); ax.legend(frameon=False)
m1, m2 = t[t.htype == "Acute Care Hospitals"].resp.median(), t[t.htype == "Critical Access Hospitals"].resp.median()
rep.fig(fig, "response_rate", f"Few surveyed patients answer: the median response rate is {m1:.0f}% in acute care and {m2:.0f}% in critical access hospitals.", S)

# %% [markdown]
# ## 6. Who the hospitals are

# %%
hh = dev.drop_duplicates("fid")
st = hh.state.value_counts().head(15)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
ax[0].barh(st.index.astype(str)[::-1], st.values[::-1], color=BLUE); ax[0].set_title("15 biggest states by hospitals"); ax[0].grid(axis="y", alpha=0)
ow = hh.own.value_counts()
ax[1].barh(ow.index.astype(str)[::-1], ow.values[::-1], color=GREEN); ax[1].set_title("owner"); ax[1].grid(axis="y", alpha=0); ax[1].tick_params(axis="y", labelsize=7)
R["states or territories"] = int(hh.state.nunique())
rep.fig(fig, "states_and_owners", f"The file covers {hh.state.nunique()} states and territories; {st.index[0]} has the most hospitals ({st.iloc[0]}), and {ow.index[0]} is the most common owner type ({ow.iloc[0]/len(hh)*100:.0f}% of hospitals).", S)

# %% [markdown]
# ## 7. The sealed split
# I picked 20% of hospitals at random (fixed seed) and locked all their rows. I also lock every hospital's 2020 row, so the final exam asks two questions: "can you predict a hospital you never saw?" and "can you predict a later year of a hospital you know?"

# %%
cnt = pd.DataFrame({"development hospitals": dev.groupby("year").size(), "sealed hospitals": sealed.groupby("year").size()}).fillna(0)
cnt.loc[2020] = [(exam.fid.isin(dev.fid)).sum(), (exam.fid.isin(sealed.fid)).sum()]
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar(cnt.index, cnt.iloc[:, 0], color=BLUE, label="development hospitals"); ax.bar(cnt.index, cnt.iloc[:, 1], bottom=cnt.iloc[:, 0], color=RED, label="sealed hospitals")
ax.axvspan(2019.5, 2020.5, color=GOLD, alpha=.2, label="2020 locked for everyone"); ax.set_ylabel("hospital-year rows"); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.1))
R["sealed share of hospitals"] = hc.SEALED_SHARE
rep.fig(fig, "sealed_split", f"{sealed.fid.nunique():,} of {d.fid.nunique():,} hospitals ({sealed.fid.nunique()/d.fid.nunique()*100:.0f}%) are sealed for good, and all {len(exam):,} rows of 2020 are sealed too.", S)

# %% [markdown]
# ## 8. First look at the target, by year (development only)

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for y, c in zip(range(2016, 2020), plt.cm.Blues(np.linspace(.4, 1, 4))):
    ax.hist(dev[dev.year == y].top.dropna(), bins=np.arange(20, 101, 2), histtype="step", color=c, lw=1.8, label=str(y), density=True)
ax.set_xlabel("percent of patients giving a 9 or 10"); ax.set_ylabel("density"); ax.legend(frameon=False)
m = dev.groupby("year").top.agg(["mean", "std"])
R["top mean 2016"] = float(m.loc[2016, "mean"]); R["top mean 2019"] = float(m.loc[2019, "mean"]); R["top spread (sd) overall"] = float(dev.top.std())
rep.fig(fig, "target_by_year", f"The share of 9 and 10 ratings averages {m.loc[2016,'mean']:.1f}% in 2016 and {m.loc[2019,'mean']:.1f}% in 2019 with a spread (standard deviation) of about {dev.top.std():.1f} points, so hospitals differ far more than years do.", S)
print(rep.count(), "figures")
