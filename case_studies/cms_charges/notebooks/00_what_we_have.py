# %% [markdown]
# # Hospital bills, part 0: what is actually in this file?
#
# **The question.** Two hospitals treat the same kind of patient for the same procedure. One sends a bill for 15,000 dollars. The other sends a bill for 90,000 dollars. Where does a gap like that come from? Is it the procedure, the state, or the hospital itself?
#
# **The data.** The US Medicare programme (health cover for people over 65) publishes, for each hospital and each of 100 common inpatient procedure groups called **DRGs** (diagnosis related groups), three average money amounts: what the hospital **billed** ("average covered charges"), what Medicare and the patient **together paid** ("average total payments") and what **Medicare alone** paid. The file is on OpenML as dataset 42130 (`medical_charges`), it is public domain (CC0) and it holds 163,065 rows. One row = one hospital billing one DRG during one year (US fiscal year 2011).
#
# **What is different about this study.** The usual public notebook makes bar charts of the priciest DRGs and states and maybe fits a regression of charge on DRG and state. This study asks a sharper question: **how much of the price gap is a habit of the hospital, and how quickly can that habit be learned?** Concretely: (1) split the variation in billed price into a procedure part, a state part, a regional part and a hospital part, with two different methods; (2) test it on hospitals the model has never seen; (3) show a curve of how many of a new hospital's other DRG prices you need to see before you can guess the rest. Nothing is modelled in this notebook. It only looks.
#
# **Plain-word glossary.** *DRG*: a bundle of hospital stays that are treated as one price group (for example "heart failure with a major complication"). *Covered charges*: the price list amount the hospital bills, before any discount. *Total payments*: what was actually paid for the stay. *Log*: we take the natural logarithm of money so that "twice as much" is the same distance everywhere on the scale. *Held-out hospital*: a hospital whose rows are all kept out of model building.
#
# **A note on the sealed exam.** Before looking at anything I set aside 20% of the hospitals (chosen at random, fixed seed). Every plot in notebooks 0 to 2 uses the other 80% (the development hospitals). Notebook 3 opens the exam once.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict
from data import load_raw, prepare, split
PROJ, OUT = paths(HERE)
rep = Report(OUT)
BLUE, RED, GREY, GREEN = "#3b6e8f", "#c0504d", "#8c8c8c", "#5b8c5a"
raw = load_raw(); d = prepare(raw); dev, ex = split(d)
print("smoke run" if SMOKE else "full run", "| raw rows", len(raw), "| development rows", len(dev), "| exam rows (not looked at)", len(ex))
rep.result("rows in file", len(raw)); rep.result("hospitals in file", int(d.pid.nunique())); rep.result("DRGs", int(d.drg_code.nunique()))
rep.result("development hospitals", int(dev.pid.nunique())); rep.result("exam hospitals", int(ex.pid.nunique()))
rep.result("states (incl. DC)", int(d.state.nunique())); rep.result("hospital referral regions", int(d.hrr.nunique()))

# %% [markdown]
# ## 1. Ten real rows
# **Why:** charts hide odd values, so I start by looking at actual rows. These are from the development hospitals.

# %%
pd.set_option("display.width", 220)
show = dev.sample(10, random_state=1)[["drg_code", "drg_text", "name", "city", "state", "n", "chg", "pay", "mcare"]].copy()
show["drg_text"] = show.drg_text.str[:28]; show["name"] = show.name.str[:26]
show.columns = ["DRG", "procedure group", "hospital", "city", "state", "discharges", "billed", "total paid", "Medicare paid"]
show[["billed", "total paid", "Medicare paid"]] = show[["billed", "total paid", "Medicare paid"]].round(0).astype(int)
fig, ax = plt.subplots(figsize=(12, 3.6)); ax.axis("off")
t = ax.table(cellText=show.values, colLabels=list(show.columns), loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(7); t.auto_set_column_width(list(range(len(show.columns)))); t.scale(1, 1.35)
rep.fig(fig, "raw_rows", f"Ten raw development rows out of {len(dev):,}. Each row is one hospital billing one DRG: how many patients (discharges), what the hospital billed on average, and what was paid in total and by Medicare alone, all in dollars per patient.", "0. What we have")
show

# %% [markdown]
# ## 2. How the table is shaped
# **Why:** the file is a hospital by DRG table with holes. Hospitals only appear for DRGs they treated often enough, because CMS hides any hospital-DRG pair with 10 or fewer discharges (privacy). So a small hospital has few rows.

# %%
per_h = dev.groupby("pid").size(); per_drg = dev.groupby("drg_code").pid.nunique()
rep.result("median DRGs per hospital (dev)", float(per_h.median())); rep.result("min discharges in a row", int(raw.total_discharges.min()))
fig, ax = plt.subplots(figsize=(8, 4)); ax.hist(per_h, bins=40, color=BLUE)
ax.axvline(per_h.median(), color=RED, ls="--"); ax.set_xlabel("DRGs reported by one hospital"); ax.set_ylabel("hospitals")
rep.fig(fig, "drgs_per_hospital", f"A typical development hospital reports {per_h.median():.0f} of the 100 DRGs; {int((per_h <= 5).sum())} hospitals report five or fewer and {int((per_h >= 90).sum())} report 90 or more. The red line is the median.", "0. What we have")
fig, ax = plt.subplots(figsize=(8, 4)); ax.hist(per_drg, bins=30, color=GREEN)
ax.set_xlabel("hospitals reporting one DRG"); ax.set_ylabel("DRGs")
rep.fig(fig, "hospitals_per_drg", f"The most common DRG appears in {per_drg.max():,} development hospitals and the rarest in {per_drg.min():,}. Rare DRGs have fewer hospitals to learn from.", "0. What we have")
print(per_h.describe().round(1).to_string())

# %%
nstate = dev.groupby("state").pid.nunique().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(11, 4)); ax.bar(nstate.index, nstate.values, color=BLUE); ax.tick_params(axis="x", labelsize=7, rotation=90)
ax.set_ylabel("development hospitals")
rep.fig(fig, "hospitals_per_state", f"{nstate.index[0]} has the most development hospitals ({nstate.iloc[0]}) and {nstate.index[-1]} the fewest ({nstate.iloc[-1]}). State-level averages for small states rest on very few hospitals.", "0. What we have")
nhrr = dev.groupby("hrr").pid.nunique()
fig, ax = plt.subplots(figsize=(8, 4)); ax.hist(nhrr, bins=range(1, int(nhrr.max()) + 2, 2), color=GREEN)
ax.set_xlabel("development hospitals in one referral region (HRR)"); ax.set_ylabel("regions")
rep.fig(fig, "hospitals_per_hrr", f"A hospital referral region (a Dartmouth Atlas area around a big hospital) holds a median of {nhrr.median():.0f} development hospitals; {int((nhrr == 1).sum())} regions have just one, so a region average there is that hospital alone.", "0. What we have")

# %% [markdown]
# ## 3. The three money columns
# **Why:** billed price, total payment and Medicare payment are different things. The billed price is a list price set by the hospital. The payments are what really changes hands. Looking at their shapes first tells us which one the hospital controls.

# %%
bins = np.linspace(np.log10(dev[["chg", "pay", "mcare"]].min().min()), np.log10(dev[["chg", "pay", "mcare"]].max().max()), 70)
fig, ax = plt.subplots(figsize=(9, 4.2))
for c, lab, col in [("chg", "billed (covered charges)", RED), ("pay", "total paid", BLUE), ("mcare", "Medicare paid", GREEN)]:
    ax.hist(np.log10(dev[c]), bins=bins, alpha=.55, color=col, label=lab)
ax.set_xlabel("dollars per patient, log10 scale (3 = 1,000; 4 = 10,000; 5 = 100,000)"); ax.set_ylabel("rows"); ax.legend()
sd = {c: dev[c].map(np.log).std() for c in ["chg", "pay", "mcare"]}
for c in sd: rep.result(f"sd of log {c} (dev)", sd[c])
rep.fig(fig, "three_money_columns", f"The billed amount is spread much wider than the amounts paid. The standard deviation of log billed is {sd['chg']:.2f} against {sd['pay']:.2f} for total paid and {sd['mcare']:.2f} for Medicare paid.", "0. What we have")
fig, ax = plt.subplots(figsize=(6.5, 5.5)); hb = ax.hexbin(dev.pay, dev.chg, gridsize=70, xscale="log", yscale="log", mincnt=1, cmap="Blues", bins="log")
lim = [dev.pay.min(), dev.pay.max()]; ax.plot(lim, lim, color=RED, lw=1, label="billed = paid")
ax.set_xlabel("average total paid (dollars, log axis)"); ax.set_ylabel("average billed (dollars, log axis)"); ax.legend(); fig.colorbar(hb, label="rows (log)")
corr = np.corrcoef(dev.log_pay, dev.log_chg)[0, 1]; rep.result("corr of log billed and log paid (dev)", corr)
rep.fig(fig, "billed_vs_paid", f"Billed amounts sit almost always above paid amounts (the red line is billed = paid; {(dev.chg < dev.pay).mean():.2%} of rows fall below it). Across all rows the correlation of the two logs is {corr:.2f}.", "0. What we have")

# %%
mk = dev.chg / dev.pay
rep.result("median markup (billed / paid) dev", float(mk.median())); rep.result("p10 markup", float(mk.quantile(.1))); rep.result("p90 markup", float(mk.quantile(.9)))
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.hist(mk.clip(upper=20), bins=80, color=BLUE)
ax.axvline(mk.median(), color=RED, ls="--"); ax.set_xlabel("markup = billed / total paid (clipped at 20)"); ax.set_ylabel("rows")
rep.fig(fig, "markup_distribution", f"The typical row is billed {mk.median():.1f} times what is paid. The 10th percentile is {mk.quantile(.1):.1f} times and the 90th is {mk.quantile(.9):.1f} times, so the markup itself varies by a factor of {mk.quantile(.9)/mk.quantile(.1):.1f} between a low and a high row.", "0. What we have")
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.hist(np.log10(dev.n), bins=50, color=GREEN)
ax.set_xlabel("discharges in the row, log10 scale (1 = 10, 2 = 100)"); ax.set_ylabel("rows")
rep.fig(fig, "discharges_distribution", f"Rows are built on a median of {dev.n.median():.0f} discharges; the smallest allowed is {dev.n.min()} (CMS hides rows of ten or fewer) and the largest is {dev.n.max():,}. Averages on few discharges are noisier.", "0. What we have")

# %% [markdown]
# ## 4. What the 100 DRGs are
# **Why:** a DRG name carries information (surgery or medicine, with or without complications). I tag each DRG with a body-system family and whether it is a procedure, using words in its name. This is my own rough tagging, so I show it in full.

# %%
fam = d.drop_duplicates("drg_code").groupby("family").agg(drgs=("drg_code", "size"), surgical=("surgical", "sum"))
fam_rows = dev.groupby("family").size()
fig, axs = plt.subplots(1, 2, figsize=(11, 4)); fam.drgs.sort_values().plot.barh(ax=axs[0], color=BLUE); axs[0].set_xlabel("DRGs in the family")
(fam_rows / fam_rows.sum()).reindex(fam.drgs.sort_values().index).plot.barh(ax=axs[1], color=GREEN); axs[1].set_xlabel("share of development rows"); axs[1].set_ylabel("")
rep.fig(fig, "family_sizes", f"My tagging gives {len(fam)} families. '{fam.drgs.idxmax()}' has the most DRGs ({fam.drgs.max()}) and '{fam_rows.idxmax()}' has the most rows ({fam_rows.max()/fam_rows.sum():.0%} of the total). {int(fam.surgical.sum())} of 100 DRGs are tagged as procedures.", "0. What we have")
med = dev.groupby("drg_code").agg(chg=("chg", "median"), pay=("pay", "median"), fam=("family", "first"))
fig, ax = plt.subplots(figsize=(7, 5.5))
for f_, g in med.groupby("fam"): ax.scatter(g.pay, g.chg, label=f_, s=26)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("median total paid for the DRG (dollars)"); ax.set_ylabel("median billed for the DRG (dollars)"); ax.legend(fontsize=7)
c2 = np.corrcoef(np.log(med.pay), np.log(med.chg))[0, 1]; rep.result("corr of DRG median billed vs paid (log)", c2)
rep.fig(fig, "drg_median_billed_vs_paid", f"Between DRGs, the median billed price follows the median paid price closely (correlation of logs {c2:.2f}). A DRG that Medicare pays more for is billed more, as you would expect.", "0. What we have")

# %% [markdown]
# ## 5. Source, licence and caveats
# - **Source:** CMS Medicare Provider Utilization and Payment Data, inpatient file for fiscal year 2011, as redistributed on OpenML (id 42130). Public domain.
# - **Only covers** Medicare fee-for-service patients and the 100 most common DRGs, so it says nothing about private insurance prices.
# - **One year only:** no time trend can be studied here. Any claim about "habit" means habit within this one year.
# - **Averages over patients:** a row averages the bills of all of that hospital's patients in that DRG, so a hospital with a few unusual patients can look odd.
# - **No hospital facts** beyond name, address, state, zip and referral region. No teaching status, ownership or bed count, so the study describes who bills high but cannot fully explain why.

# %%
print({k: v for k, v in rep.res.items()})
