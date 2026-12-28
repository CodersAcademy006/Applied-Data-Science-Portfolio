# %% [markdown]
# # Hospital bills, part 1: audit the file, then test my guesses
#
# **Plan for this notebook.** (1) Check the file for broken or odd rows, because a wrong row can fake a pattern. (2) Write down my guesses about why hospital bills differ, with a number attached to each, **before** testing any of them. (3) Test each guess and print a verdict that is computed from the numbers, so the words cannot drift from the data.
#
# Everything here uses the **development hospitals only**. The exam hospitals stay sealed until notebook 3.
#
# **Key objects, in plain words.**
# - `e` (the *DRG-adjusted bill*): the log of what a hospital billed for a DRG, minus the average log bill for that DRG across the development hospitals. It is positive when the hospital bills more than usual for that procedure group. Because it is a log, 0.69 means "twice the usual" and -0.69 means "half the usual".
# - **Hospital habit** `b`: the average of `e` over all DRGs a hospital reports. One number per hospital that says "this hospital bills about exp(b) times the usual".

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict
from data import load_raw, prepare, split
from models import adj_r2_fixed_effects, drg_means
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = rep.res
def vd(h, guess, ok, why):
    rep.result(h + " verdict", "RIGHT" if ok else "WRONG"); rep.result(h + " why", why); verdict(guess, ok, why)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5b8c5a", "#c9a227"
d = prepare(load_raw()); dev, ex = split(d); del ex
dev["hs"] = dev.state + "|" + dev.hrr
mu = {c: dev.groupby("drg_code")[c].mean() for c in ["log_chg", "log_pay", "log_mcare", "log_markup"]}
dev["e"] = dev.log_chg - dev.drg_code.map(mu["log_chg"]); dev["e_pay"] = dev.log_pay - dev.drg_code.map(mu["log_pay"])
hab = dev.groupby("pid").agg(b=("e", "mean"), b_pay=("e_pay", "mean"), n_drgs=("e", "size"), disch=("n", "sum"), state=("state", "first"), hrr=("hs", "first"), name=("name", "first"))
print("development rows", len(dev), "hospitals", len(hab))

# %% [markdown]
# ## 1. Audit
# ### 1a. Holes and repeats

# %%
miss = dev[["chg", "pay", "mcare", "n", "state", "hrr", "zip"]].isna().sum()
dup = int(dev.duplicated(["pid", "drg_code"]).sum())
pay_lt_mc = int((dev.pay < dev.mcare).sum()); chg_lt_pay = int((dev.chg < dev.pay).sum())
rep.result("missing cells (dev)", int(miss.sum())); rep.result("repeated hospital-DRG rows", dup)
rep.result("rows paid < Medicare paid", pay_lt_mc); rep.result("rows billed < paid", chg_lt_pay)
say(f"Missing cells: **{int(miss.sum())}**. Repeated hospital-DRG pairs: **{dup}**. Rows where total paid is below Medicare-only paid (impossible, since total contains Medicare): **{pay_lt_mc}**. Rows where billed is below total paid: **{chg_lt_pay}** ({chg_lt_pay/len(dev):.2%}).")
fig, ax = plt.subplots(figsize=(7, 3.6))
labels = ["missing cells", "repeated hospital-DRG", "paid < Medicare paid", "billed < paid"]; vals = [int(miss.sum()), dup, pay_lt_mc, chg_lt_pay]
ax.barh(labels, vals, color=[GREEN if v == 0 else RED for v in vals]); ax.set_xlabel("rows affected"); ax.invert_yaxis()
for i, v in enumerate(vals): ax.text(v + 1, i, f"{v}", va="center")
rep.fig(fig, "audit_checks", f"Four sanity checks on {len(dev):,} development rows. Missing cells: {int(miss.sum())}; repeats: {dup}; impossible payment order: {pay_lt_mc}; rows billed below paid: {chg_lt_pay} ({chg_lt_pay/len(dev):.2%}), which is odd but possible when a hospital's list price is below what insurers pay.", "1. Audit")

# %% [markdown]
# ### 1b. Odd values
# **Why:** an average that is wildly off from other hospitals for the same DRG could be a typing slip or a real outlier. I measure each row against its own DRG using a z-score (how many standard deviations from the DRG average).

# %%
z = dev.e / dev.groupby("drg_code").e.transform("std")
big = int((z.abs() > 4).sum()); R_big = dev.loc[z.abs() > 4]
rep.result("rows with |z|>4 inside their DRG", big)
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.hist(z, bins=np.linspace(-6, 8, 100), color=BLUE, density=True)
xs = np.linspace(-6, 8, 200); ax.plot(xs, stats.norm.pdf(xs), color=RED, label="bell curve for comparison"); ax.set_xlabel("z-score of log billed inside its DRG"); ax.legend()
rep.fig(fig, "zscore_within_drg", f"Inside a DRG the log bills are mostly bell shaped but lean right: {big} rows ({big/len(dev):.2%}) lie more than 4 standard deviations away, {int((R_big.e > 0).sum())} of them on the high side. I keep them, because the high rows look like real list prices (see next plot).", "1. Audit")
mk = dev.chg / dev.pay
fig, ax = plt.subplots(figsize=(8, 4.5)); ax.scatter(dev.n, mk, s=2, alpha=.15, color=BLUE)
thr = float(mk.quantile(.999)); hi = dev[mk > thr]; ax.scatter(hi.n, hi.chg / hi.pay, s=8, color=RED, label=f"top 0.1% of markups, above {thr:.1f} ({len(hi)} rows)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("discharges in the row (log axis)"); ax.set_ylabel("billed / paid (log axis)"); ax.legend()
rep.result("markup at the 99.9th percentile", thr); rep.result("rows in the top 0.1% of markups", int(len(hi))); rep.result("hospitals with a top 0.1% markup row", int(hi.pid.nunique()))
rep.fig(fig, "markup_extremes", f"The highest markups come from many different hospitals, so no single hospital or block of the file produces them: the {len(hi)} rows above the 99.9th percentile (markup {thr:.1f}) belong to {hi.pid.nunique()} hospitals. They occur at every size of row, which points to real list prices.", "1. Audit")

# %% [markdown]
# **A flat line in that plot.** In the plot above many rows sit on a thin horizontal line just above 1 (billed is only about 1.06 times paid). I check who they are.

# %%
near1 = dev[(mk > .98) & (mk < 1.12)]; sc = near1.state.value_counts(); md_share = float(sc.get("MD", 0) / len(near1))
rep.result("rows with billed within 2% below to 12% above paid", int(len(near1))); rep.result("share of those rows in Maryland %", 100 * md_share); rep.result("share of Maryland rows that are near-1 %", float(100 * (near1.state == "MD").sum() / max((dev.state == "MD").sum(), 1)))
fig, ax = plt.subplots(figsize=(8, 3.8)); top = sc.head(8); ax.bar(top.index, top.values, color=[RED if s_ == "MD" else BLUE for s_ in top.index]); ax.set_ylabel("rows with markup between 0.98 and 1.12")
rep.fig(fig, "markup_floor_states", f"{len(near1):,} rows are billed at about the paid amount (markup between 0.98 and 1.12). {100*md_share:.0f}% of them are in Maryland, where {100*(near1.state=='MD').sum()/max((dev.state=='MD').sum(),1):.0f}% of all rows sit on this line. Maryland sets hospital rates by law for all payers, so list price and payment are close by design; this is an outside fact I did not test with this file.", "1. Audit")
nomd = dev[dev.state != "MD"]; a0 = adj_r2_fixed_effects(nomd.log_chg.values, [nomd.drg_code]); a1 = adj_r2_fixed_effects(nomd.log_chg.values, [nomd.drg_code, nomd.state])
rep.result("state share of within-DRG variance without Maryland %", 100 * (a1 - a0) / (1 - a0))
say(f"Check that Maryland does not drive the state result: dropping it, the state still adds **{100*(a1-a0)/(1-a0):.0f}%** of the variation the DRG leaves unexplained (with Maryland the number is in section 3, H4).")

# %% [markdown]
# ### 1c. Names, addresses and ids

# %%
nm = dev.groupby("name").pid.nunique(); addr = dev.groupby(["addr", "zip"]).pid.nunique()
rep.result("hospital names shared by >1 id", int((nm > 1).sum())); rep.result("addresses shared by >1 id", int((addr > 1).sum()))
pre = dev.assign(pre=dev.pid // 10000).groupby("state").pre.nunique()
say(f"Names used by more than one hospital id: **{int((nm>1).sum())}**. Street addresses with more than one id: **{int((addr>1).sum())}**. States whose hospital ids start with more than one prefix: **{int((pre>1).sum())}** of {len(pre)}. Hospital id is the unit I treat as 'a hospital', so a shared name is not a problem.")

# %% [markdown]
# ### 1d. Does a small row mean a noisy row?
# **Why:** a row averages the bills of all patients in a DRG at that hospital. With 11 patients a few unusual bills can move the average; with 500 patients they cannot. If small rows are noisier, models should weigh them less. I measure noise as how far a row is from its hospital's own habit.

# %%
dev["b"] = dev.pid.map(hab.b); dev["dev_from_habit"] = (dev.e - dev.b).abs()
dev["nbin"] = pd.qcut(dev.n, 8, duplicates="drop")
g = dev.groupby("nbin", observed=True).agg(dev_=("dev_from_habit", "median"), n=("n", "median"), rows=("n", "size"))
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(g.n, g.dev_, "o-", color=BLUE); ax.set_xscale("log"); ax.set_xlabel("median discharges in the group of rows (log axis)"); ax.set_ylabel("median |row - hospital habit|")
slope = (g.dev_.iloc[-1] - g.dev_.iloc[0]) / g.dev_.iloc[0]; rep.result("noise change smallest to largest rows %", 100 * slope)
rep.fig(fig, "noise_vs_volume", f"Rows built on more patients sit closer to their hospital's habit: the typical gap is {g.dev_.iloc[0]:.3f} for the smallest group ({g.n.iloc[0]:.0f} discharges) and {g.dev_.iloc[-1]:.3f} for the largest ({g.n.iloc[-1]:.0f}), a change of {100*slope:+.0f}%.", "1. Audit")

# %% [markdown]
# ## 2. Guesses written down before any test
# These are my honest guesses, each with a number so it can be scored right or wrong.
#
# | # | Guess | How it is scored |
# |---|---|---|
# | H1 | The procedure (DRG) explains more than half of all the variation in the log of what is billed. | R squared of DRG dummies above 0.50 |
# | H2 | For the same DRG, hospitals differ far more in what they bill than in what they are paid. | variance of billed inside DRGs at least 3 times the variance of paid |
# | H3 | A hospital has one billing habit: if you split its DRGs into two random halves, the habit measured on one half predicts the other half. | correlation above 0.7 |
# | H4 | The state a hospital sits in matters on top of the procedure. | state adds at least 10% of the variation left after the DRG |
# | H5 | Expensive DRGs carry a smaller markup than cheap ones (a big list price cannot be multiplied as far). | slope of log markup on log payment below 0 |
# | H6 | The habit is the same for operations and for medical stays. | correlation across hospitals above 0.7 |
# | H7 | Hospitals in the same referral region bill alike. | intraclass correlation (share of habit variance that sits between regions) above 0.2 |
# | H8 | Bigger hospitals bill at lower markups (they bargain harder). | Spearman correlation of habit with size below -0.1 |
# | H9 | Hospitals that bill high do not get paid much more by Medicare. | correlation of billing habit with payment habit below 0.3 |
#
# *Honesty note:* while looking at the first rows of the file I had seen that the DRG explains roughly half of the variance, so the H1 threshold of 0.50 was set with that in mind. All other thresholds were written without a look.

# %% [markdown]
# ## 3. Testing the guesses
# ### H1. How much of the bill is the procedure?

# %%
dev["log_pay_"] = dev.log_pay
shares = {}
for lab, col in [("billed", "log_chg"), ("total paid", "log_pay"), ("Medicare paid", "log_mcare"), ("markup (billed/paid)", "log_markup")]:
    shares[lab] = adj_r2_fixed_effects(dev[col].values, [dev.drg_code])
for k, v in shares.items(): rep.result(f"DRG share of variance: {k}", 100 * v)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(list(shares), [100 * v for v in shares.values()], color=[RED, BLUE, GREEN, GOLD]); ax.set_xlabel("% of variance explained by the DRG alone"); ax.invert_yaxis()
for i, v in enumerate(shares.values()): ax.text(100 * v + 1, i, f"{100*v:.0f}%", va="center")
rep.fig(fig, "drg_share_by_measure", f"The procedure alone explains {100*shares['billed']:.0f}% of the variation in billed price, but {100*shares['total paid']:.0f}% of total paid and {100*shares['Medicare paid']:.0f}% of Medicare paid. Only {100*shares['markup (billed/paid)']:.0f}% of the markup is explained by the DRG.", "2. Hypotheses")
vd("H1", "H1: the DRG explains more than half of the billed variation.", shares["billed"] > .5, f"DRG R squared for billed is {shares['billed']:.3f}.")

# %% [markdown]
# ### H2. Same DRG, billed spread against paid spread

# %%
sd = dev.groupby("drg_code").agg(chg=("log_chg", "var"), pay=("log_pay", "var"), mc=("log_mcare", "var"), fam=("family", "first"))
ratio = float((sd.chg / sd.pay).median()); rep.result("median within-DRG variance ratio billed/paid", ratio)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for f_, g in sd.groupby("fam"): ax.scatter(g.pay, g.chg, label=f_, s=26)
m = max(sd.chg.max(), sd.pay.max()); ax.plot([0, m], [0, m], color=GREY, lw=1); ax.plot([0, m / 3], [0, m], color=RED, ls="--", lw=1, label="billed = 3 x paid")
ax.set_xlabel("variance of log paid inside a DRG"); ax.set_ylabel("variance of log billed inside a DRG"); ax.legend(fontsize=7)
rep.fig(fig, "within_drg_variance", f"In the typical DRG, the variance of billed price across hospitals is {ratio:.1f} times the variance of total paid; the ratio is above 3 in {int(((sd.chg/sd.pay)>3).sum())} of 100 DRGs.", "2. Hypotheses")
vd("H2", "H2: billed variance is at least 3 times paid variance inside DRGs.", ratio >= 3, f"median ratio {ratio:.1f}.")
rk = (sd.chg / sd.pay).sort_values()
fig, ax = plt.subplots(figsize=(11, 3.8)); ax.bar(range(100), rk.values, color=BLUE); ax.axhline(3, color=RED, ls="--"); ax.set_xlabel("the 100 DRGs, sorted"); ax.set_ylabel("variance ratio billed / paid")
rep.fig(fig, "variance_ratio_sorted", f"The ratio runs from {rk.iloc[0]:.1f} (DRG {rk.index[0]}) to {rk.iloc[-1]:.1f} (DRG {rk.index[-1]}). The red dashed line marks 3.", "2. Hypotheses")

# %% [markdown]
# ### H3. Is a hospital's habit one stable thing?
# **Method:** for each hospital with at least 10 DRGs, shuffle its DRGs into two halves, compute the habit on each half, and correlate the two across hospitals. Doing it with random halves (different shuffles) gives a range.

# %%
big_h = hab.index[hab.n_drgs >= 10]; sub = dev[dev.pid.isin(big_h)]
def split_half(seed):
    rs = np.random.RandomState(seed); s = sub.assign(h=rs.rand(len(sub)) < .5)
    a = s[s.h].groupby("pid").e.mean(); b = s[~s.h].groupby("pid").e.mean(); i = a.index.intersection(b.index)
    return a[i].values, b[i].values
rs_ = [np.corrcoef(*split_half(s))[0, 1] for s in range(30)]
a, b = split_half(0); r0 = np.corrcoef(a, b)[0, 1]; rep.result("split-half correlation of hospital habit", float(np.mean(rs_)))
rep.result("split-half low", float(np.percentile(rs_, 2.5))); rep.result("split-half high", float(np.percentile(rs_, 97.5)))
fig, ax = plt.subplots(figsize=(5.8, 5.6)); ax.scatter(a, b, s=5, alpha=.35, color=BLUE); lim = [min(a.min(), b.min()), max(a.max(), b.max())]; ax.plot(lim, lim, color=RED, lw=1)
ax.set_xlabel("habit measured on random half A of the DRGs"); ax.set_ylabel("habit measured on random half B")
rep.fig(fig, "habit_split_half", f"Across {len(a):,} hospitals with 10 or more DRGs, the habit measured on one random half of the DRGs correlates {r0:.2f} with the other half (mean over 30 shuffles {np.mean(rs_):.2f}, range {np.percentile(rs_,2.5):.2f} to {np.percentile(rs_,97.5):.2f}).", "2. Hypotheses")
vd("H3", "H3: split-half correlation of habit above 0.7.", np.mean(rs_) > .7, f"mean correlation {np.mean(rs_):.2f}.")
sub2 = hab.assign(bin=pd.cut(hab.n_drgs, [0, 5, 10, 20, 40, 60, 80, 100]))
rows = []
for bn, g in sub2.groupby("bin", observed=True):
    ids = g.index[g.n_drgs >= 2]; s = dev[dev.pid.isin(ids)]; cs = []
    for sd_ in range(8):
        rs = np.random.RandomState(sd_); t = s.assign(h=rs.rand(len(s)) < .5); aa = t[t.h].groupby("pid").e.mean(); bb = t[~t.h].groupby("pid").e.mean(); ii = aa.index.intersection(bb.index)
        if len(ii) > 20: cs.append(np.corrcoef(aa[ii], bb[ii])[0, 1])
    rows.append((str(bn), np.mean(cs) if cs else np.nan, len(ids)))
tb = pd.DataFrame(rows, columns=["bin", "r", "n"])
fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(tb.bin, tb.r, color=GREEN); ax.set_xlabel("DRGs reported by the hospital"); ax.set_ylabel("split-half correlation")
for i, (r_, n_) in enumerate(zip(tb.r, tb.n)): ax.text(i, r_ + .01, f"{r_:.2f}\nn={n_}", ha="center", fontsize=7)
rep.fig(fig, "habit_reliability_by_size", f"A habit read from few DRGs is shaky and one read from many is firm: the split-half correlation goes from {tb.r.iloc[0]:.2f} for hospitals with up to 5 DRGs to {tb.r.iloc[-1]:.2f} for hospitals with 80 or more.", "2. Hypotheses")

# %% [markdown]
# ### H4. How much does the state add?
# **Method:** a ladder of fixed-effect fits (one dummy per level), scored with an adjusted R squared that corrects for the number of dummies. Step 1: DRG. Step 2: add state. Step 3: swap state for region within state (it contains the state). Step 4: swap for the hospital itself. Each step contains the one before it.

# %%
lad = {"DRG": [dev.drg_code], "DRG + state": [dev.drg_code, dev.state], "DRG + region": [dev.drg_code, dev.hs], "DRG + hospital": [dev.drg_code, dev.pid]}
r2 = {k: adj_r2_fixed_effects(dev.log_chg.values, f) for k, f in lad.items()}
for k, v in r2.items(): rep.result(f"adjusted R2 billed: {k}", v)
left = 1 - r2["DRG"]; state_share = (r2["DRG + state"] - r2["DRG"]) / left; hosp_share = (r2["DRG + hospital"] - r2["DRG"]) / left; reg_share = (r2["DRG + region"] - r2["DRG + state"]) / left
rep.result("state share of within-DRG variance %", 100 * state_share); rep.result("region-within-state share of within-DRG variance %", 100 * reg_share); rep.result("hospital share of within-DRG variance % (in-sample)", 100 * hosp_share)
fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(list(r2), [100 * v for v in r2.values()], color=[BLUE, GREEN, GOLD, RED]); ax.set_ylabel("adjusted R squared, %")
for i, v in enumerate(r2.values()): ax.text(i, 100 * v + 1, f"{100*v:.0f}%", ha="center")
rep.fig(fig, "variance_ladder", f"Knowing only the DRG explains {100*r2['DRG']:.0f}% of billed variation. Adding the state brings it to {100*r2['DRG + state']:.0f}%, the region inside the state to {100*r2['DRG + region']:.0f}% and the hospital itself to {100*r2['DRG + hospital']:.0f}%. The hospital step is measured in-sample, so notebook 3 repeats it on unseen hospitals.", "2. Hypotheses")
vd("H4", "H4: the state adds at least 10% of what the DRG leaves unexplained.", state_share >= .10, f"state adds {100*state_share:.0f}% of the left-over variation.")
sm = dev.groupby("state").agg(m=("e", "mean"), sd=("e", "std"), n=("pid", "nunique")).sort_values("m"); sm["se"] = sm.sd / np.sqrt(dev.groupby("state").size())
fig, ax = plt.subplots(figsize=(7.5, 9)); ax.errorbar(sm.m, range(len(sm)), xerr=1.96 * sm.se, fmt="o", color=BLUE, ms=3, lw=1); ax.set_yticks(range(len(sm))); ax.set_yticklabels(sm.index, fontsize=7)
ax.axvline(0, color=RED, ls="--", lw=1); ax.set_xlabel("average DRG-adjusted bill in the state (log; 0.69 = twice the usual)")
rep.result("state spread: highest minus lowest average e", float(sm.m.max() - sm.m.min()))
rep.fig(fig, "state_effects", f"{sm.index[-1]} bills {np.exp(sm.m.iloc[-1]):.2f} times the usual for the same DRG and {sm.index[0]} bills {np.exp(sm.m.iloc[0]):.2f} times, a gap of {np.exp(sm.m.max()-sm.m.min()):.1f}x between the top and the bottom state. Bars are 95% ranges (row-level).", "2. Hypotheses")

# %% [markdown]
# ### H5. Do expensive DRGs carry smaller markups?

# %%
dg = dev.groupby("drg_code").agg(pay=("log_pay", "mean"), mk=("log_markup", "mean"), fam=("family", "first"))
sl, ic, rr, pp, se = stats.linregress(dg.pay, dg.mk); rep.result("slope of DRG markup on DRG payment", sl); rep.result("corr of DRG markup and DRG payment", rr)
fig, ax = plt.subplots(figsize=(7, 5))
for f_, g in dg.groupby("fam"): ax.scatter(np.exp(g.pay), np.exp(g.mk), label=f_, s=28)
xs = np.linspace(dg.pay.min(), dg.pay.max(), 50); ax.plot(np.exp(xs), np.exp(ic + sl * xs), color=RED); ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("average total paid for the DRG (dollars)"); ax.set_ylabel("average billed / paid for the DRG"); ax.legend(fontsize=7)
rep.fig(fig, "markup_vs_drg_price", f"Across the 100 DRGs the markup {'stays flat' if abs(rr) < .1 else ('falls' if sl < 0 else 'rises')} as the payment grows: slope {sl:.3f} in logs (correlation {rr:.2f}). A DRG that is paid ten times more is billed with {np.exp(sl*np.log(10)):.2f} times the markup of the cheaper one.", "2. Hypotheses")
vd("H5", "H5: markup falls as the DRG gets pricier.", sl < 0, f"slope {sl:.2f}, correlation {rr:.2f}.")

# %% [markdown]
# ### H6. One habit for surgery and for medical stays?

# %%
hh = dev.groupby(["pid", "surgical"]).e.agg(["mean", "size"]).unstack(); ok = (hh[("size", True)] >= 3) & (hh[("size", False)] >= 3)
sx, sy = hh.loc[ok, ("mean", True)], hh.loc[ok, ("mean", False)]; r6 = np.corrcoef(sx, sy)[0, 1]; rep.result("corr habit procedures vs medical stays", r6); rep.result("hospitals in surgical/medical test", int(ok.sum()))
fig, ax = plt.subplots(figsize=(5.8, 5.6)); ax.scatter(sx, sy, s=5, alpha=.35, color=BLUE); lim = [min(sx.min(), sy.min()), max(sx.max(), sy.max())]; ax.plot(lim, lim, color=RED, lw=1)
ax.set_xlabel("habit on procedure DRGs (surgery, stents, implants)"); ax.set_ylabel("habit on medical-stay DRGs")
rep.fig(fig, "habit_surgical_vs_medical", f"Across {int(ok.sum()):,} hospitals with at least 3 DRGs of each kind, the habit on procedures correlates {r6:.2f} with the habit on medical stays. The slope of the cloud against the red equal line shows whether procedures are marked up more: procedures average {sx.mean():+.2f} and medical stays {sy.mean():+.2f}.", "2. Hypotheses")
vd("H6", "H6: procedure habit and medical habit correlate above 0.7.", r6 > .7, f"correlation {r6:.2f}.")

# %% [markdown]
# ### H7. Do neighbours bill alike?
# **Method:** intraclass correlation (ICC): the share of the variance of hospital habit that sits between referral regions versus inside them. 0 means regions mean nothing and 1 means all hospitals in a region have the same habit. I use the one-way analysis of variance formula on regions that hold at least 2 hospitals, and resample regions 300 times for a range.

# %%
def icc(df):
    g = df.groupby("hrr").b; k = g.transform("size"); df = df[k >= 2]; grp = df.groupby("hrr").b
    n_i = grp.size().values; N = n_i.sum(); a = len(n_i); gm = df.b.mean(); msb = (n_i * (grp.mean().values - gm) ** 2).sum() / (a - 1)
    msw = ((df.b - grp.transform("mean")) ** 2).sum() / (N - a); n0 = (N - (n_i ** 2).sum() / N) / (a - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)
hb = hab.reset_index(); ic0 = icc(hb); regions = hb.hrr.unique(); rs = np.random.RandomState(0); bs = []
byr = {r: g for r, g in hb.groupby("hrr")}
for _ in range(300):
    pick = rs.choice(regions, len(regions)); parts = [byr[r].assign(hrr=f"{r}#{i}") for i, r in enumerate(pick)]; bs.append(icc(pd.concat(parts)))
lo7, hi7 = np.percentile(bs, [2.5, 97.5]); rep.result("ICC of hospital habit across regions", float(ic0)); rep.result("ICC low", float(lo7)); rep.result("ICC high", float(hi7))
top = hb.groupby("hrr").size().sort_values(ascending=False).index[:18]; ordr = hb[hb.hrr.isin(top)].groupby("hrr").b.median().sort_values().index
fig, ax = plt.subplots(figsize=(10, 4.8)); ax.boxplot([hb[hb.hrr == r].b for r in ordr], tick_labels=[r.split("|")[1][:18] for r in ordr], showfliers=False)
ax.tick_params(axis="x", labelsize=7, rotation=75); ax.set_ylabel("hospital habit (log)"); ax.axhline(0, color=RED, ls="--", lw=1)
rep.fig(fig, "habit_by_region", f"Within the 18 regions with the most hospitals, the middle hospital habit runs from {np.exp(hb[hb.hrr==ordr[0]].b.median()):.2f}x to {np.exp(hb[hb.hrr==ordr[-1]].b.median()):.2f}x the usual, and boxes are narrower than the whole spread. Intraclass correlation over all regions: {ic0:.2f} (range {lo7:.2f} to {hi7:.2f}).", "2. Hypotheses")
vd("H7", "H7: intraclass correlation of habit across regions above 0.2.", ic0 > .2, f"ICC {ic0:.2f}, range {lo7:.2f} to {hi7:.2f}.")

# %% [markdown]
# ### H8. Size, and H9. Do high billers get paid more?

# %%
hab["lsize"] = np.log(hab.disch); rho, p8 = stats.spearmanr(hab.lsize, hab.b); rep.result("Spearman habit vs hospital size", float(rho))
hab["sbin"] = pd.qcut(hab.lsize, 10, labels=False); g8 = hab.groupby("sbin").agg(b=("b", "mean"), s=("disch", "median"), se=("b", lambda x: x.std() / np.sqrt(len(x))))
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.errorbar(g8.s, g8.b, yerr=1.96 * g8.se, fmt="o-", color=BLUE); ax.set_xscale("log"); ax.set_xlabel("hospital total discharges (log axis), in 10 equal groups"); ax.set_ylabel("average habit (log)")
rep.fig(fig, "habit_vs_size", f"Habit changes little with hospital size: Spearman correlation {rho:.2f}. The smallest tenth of hospitals averages {np.exp(g8.b.iloc[0]):.2f}x the usual and the largest tenth {np.exp(g8.b.iloc[-1]):.2f}x.", "2. Hypotheses")
vd("H8", "H8: bigger hospitals bill at lower markups (Spearman below -0.1).", rho < -.1, f"Spearman {rho:.2f}.")
r9 = np.corrcoef(hab.b, hab.b_pay)[0, 1]; rep.result("corr habit billed vs habit paid", r9)
fig, ax = plt.subplots(figsize=(6, 5.6)); ax.scatter(hab.b, hab.b_pay, s=5, alpha=.3, color=BLUE); ax.set_xlabel("billing habit (log billed vs the DRG average)"); ax.set_ylabel("payment habit (log paid vs the DRG average)")
sl9 = np.polyfit(hab.b, hab.b_pay, 1)[0]; xs = np.linspace(hab.b.min(), hab.b.max(), 20); ax.plot(xs, np.polyval(np.polyfit(hab.b, hab.b_pay, 1), xs), color=RED)
rep.result("paid change per billed change", float(sl9))
rep.fig(fig, "habit_billed_vs_paid", f"Hospitals that bill more are paid a little more: the correlation is {r9:.2f}. A hospital that bills 10% above the usual is paid about {100*(np.exp(sl9*np.log(1.1))-1):.1f}% above the usual.", "2. Hypotheses")
vd("H9", "H9: billing habit and payment habit correlate below 0.3.", r9 < .3, f"correlation {r9:.2f}.")

# %% [markdown]
# ## 4. A few more looks that came up
# ### How big is the habit gap in plain numbers?

# %%
q = hab.b.quantile([.1, .5, .9]); ratio_h = float(np.exp(q[.9] - q[.1])); rep.result("hospital habit p90/p10 ratio", ratio_h)
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.hist(hab.b, bins=60, color=BLUE); [ax.axvline(v, color=RED, ls="--") for v in q]
ax.set_xlabel("hospital habit (log; 0 = usual, 0.69 = twice the usual)"); ax.set_ylabel("hospitals")
rep.fig(fig, "habit_distribution", f"A hospital at the 90th percentile bills {ratio_h:.1f} times what one at the 10th percentile bills for the same DRG mix. The middle hospital sits at {np.exp(q[.5]):.2f}x the DRG average.", "3. More looks")
# which DRGs are most hospital dependent
sdh = dev.assign(res=dev.e - dev.b).groupby("drg_code").agg(res=("res", "std"), e=("e", "std"), fam=("family", "first"))
fam_sd = dev.assign(res=dev.e - dev.b).groupby("family").res.std().sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.barh(fam_sd.index, fam_sd.values, color=GREEN); ax.set_xlabel("spread of what the hospital habit does not explain (sd of log)")
rep.fig(fig, "leftover_by_family", f"After removing each hospital's habit, the spread left in a row is largest for '{fam_sd.index[-1]}' ({fam_sd.iloc[-1]:.2f}) and smallest for '{fam_sd.index[0]}' ({fam_sd.iloc[0]:.2f}). Hospitals do not mark up every kind of stay equally.", "3. More looks")
dev["hq"] = dev.pid.map(pd.qcut(hab.b, 5, labels=["lowest fifth", "2nd", "3rd", "4th", "highest fifth"]))
pv = dev.groupby(["family", "hq"], observed=True).e.mean().unstack()
fig, ax = plt.subplots(figsize=(8, 4.6)); im = ax.imshow(pv.values, cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="auto"); ax.set_xticks(range(5)); ax.set_xticklabels(pv.columns, fontsize=8); ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index, fontsize=8)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]): ax.text(j, i, f"{pv.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, label="average DRG-adjusted bill (log)"); ax.grid(False)
rise = (pv.iloc[:, -1] - pv.iloc[:, 0]); rep.result("family with the steepest habit gradient", rise.idxmax())
rep.fig(fig, "family_by_habit_fifth", f"Splitting hospitals into fifths by habit, every family goes up from the lowest to the highest fifth, by different amounts: the gap is {rise.max():.2f} in logs for '{rise.idxmax()}' and {rise.min():.2f} for '{rise.idxmin()}'.", "3. More looks")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items()})
