# %% [markdown]
# # Insurance claims, part 3: the sealed exam, and a price war
#
# **The job.** Open the locked 20% exam part **once**, with settings fixed in notebook 2, and report how well each model predicts claims on policies it has never seen. Then ask the question that gives this study its own angle: **if two insurers price the same customers with different models, and customers pick the cheaper quote, who ends up with the profit and who with the bad risks?**
#
# **About the price war.** The file has claim counts but no claim amounts. So the simulation uses an **assumed average cost of 1,200 per claim** and an **assumed 10% load** on top of expected claims. Every money number in sections 4 and 5 is in those assumed units and is a thought experiment and says nothing about any real insurer. Customers are assumed to choose among quotes with a stated price sensitivity, and I vary every assumption to show how much the story depends on it.
#
# Plain-word glossary: **exam** = the 20% of policies locked away until now. **Skill** = how much smaller the Poisson deviance is than the constant-rate rule, in percent. **Adverse selection** = an insurer that prices everyone alike keeps the customers that rivals priced too high (the risky ones) and loses the rest, so its book is riskier than its price assumed. **Loss ratio** = claim costs divided by premiums collected.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, rate_ci, Results
from data import load_raw, prepare, split, FEATS, NUM, CAT
from models import GLM, GBM, dev_rows, mean_dev, gini, lorenz, calib, binned
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
t0 = time.time()
dev, exam = split(prepare(load_raw()))
leaves, rounds, alpha = int(R.get("chosen boosted leaves", 31)), int(R.get("chosen boosted rounds", 100)), float(R.get("chosen Poisson alpha", 1e-4))
(OUT / "reports").mkdir(exist_ok=True, parents=True)
marker = OUT / "reports" / "EXAM_OPENED.txt"
if marker.exists() and not SMOKE: print("exam marker already exists: this notebook has run before; rerun reproduces the same numbers")
marker.write_text(f"Exam opened by notebook 03 with boosted leaves {leaves}, rounds {rounds}, Poisson alpha {alpha}. Rows: {len(exam)}.\n")
print("smoke run" if SMOKE else "full run", "| development", len(dev), "| exam", len(exam), "| settings", leaves, rounds, alpha)
yx, ex_ = exam.ClaimNb.values.astype(float), exam.Exposure.values
R["exam rows"] = len(exam); R["exam claims"] = int(yx.sum())

# %% [markdown]
# ## 1. Fit on the whole development part, predict the exam
# **Why:** the exam models are fitted on the full 80% development part (notebook 2 used a 15% sample for speed). The settings are frozen from notebook 2 and printed in the line above: the number of leaves and rounds for the boosted trees, and the penalty alpha for the Poisson model, which also keeps the two interaction terms.

# %%
t1 = time.time()
FREQ = dev.ClaimNb.sum() / dev.Exposure.sum()
b = pd.cut(dev.BonusMalus, [49, 50, 55, 60, 70, 80, 100, 130, 231]); tier = dev.groupby(b, observed=True).apply(lambda g: g.ClaimNb.sum() / g.Exposure.sum())
rates = {"constant rate": np.full(len(exam), FREQ),
         "bonus-malus tiers": pd.cut(exam.BonusMalus, [49, 50, 55, 60, 70, 80, 100, 130, 231]).map(tier).astype(float).fillna(FREQ).values,
         "Poisson model": GLM(alpha=alpha, pairs=[("DrivAge", "BonusMalus"), ("VehAge", "VehGas")]).fit(dev).rate(exam),
         "boosted trees": GBM(leaves=leaves, iters=rounds, min_leaf=200).fit(dev).rate(exam)}
print("fits took", round(time.time() - t1), "s")
mus = {k: v * ex_ for k, v in rates.items()}
NAMES = list(rates); COL = dict(zip(NAMES, [GREY, GOLD, BLUE, GREEN]))
drow = {k: dev_rows(yx, mus[k]) for k in NAMES}
B = 200
base_m = drow["constant rate"].mean()
sk = {}
for k in NAMES[1:]:
    r_ = np.random.RandomState(4); s_ = np.empty(B)
    for i in range(B):
        j = r_.randint(0, len(exam), len(exam)); s_[i] = 100 * (1 - drow[k][j].mean() / drow["constant rate"][j].mean())
    sk[k] = (100 * (1 - drow[k].mean() / base_m), *np.percentile(s_, [2.5, 97.5]))
for k, (m, lo, hi) in sk.items():
    R[f"EXAM skill % {k}"] = float(m); R[f"EXAM skill low % {k}"] = float(lo); R[f"EXAM skill high % {k}"] = float(hi)
R["EXAM boosted deviance skill %"] = float(sk["boosted trees"][0]); R["EXAM boosted skill low %"] = float(sk["boosted trees"][1]); R["EXAM boosted skill high %"] = float(sk["boosted trees"][2])

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ks = NAMES[1:]; x = np.arange(len(ks))
ax.bar(x, [sk[k][0] for k in ks], color=[COL[k] for k in ks], yerr=[[max(sk[k][0] - sk[k][1], 0) for k in ks], [max(sk[k][2] - sk[k][0], 0) for k in ks]], capsize=5)
ax.set_xticks(x); ax.set_xticklabels(ks); ax.set_ylabel("exam deviance skill over constant rate (%)")
for i, k in enumerate(ks): ax.text(i, sk[k][2], f"{sk[k][0]:.2f}%", ha="center", va="bottom", fontsize=9)
rep.fig(fig, "exam_skill", f"On {len(exam):,} exam policies the boosted trees reach {sk['boosted trees'][0]:.2f}% skill over the constant rate (range {sk['boosted trees'][1]:.2f}% to {sk['boosted trees'][2]:.2f}%), the Poisson model {sk['Poisson model'][0]:.2f}% ({sk['Poisson model'][1]:.2f}% to {sk['Poisson model'][2]:.2f}%) and bonus-malus tiers {sk['bonus-malus tiers'][0]:.2f}%.", "1. The sealed exam")
gi = {}
for k in NAMES:
    r_ = np.random.RandomState(6); g_ = []
    for i in range(60 if not SMOKE else 20):
        j = r_.randint(0, len(exam), len(exam)); g_.append(gini(yx[j], rates[k][j], ex_[j]))
    gi[k] = (gini(yx, rates[k], ex_), *np.percentile(g_, [2.5, 97.5]))
    R[f"EXAM gini {k}"] = float(gi[k][0]); R[f"EXAM gini low {k}"] = float(gi[k][1]); R[f"EXAM gini high {k}"] = float(gi[k][2])
fig, ax = plt.subplots(figsize=(8.5, 3.8)); x = np.arange(len(NAMES))
ax.bar(x, [gi[k][0] for k in NAMES], color=[COL[k] for k in NAMES], yerr=[[max(gi[k][0] - gi[k][1], 0) for k in NAMES], [max(gi[k][2] - gi[k][0], 0) for k in NAMES]], capsize=5); ax.set_xticks(x); ax.set_xticklabels(NAMES); ax.set_ylabel("exam Gini")
rep.fig(fig, "exam_gini", f"Exam Gini: boosted trees {gi['boosted trees'][0]:.3f} ({gi['boosted trees'][1]:.3f} to {gi['boosted trees'][2]:.3f}), Poisson model {gi['Poisson model'][0]:.3f}, bonus-malus tiers {gi['bonus-malus tiers'][0]:.3f}, constant {gi['constant rate'][0]:.3f}.", "1. The sealed exam")
dd = drow["Poisson model"] - drow["boosted trees"]
bs = np.array([dd[np.random.RandomState(8 + i).randint(0, len(dd), len(dd))].mean() for i in range(B)]); lo, hi = np.percentile(bs, [2.5, 97.5])
R["EXAM paired deviance gain boosted over Poisson"] = float(dd.mean()); R["EXAM paired gain low"] = float(lo); R["EXAM paired gain high"] = float(hi)
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.hist(bs, bins=30, color=GREEN); ax.axvline(0, color="k"); ax.axvline(dd.mean(), color=RED); ax.set_xlabel("exam deviance saved per policy by boosted trees over the Poisson model"); ax.set_ylabel("bootstrap draws")
rep.fig(fig, "exam_paired_gain", f"Boosted trees save {dd.mean():.5f} deviance per policy over the Poisson model; the 95% range is {lo:.5f} to {hi:.5f}, which {'sits above zero' if lo > 0 else 'includes zero'}.", "1. The sealed exam")
verdict("Boosted trees beat the Poisson model on the exam.", bool(lo > 0), f"Paired gain {dd.mean():.5f} per policy, 95% range {lo:.5f} to {hi:.5f}.")
fig, ax = plt.subplots(figsize=(6.5, 6))
for k in NAMES:
    cx, cy = lorenz(yx, rates[k], ex_); ax.plot(cx, cy, color=COL[k], label=f"{k} ({gi[k][0]:.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.legend(fontsize=8); ax.set_xlabel("share of insured years, lowest predicted risk first"); ax.set_ylabel("share of claims")
rep.fig(fig, "exam_lorenz", f"Exam Lorenz curves. In the safest half of insured years the boosted model finds {float(np.interp(.5, *lorenz(yx, rates['boosted trees'], ex_))):.0%} of claims, the Poisson model {float(np.interp(.5, *lorenz(yx, rates['Poisson model'], ex_))):.0%} and bonus-malus tiers {float(np.interp(.5, *lorenz(yx, rates['bonus-malus tiers'], ex_))):.0%}.", "1. The sealed exam")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, k in zip(ax, ("Poisson model", "boosted trees")):
    cb = calib(yx, rates[k], ex_); a.errorbar(cb.pred, cb.actual, yerr=[cb.actual - cb.lo, cb.hi - cb.actual], fmt="o", color=COL[k], capsize=3); m_ = max(cb.pred.max(), cb.actual.max()) * 1.05; a.plot([0, m_], [0, m_], "k:"); a.set_xlabel("predicted claims per year"); a.set_ylabel("actual claims per year"); a.set_title(k)
    R[f"EXAM worst calibration gap {k}"] = float(((cb.actual - cb.pred) / cb.pred).abs().max())
    R[f"EXAM total predicted over actual {k}"] = float(mus[k].sum() / yx.sum())
rep.fig(fig, "exam_calibration", f"Ten equal groups of insured years by predicted risk. Total predicted over actual claims is {mus['Poisson model'].sum()/yx.sum():.3f} for the Poisson model and {mus['boosted trees'].sum()/yx.sum():.3f} for the boosted trees; the riskiest group actually runs at {calib(yx, rates['boosted trees'], ex_).actual.iloc[-1]:.3f} against {calib(yx, rates['boosted trees'], ex_).pred.iloc[-1]:.3f} predicted (boosted).", "1. The sealed exam")
cv_ = {k: R.get(f"cv skill % {k}", np.nan) for k in ("bonus-malus tiers", "Poisson model with bins", "boosted trees")}
fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(3); lab = ["bonus-malus tiers", "Poisson model", "boosted trees"]
ax.bar(x - .2, [cv_["bonus-malus tiers"], cv_["Poisson model with bins"], cv_["boosted trees"]], .4, color=GREY, label="notebook 2 (15% sample, 3 folds)"); ax.bar(x + .2, [sk[k][0] for k in lab], .4, color=BLUE, label="exam (full development fit)")
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("deviance skill over constant (%)"); ax.legend(fontsize=8)
R["exam minus sample skill, boosted (points)"] = float(sk["boosted trees"][0] - cv_["boosted trees"])
rep.fig(fig, "sample_vs_exam", f"Skill on the 15% sample was {cv_['boosted trees']:.2f}% for boosted trees and {cv_['Poisson model with bins']:.2f}% for the Poisson model without terms; on the exam with the full development fit it is {sk['boosted trees'][0]:.2f}% and {sk['Poisson model'][0]:.2f}%. Small samples gave a noisy preview and the full fit does better.", "1. The sealed exam")

# %% [markdown]
# ## 2. Where each model is wrong: error by group
# **Why:** an overall score can hide a group that is priced badly. For each group I compare actual claims with the claims the boosted model predicted. A ratio of 1 means right on average; the bars are 95% ranges.

# %%
def ratio_table(keys, label, top=None):
    g = pd.DataFrame({"k": keys, "y": yx, "p": mus["boosted trees"], "q": mus["Poisson model"], "e": ex_}).groupby("k", observed=True).agg(y=("y", "sum"), p=("p", "sum"), q=("q", "sum"), e=("e", "sum"), n=("y", "size"))
    if top: g = g.sort_values("n", ascending=False).head(top).sort_index()
    g["r"] = g.y / g.p; g["lo"] = (g.y - 1.96 * np.sqrt(np.maximum(g.y, 1))) / g.p; g["hi"] = (g.y + 1.96 * np.sqrt(np.maximum(g.y, 1))) / g.p; g["rq"] = g.y / g.q
    return g
def ratio_fig(g, name, xlabel, takeaway_prefix, section="2. Where each model is wrong"):
    fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(g))
    ax.errorbar(x, g.r, yerr=[g.r - g.lo, g.hi - g.r], fmt="o", color=GREEN, capsize=3, label="boosted trees"); ax.plot(x, g.rq, "s", color=BLUE, ms=4, alpha=.8, label="Poisson model")
    ax.axhline(1, color="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels([str(i) for i in g.index], rotation=45, ha="right", fontsize=8); ax.set_xlabel(xlabel); ax.set_ylabel("actual claims / predicted claims"); ax.legend(fontsize=8)
    off = g[(g.lo > 1) | (g.hi < 1)]
    rep.fig(fig, name, f"{takeaway_prefix} Groups whose range for the boosted model misses 1: {len(off)} of {len(g)}" + (f" (worst: {off.assign(d=(off.r - 1).abs()).d.idxmax()}, ratio {off.loc[off.assign(d=(off.r - 1).abs()).d.idxmax(), 'r']:.2f})." if len(off) else "."), section)
    return off
ga = ratio_table(pd.cut(exam.DrivAge, [17, 20, 25, 30, 40, 50, 60, 70, 101], labels=["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"]), "age")
o1 = ratio_fig(ga, "error_by_age", "driver age", f"Boosted ratios run from {ga.r.min():.2f} to {ga.r.max():.2f} across age bands.")
gr = ratio_table(exam.Region, "region", top=12)
o2 = ratio_fig(gr, "error_by_region", "region (12 biggest)", f"Across the 12 biggest regions the ratio runs from {gr.r.min():.2f} to {gr.r.max():.2f}.")
gb_ = ratio_table(exam.VehBrand, "brand")
o3 = ratio_fig(gb_, "error_by_brand", "car brand", f"Across brands the ratio runs from {gb_.r.min():.2f} to {gb_.r.max():.2f}.")
gv = ratio_table(pd.cut(exam.VehAge, [-1, 0, 2, 5, 10, 15, 101], labels=["0", "1-2", "3-5", "6-10", "11-15", "16+"]), "car age")
o4 = ratio_fig(gv, "error_by_vehicle_age", "car age", f"Across car-age bands the ratio runs from {gv.r.min():.2f} to {gv.r.max():.2f}.")
ge = ratio_table(pd.cut(exam.Exposure, [0, .1, .25, .5, .99, 1.0]), "exposure")
o5 = ratio_fig(ge, "error_by_exposure", "exposure band (years)", f"Across exposure bands the ratio runs from {ge.r.min():.2f} to {ge.r.max():.2f}; short policies are the hardest to price.")
gd = ratio_table(pd.qcut(exam.Density, 8, duplicates="drop"), "density")
o6 = ratio_fig(gd, "error_by_density", "density (eighths)", f"Across density groups the ratio runs from {gd.r.min():.2f} to {gd.r.max():.2f}.")
R["groups with range missing 1 (boosted), age/region/brand/car age/exposure/density"] = [len(o1), len(o2), len(o3), len(o4), len(o5), len(o6)]

# %% [markdown]
# ## 3. The idea of this study: a price war
# **The set-up (all assumed).** Three insurers sell to the same exam customers. 
# - **Flat insurer:** charges everyone the same price per insured year (the average claim rate times cost per claim times the load). 
# - **Poisson insurer:** prices each customer with the Poisson model. 
# - **Boosted insurer:** prices each customer with the boosted trees. 
#
# Each customer picks an insurer with probability that falls as its price rises: the chance for insurer j is proportional to price_j raised to the power minus beta (beta is the price sensitivity; 10 means a 10% cheaper quote wins about 2.6 times as often). Everyone pays price x exposure. Each insurer pays **1,200 per actual claim** of the customers it wins. I report each insurer's expected profit, taking customer weights from the choice probabilities, with bootstrap ranges over customers.

# %%
COST, LOAD, BETA = 1200.0, 0.10, 10.0
INS = ["Flat insurer", "Poisson insurer", "Boosted insurer"]
Q = np.column_stack([np.full(len(exam), FREQ), rates["Poisson model"], rates["boosted trees"]])
def choice(Q, beta):
    z = -beta * np.log(Q); z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
def money(P, load=LOAD, cost=COST):
    prem = Q * ex_[:, None] * cost * (1 + load); claims = cost * yx[:, None]
    return P * prem, P * claims   # expected premium and claim cost per customer and insurer
def boot_profit(P, load=LOAD, cost=COST, n=B):
    pr, cl = money(P, load, cost); r_ = np.random.RandomState(9); out = np.empty((n, 3))
    for i in range(n):
        w = r_.poisson(1.0, len(exam)); out[i] = w @ (pr - cl)
    return (pr - cl).sum(0), np.percentile(out, [2.5, 97.5], axis=0)
P = choice(Q, BETA)
prof, (plo, phi) = boot_profit(P)
pr, cl = money(P); share = P.sum(0) / len(exam); lossr = cl.sum(0) / pr.sum(0)
for j, nm in enumerate(INS):
    R[f"price war profit {nm}"] = float(prof[j]); R[f"price war profit low {nm}"] = float(plo[j]); R[f"price war profit high {nm}"] = float(phi[j]); R[f"price war share {nm}"] = float(share[j]); R[f"price war loss ratio {nm}"] = float(lossr[j])
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(3)
ax.bar(x, prof, color=[GREY, BLUE, GREEN], yerr=[np.maximum(prof - plo, 0), np.maximum(phi - prof, 0)], capsize=5); ax.axhline(0, color="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels(INS); ax.set_ylabel("expected profit (assumed money units)")
for i in range(3): ax.text(i, phi[i], f"{prof[i]:,.0f}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "war_profit", f"With price sensitivity {BETA:g}, a load of {LOAD:.0%} and {COST:,.0f} per claim, the expected profit is {prof[0]:,.0f} for the flat insurer, {prof[1]:,.0f} for the Poisson insurer and {prof[2]:,.0f} for the boosted insurer. Bars are 95% ranges over customers.", "3. The price war")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); ax[0].bar(INS, share, color=[GREY, BLUE, GREEN]); ax[0].set_ylabel("share of customers"); ax[1].bar(INS, lossr, color=[GREY, BLUE, GREEN]); ax[1].axhline(1 / (1 + LOAD), color="k", ls="--", lw=.8); ax[1].set_ylabel("loss ratio (claim cost / premiums)")
for a in ax: a.tick_params(axis="x", labelsize=8)
rep.fig(fig, "war_share_and_loss_ratio", f"Market shares are {share[0]:.0%} flat, {share[1]:.0%} Poisson, {share[2]:.0%} boosted. Loss ratios are {lossr[0]:.2f}, {lossr[1]:.2f} and {lossr[2]:.2f}; the dashed line ({1/(1+LOAD):.2f}) is break-even.", "3. The price war")
verdict("The boosted insurer earns more than the Poisson insurer in the price war.", bool(prof[2] > prof[1]), f"Expected profit {prof[2]:,.0f} against {prof[1]:,.0f}; their bootstrap ranges are {plo[2]:,.0f} to {phi[2]:,.0f} and {plo[1]:,.0f} to {phi[1]:,.0f}.")
verdict("The flat insurer loses money once rivals price by risk.", bool(prof[0] < 0), f"The flat insurer's expected profit is {prof[0]:,.0f}.")

# %%
dec = pd.qcut(0.5 * (np.log(Q[:, 1]) + np.log(Q[:, 2])), 10, labels=False)
sh = pd.DataFrame(P).groupby(dec).mean(); pf = pd.DataFrame((pr - cl)).groupby(dec).sum()
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); bottom = np.zeros(10)
for j, (nm, c) in enumerate(zip(INS, [GREY, BLUE, GREEN])): ax[0].bar(np.arange(10), sh[j], bottom=bottom, color=c, label=nm); bottom += sh[j].values
ax[0].set_xlabel("risk tenth (0 = safest by the two models' average)"); ax[0].set_ylabel("share of customers who pick each insurer"); ax[0].legend(fontsize=8)
for j, (nm, c) in enumerate(zip(INS, [GREY, BLUE, GREEN])): ax[1].plot(np.arange(10), pf[j], "o-", color=c, label=nm)
ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("risk tenth"); ax[1].set_ylabel("expected profit in that tenth"); ax[1].legend(fontsize=8)
R["flat insurer share in safest tenth"] = float(sh.loc[0, 0]); R["flat insurer share in riskiest tenth"] = float(sh.loc[9, 0])
rep.fig(fig, "war_by_risk_tenth", f"The flat insurer holds {sh.loc[0, 0]:.0%} of the safest tenth and {sh.loc[9, 0]:.0%} of the riskiest. Safe customers leave for cheaper quotes and risky customers stay, which is adverse selection. The flat insurer's profit in the riskiest tenth is {pf.loc[9, 0]:,.0f}.", "3. The price war")
quoted = [(P[:, j] * Q[:, j] * ex_).sum() / (P[:, j] * ex_).sum() for j in range(3)]; actual = [(P[:, j] * yx).sum() / (P[:, j] * ex_).sum() for j in range(3)]
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(3); ax.bar(x - .2, quoted, .4, color=BLUE, label="average claim rate the insurer priced"); ax.bar(x + .2, actual, .4, color=RED, label="average claim rate its customers really had"); ax.set_xticks(x); ax.set_xticklabels(INS); ax.set_ylabel("claims per insured year"); ax.legend(fontsize=8)
rep.fig(fig, "war_winners_curse", f"The customers an insurer wins claim more than it priced for if its price was too low for them. Priced against real: flat {quoted[0]:.3f} against {actual[0]:.3f}, Poisson {quoted[1]:.3f} against {actual[1]:.3f}, boosted {quoted[2]:.3f} against {actual[2]:.3f}.", "3. The price war")

# %% [markdown]
# ## 4. How much of the story depends on my assumptions?
# **Why:** the price war uses three assumed numbers. If the winner changes when they change, the finding is weak. So I vary each.

# %%
betas = [1, 2, 5, 10, 20, 50]
pb = np.array([money(choice(Q, b))[0].sum(0) - money(choice(Q, b))[1].sum(0) for b in betas])
fig, ax = plt.subplots(figsize=(8, 4))
for j, (nm, c) in enumerate(zip(INS, [GREY, BLUE, GREEN])): ax.plot(betas, pb[:, j], "o-", color=c, label=nm)
ax.axhline(0, color="k", lw=.8); ax.set_xscale("log"); ax.set_xlabel("price sensitivity beta (higher = customers chase the cheapest quote harder)"); ax.set_ylabel("expected profit (assumed units)"); ax.legend(fontsize=8)
R["boosted beats Poisson in how many of 6 sensitivities"] = int((pb[:, 2] > pb[:, 1]).sum())
rep.fig(fig, "war_sensitivity_beta", f"Across six price sensitivities the boosted insurer earns more than the Poisson insurer in {(pb[:, 2] > pb[:, 1]).sum()} of 6, and the flat insurer's profit runs from {pb[:, 0].min():,.0f} to {pb[:, 0].max():,.0f}. The more customers chase price, the larger the gaps between insurers.", "4. How much depends on the assumptions")
loads = [0, .05, .10, .20, .30]
pl = np.array([boot_profit(P, load=l, n=2)[0] for l in loads])
fig, ax = plt.subplots(figsize=(8, 4))
for j, (nm, c) in enumerate(zip(INS, [GREY, BLUE, GREEN])): ax.plot(np.array(loads) * 100, pl[:, j], "o-", color=c, label=nm)
ax.axhline(0, color="k", lw=.8); ax.set_xlabel("load on top of expected claims (%)"); ax.set_ylabel("expected profit (assumed units)"); ax.legend(fontsize=8)
be = [next((l for l, v in zip(loads, pl[:, j]) if v >= 0), None) for j in range(3)]
rep.fig(fig, "war_sensitivity_load", f"A bigger load lifts every insurer's profit by the same amount per policy sold. The first load in this grid at which each insurer breaks even: flat {be[0] if be[0] is not None else 'none'}, Poisson {be[1] if be[1] is not None else 'none'}, boosted {be[2] if be[2] is not None else 'none'} (as a share of expected claims).", "4. How much depends on the assumptions")
costs = [600, 1200, 2400]
pc = np.array([boot_profit(P, cost=c, n=2)[0] for c in costs])
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(3)
for j, (nm, c) in enumerate(zip(INS, [GREY, BLUE, GREEN])): ax.bar(x + (j - 1) * .27, pc[:, j], .27, color=c, label=nm)
ax.set_xticks(x); ax.set_xticklabels([f"{c:,} per claim" for c in costs]); ax.axhline(0, color="k", lw=.8); ax.set_ylabel("expected profit (assumed units)"); ax.legend(fontsize=8)
rep.fig(fig, "war_sensitivity_cost", f"Profit scales with the assumed cost per claim; the order of the insurers {'stays the same' if all(np.argsort(pc[i]).tolist() == np.argsort(pc[0]).tolist() for i in range(3)) else 'changes'} across 600, 1,200 and 2,400 per claim.", "4. How much depends on the assumptions")
duel = Q[:, 1:]; Pd = np.exp(-BETA * np.log(duel)); Pd /= Pd.sum(1, keepdims=True)
pr2 = Pd * duel * ex_[:, None] * COST * (1 + LOAD); cl2 = Pd * (COST * yx)[:, None]; pd2 = (pr2 - cl2).sum(0)
R["duel profit Poisson insurer"] = float(pd2[0]); R["duel profit boosted insurer"] = float(pd2[1])
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(["Poisson insurer", "Boosted insurer"], pd2, color=[BLUE, GREEN]); ax.axhline(0, color="k", lw=.8); ax.set_ylabel("expected profit in the two-insurer duel")
rep.fig(fig, "war_duel", f"With only the two modelling insurers in the market, expected profit is {pd2[0]:,.0f} for the Poisson insurer and {pd2[1]:,.0f} for the boosted insurer. Their market shares are {Pd[:, 0].mean():.0%} and {Pd[:, 1].mean():.0%}.", "4. How much depends on the assumptions")

# %% [markdown]
# ## 5. What do the models use? Two methods that can disagree
# **Why:** a model is easier to trust when two different ways of asking "which columns matter" agree. Method A: **shuffle one column** among exam rows and see how much the deviance gets worse. Method B: **partial dependence range**: set one column to each of its typical values for everyone and see how much the average predicted rate moves from lowest to highest.

# %%
mb = GBM(leaves=leaves, iters=rounds, min_leaf=200).fit(dev)
samp = exam.sample(min(40000, len(exam)), random_state=1).reset_index(drop=True)
ys_, es_ = samp.ClaimNb.values.astype(float), samp.Exposure.values
base_d = mean_dev(ys_, mb.rate(samp) * es_)
perm = {}
for c in FEATS:
    v = []
    for r_ in range(3):
        sh_ = samp.copy(); sh_[c] = np.random.RandomState(r_).permutation(sh_[c].values); v.append(mean_dev(ys_, mb.rate(sh_) * es_) - base_d)
    perm[c] = (np.mean(v), np.std(v))
def pd_curve(model, col, vals, n=4000):
    s = samp.sample(min(n, len(samp)), random_state=2); out = []
    for v in vals:
        t = s.copy(); t[col] = v; out.append(float((model.rate(t) * 1.0).mean()))
    return np.array(out)
grids = {"DrivAge": [18, 21, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90], "BonusMalus": [50, 55, 60, 70, 80, 100, 130, 180], "VehAge": [0, 1, 2, 4, 6, 8, 10, 14, 20], "Density": [10, 50, 200, 700, 2000, 5000, 15000],
         "VehPower": [4, 5, 6, 7, 8, 9, 11, 14], "VehGas": ["Diesel", "Regular"], "Area": list("ABCDEF"), "VehBrand": ["B1", "B2", "B3", "B4", "B5", "B6", "B10", "B11", "B12", "B13", "B14"]}
pdr = {}
for c in FEATS:
    g_ = grids.get(c) or sorted(samp[c].unique()); cv = pd_curve(mb, c, g_, 3000); pdr[c] = (float(cv.max() / cv.min()), g_, cv)
pm = pd.DataFrame({"permutation": {c: perm[c][0] for c in FEATS}, "pd range": {c: pdr[c][0] - 1 for c in FEATS}})
rho = stats.spearmanr(pm.permutation, pm["pd range"])[0]
R["importance rank correlation permutation vs partial dependence"] = float(rho)
for c in FEATS: R[f"permutation importance {c}"] = float(perm[c][0]); R[f"partial dependence range {c}"] = float(pdr[c][0])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); o = pm.permutation.sort_values()
ax[0].barh(o.index, o.values, xerr=[perm[c][1] for c in o.index], color=GREEN, capsize=3); ax[0].set_xlabel("deviance added when the column is shuffled (exam sample)"); ax[0].set_title("method A: shuffle one column")
o2 = pm["pd range"].sort_values(); ax[1].barh(o2.index, o2.values, color=BLUE); ax[1].set_xlabel("highest / lowest average predicted rate minus 1"); ax[1].set_title("method B: partial dependence range")
rep.fig(fig, "importance_two_methods", f"Method A ranks {o.index[-1]}, {o.index[-2]} and {o.index[-3]} on top; method B ranks {o2.index[-1]}, {o2.index[-2]} and {o2.index[-3]}. Rank correlation between the two is {rho:.2f}.", "5. What the models use")
verdict("The two importance methods agree on the top three columns.", bool(set(o.index[-3:]) == set(o2.index[-3:])), f"Method A: {', '.join(o.index[-3:][::-1])}. Method B: {', '.join(o2.index[-3:][::-1])}.")
fig, ax = plt.subplots(2, 2, figsize=(11, 7)); mg = GLM(alpha=alpha, pairs=[("DrivAge", "BonusMalus"), ("VehAge", "VehGas")]).fit(dev)
for a, c in zip(ax.ravel(), ["DrivAge", "BonusMalus", "VehAge", "Density"]):
    g_ = grids[c]; a.plot(g_, pd_curve(mb, c, g_), "o-", color=GREEN, label="boosted trees"); a.plot(g_, pd_curve(mg, c, g_), "s--", color=BLUE, label="Poisson model"); a.set_xlabel(c); a.set_ylabel("average predicted claims per year")
    if c == "Density": a.set_xscale("log")
ax[0, 0].legend(fontsize=8)
rep.fig(fig, "partial_dependence", "How the average predicted claim rate moves as one column is set to each value for everyone. Where the green and blue curves part, the two models disagree about the shape of the effect.", "5. What the models use")

# %% [markdown]
# ## 6. Scoreboard

# %%
tb = pd.DataFrame({"skill %": {k: sk[k][0] for k in NAMES[1:]}, "low": {k: sk[k][1] for k in NAMES[1:]}, "high": {k: sk[k][2] for k in NAMES[1:]}, "gini": {k: gi[k][0] for k in NAMES[1:]}})
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis("off")
t = ax.table(cellText=[[k, f"{r['skill %']:.2f}% ({r['low']:.2f} to {r['high']:.2f})", f"{r['gini']:.3f}"] for k, r in tb.iterrows()], colLabels=["model", "exam skill (95% range)", "exam Gini"], loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
rep.fig(fig, "scoreboard", f"Exam scoreboard on {len(exam):,} policies: boosted trees {sk['boosted trees'][0]:.2f}% skill (Gini {gi['boosted trees'][0]:.3f}), Poisson model {sk['Poisson model'][0]:.2f}% ({gi['Poisson model'][0]:.3f}), bonus-malus tiers {sk['bonus-malus tiers'][0]:.2f}% ({gi['bonus-malus tiers'][0]:.3f}). In the price war the boosted insurer earns {prof[2]:,.0f}, the Poisson insurer {prof[1]:,.0f} and the flat insurer {prof[0]:,.0f} (assumed units).", "6. Scoreboard")
say(f"Notebook run time: {time.time() - t0:.0f} seconds.")
print(len(rep.res), "results,", rep.count(), "figures,", round(time.time() - t0), "s")
