# %% [markdown]
# # US air pollution, part 2: level shifts and the calendar of air rules
#
# Still only months before 2014.
#
# **What we do.** For every city and gas we take the like-for-like monthly index from notebook 1, remove the season and the straight-line drift, and look for months where the average level jumps to a new value (a **change point**, or level shift). Then we ask a plain question: do these jumps pile up around the dates people tie to air rules more than around random dates?
#
# **Words used here**
# * **PELT**: a search method that finds the best set of change points. It splits the series into pieces with different averages and only keeps a split if it cuts the squared error by more than a **penalty**. A bigger penalty means fewer breaks.
# * **Null series**: made-up series with no real break but the same month-to-month stickiness as the real data, used to pick a penalty that does not invent breaks.
# * **Break density**: for a date `d`, the share of series that have a break within 6 months of `d`.
# * **Rank**: where the policy date's density sits among the densities of all other candidate dates (100% means it beat every other date).
#
# **Policy dates.** The dates in `src/data.py` are the ones people most often cite (written from memory of public EPA pages, so treat them as labels, not as checked facts). Each is paired with the gas it should hit first. The two recession dates are a control: an event that hit traffic and factories with no air rule behind it.
#
# ## Hypotheses written before looking
# * **H7 (the search finds something).** With a penalty chosen so that at most 5% of null series show a break, at least 30% of real city series still show one.
# * **H8 (policy dates stand out).** At least 2 of the 6 policy dates rank in the top 10% of candidate dates for their target gas.
# * **H9 (timing alone cannot tell policy from economy).** At least one recession date ranks in the top 10% for NO2 or CO, so a break near a policy date is not by itself evidence of the policy.
# * **H10 (churn makes breaks).** In multi-monitor cities, at least 20% of the breaks found in the plain average have no partner within 6 months in the like-for-like index.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report
from data import OUT_DIR, POLS, POLICY, CONTROL, site_month, dev_exam
from analysis import *
sns.set_palette("deep")
rep = Report(OUT_DIR)
t, _sealed = dev_exam(site_month()); del _sealed
assert t.month.max() < pd.Timestamp("2014-01-01")
FL = floors(t); PC = dict(zip(POLS, sns.color_palette("deep", 4)))
rawC, adjC, nsC = group_indices(t, DEV_MONTHS, FL, "city")
ser = [k for k in adjC.columns if usable(adjC[k])]
inp = {k: cp_input(adjC[k]) for k in ser}
N = len(DEV_MONTHS); MS = 18
print(len(ser), "usable city-gas series")
TARGET = {"NOx SIP Call (ozone season starts)": "NO2", "Highway diesel sulfur cut (ULSD)": "SO2", "CAIR first NOx season": "NO2",
          "CAIR SO2 cap starts": "SO2", "Ozone standard tightened (75 ppb)": "O3", "Cross-State rule finalised": "SO2"}

# %% [markdown]
# ## 1. Choosing the penalty on made-up series with no break
# **Why:** a change-point search with a small penalty finds "breaks" in pure noise. We make 300 null series per gas that are as sticky from month to month as the real leftover (each gas gets its own stickiness, the median lag-1 correlation of its real series), run the search at several penalties and keep the smallest penalty for which at most 5% of null series show any break. The penalty is `c * ln(n)` with `n` the number of months.

# %%
rng = np.random.default_rng(42)
phi = {p: float(np.median([inp[k][2] for k in ser if k[1] == p])) for p in POLS}
grid = [1, 2, 3, 4, 6, 8, 12, 16]; nulls = {p: [ar1_null(N, phi[p], rng) for _ in range(300)] for p in POLS}
fa = pd.DataFrame({p: [np.mean([len(pelt(x, c * np.log(N), MS)) > 0 for x in nulls[p]]) for c in grid] for p in POLS}, index=grid)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for p in POLS: ax.plot(fa.index, fa[p] * 100, marker="o", ms=4, color=PC[p], label=f"{p} (stickiness {phi[p]:+.2f})")
ax.axhline(5, color="grey", ls="--"); ax.set_xlabel("penalty multiplier c"); ax.set_ylabel("% of break-free null series with a false break"); ax.legend(fontsize=8)
C = min(c for c in grid if (fa.loc[c] <= .05).all())
rep.fig(fig, "penalty_calibration", f"On 300 break-free made-up series per gas, the smallest penalty multiplier with a false-break rate of at most 5% for every gas is c = {C} (false rates there: " + ", ".join(f"{p} {fa.loc[C,p]*100:.1f}%" for p in POLS) + "). All real series below use it.", "1. Calibration")
rep.result("change points: penalty multiplier c", C)
for p in POLS: rep.result(f"change points: lag-1 stickiness {p}", phi[p])

# %% [markdown]
# ## 2. Run the search on the real series
# **Why:** one pass over all usable city-gas series with the calibrated penalty. For each break we also save its size: the change in the average level (log units, turned into a percent) from the piece before to the piece after.

# %%
brk = []
for k in ser:
    x, ix, _ = inp[k]; y = adjC[k].interpolate(limit_area="inside").dropna()
    z = (stl(adjC[k])[0] + stl(adjC[k])[2]).values
    cuts = pelt(x, C * np.log(N), MS); edges = [0] + cuts + [len(x)]
    for j, c in enumerate(cuts):
        before = z[edges[j]:c].mean(); after = z[c:edges[j + 2]].mean()
        brk.append((k[0], k[1], ix[c], (np.exp(after - before) - 1) * 100, len(cuts)))
B = pd.DataFrame(brk, columns=["city", "pol", "month", "size", "n_in_series"])
nb_ = pd.Series({k: 0 for k in ser}); 
for (c, p), g in B.groupby(["city", "pol"]): nb_[(c, p)] = len(g)
share = pd.Series({p: float((nb_[[k for k in ser if k[1] == p]] > 0).mean()) for p in POLS}); allshare = float((nb_ > 0).mean())
rep.result("change points: series searched", len(ser)); rep.result("change points: breaks found", len(B)); rep.result("change points: share of series with a break", allshare)
for p in POLS: rep.result(f"change points: share with a break {p}", float(share[p]))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
cnt = nb_.value_counts().sort_index(); ax[0].bar(cnt.index.astype(str), cnt.values, color="#4c78a8"); ax[0].set_xlabel("breaks found in a series"); ax[0].set_ylabel("city-gas series")
ax[1].bar(share.index, share.values * 100, color=[PC[p] for p in share.index]); ax[1].set_ylabel("% of series with at least one break")
for i, v in enumerate(share.values): ax[1].text(i, v * 100 + 1, f"{v*100:.0f}%", ha="center")
rep.fig(fig, "breaks_per_series", f"{allshare*100:.0f}% of the {len(ser)} usable series have at least one break ({len(B)} breaks in all); by gas: " + ", ".join(f"{p} {share[p]*100:.0f}%" for p in POLS) + ".", "2. Breaks found")

# %% [markdown]
# ## 3. How big are the jumps?
# **Why:** a break of 3% is hard to tell from instrument drift; a break of 40% is a real event. Size is the level after minus the level before, as a percent.

# %%
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3), sharey=False)
for a, p in zip(ax, POLS):
    v = B[B.pol == p]["size"]; a.hist(v.clip(-80, 150), bins=30, color=PC[p]); a.axvline(0, color="k", lw=1); a.set_title(f"{p}: median {v.median():+.0f}%"); a.set_xlabel("jump size (%)")
ax[0].set_ylabel("breaks")
dn = {p: float((B[B.pol == p]["size"] < 0).mean()) for p in POLS}
rep.fig(fig, "break_sizes", "Share of breaks that go down: " + ", ".join(f"{p} {dn[p]*100:.0f}%" for p in POLS) + f". Median absolute jump {B['size'].abs().median():.0f}% (axis cut at -80% and +150%).", "2. Breaks found")
rep.result("change points: median absolute jump (%)", float(B["size"].abs().median()))

# %% [markdown]
# ## 4. When do breaks happen?
# **Why:** the main picture. For each gas, the break density through time. Dashed lines are the policy dates, grey bands the recession.

# %%
cand = pd.date_range("2002-01-01", "2012-01-01", freq="MS")
def dens(p, d, w=6):
    ks = [k for k in ser if k[1] == p]; b = B[B.pol == p]
    near = b[(b.month >= d - pd.DateOffset(months=w)) & (b.month <= d + pd.DateOffset(months=w))]
    return near.groupby("city").size().shape[0] / len(ks)
D = pd.DataFrame({p: [dens(p, d) for d in cand] for p in POLS}, index=cand)
fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
for a, p in zip(ax, POLS):
    a.plot(D.index, D[p] * 100, color=PC[p], lw=1.8); a.set_ylabel(f"{p}\n% series with\na break nearby")
    a.axvspan(pd.Timestamp(CONTROL["Recession starts"]), pd.Timestamp(CONTROL["Recession ends"]), color="grey", alpha=.2)
    for nme, dt in POLICY.items():
        a.axvline(pd.Timestamp(dt), color="k", ls="--", lw=.8, alpha=.7)
pk = {p: D[p].idxmax() for p in POLS}
rep.fig(fig, "break_density", "Highest break density by gas: " + ", ".join(f"{p} {D[p].max()*100:.0f}% of series around {pk[p].strftime('%Y-%m')}" for p in POLS) + ". Dashed lines mark the six policy dates, the grey band the recession.", "3. Policy dates")
for p in POLS: rep.result(f"break density peak {p}", {"month": str(pk[p].date()), "share": float(D[p].max())})

# %% [markdown]
# ## 5. Do policy dates beat random dates?
# **Why:** H8 and H9. For each date we take the density of its target gas and ask how many of the 121 candidate months (2002-01 to 2012-01) have a lower density. A date at the 95th percentile is in the top 5%.

# %%
rk = []
for nme, dt in {**POLICY, **{k: v for k, v in CONTROL.items()}}.items():
    d = pd.Timestamp(dt); gases = [TARGET[nme]] if nme in TARGET else ["NO2", "CO"]
    for p in gases:
        v = dens(p, d); rank = float((D[p] < v).mean() * 100 + (D[p] == v).mean() * 50)
        rk.append((nme, p, v * 100, rank, "policy" if nme in TARGET else "control"))
R = pd.DataFrame(rk, columns=["event", "gas", "density", "rank", "kind"])
fig, ax = plt.subplots(figsize=(9, 4))
lab = [f"{r.event[:34]} ({r.gas})" for r in R.itertuples()]
ax.barh(lab[::-1], R["rank"].values[::-1], color=["#4e79a7" if k == "policy" else "#bab0ac" for k in R.kind.values[::-1]]); ax.axvline(90, color="crimson", ls="--"); ax.set_xlabel("rank among candidate dates (percent)")
top = R[R["rank"] >= 90]
pol_top = int((R[R.kind == "policy"]["rank"] >= 90).sum()); ctl_top = int((R[R.kind == "control"]["rank"] >= 90).sum())
rep.fig(fig, "policy_ranks", f"{pol_top} of 6 policy dates rank in the top 10% for their target gas (ranks: " + ", ".join(f"{r.event.split(' (')[0][:18]} {r.gas} {r['rank']:.0f}" if False else f"{r.gas} {r.rank:.0f}" for r in R[R.kind=='policy'].itertuples()) + f"). {ctl_top} of {len(R[R.kind=='control'])} recession pairs also reach the top 10%. Grey bars are the control dates; red line is the 90% mark.", "3. Policy dates")
rep.result("policy dates in top 10%", pol_top); rep.result("control pairs in top 10%", ctl_top)
rep.result("policy ranks", {f"{r.event} / {r.gas}": round(float(r.rank), 1) for r in R.itertuples()})

# %% [markdown]
# ## 6. A closer look at six series
# **Why:** numbers hide shapes. These are the series with the biggest single jump, one per gas plus two more, with the like-for-like index (thin), the trend (thick) and the break dates (red).

# %%
big = B.reindex(B["size"].abs().sort_values(ascending=False).index).drop_duplicates(["pol"]).head(4)
extra = B[~B.set_index(["city", "pol"]).index.isin(big.set_index(["city", "pol"]).index)].drop_duplicates(["city", "pol"]).sample(2, random_state=3)
ex = pd.concat([big, extra])
fig, ax = plt.subplots(2, 3, figsize=(13, 6)); 
for a, r in zip(ax.ravel(), ex.itertuples()):
    y = adjC[(r.city, r.pol)]; tr = stl(y)[0]; a.plot(y.index, y, color="#bbbbbb", lw=.8); a.plot(tr.index, tr, color=PC[r.pol], lw=2)
    for m in B[(B.city == r.city) & (B.pol == r.pol)].month: a.axvline(m, color="crimson", ls="--", lw=1)
    a.set_title(f"{r.city[:30]} ({r.pol})", fontsize=8)
rep.fig(fig, "break_examples", "Biggest jumps: " + "; ".join(f"{r.city.split(',')[0]} {r.pol} {r.size:+.0f}% in {r.month:%Y-%m}" for r in big.itertuples()) + ". Red dashed lines are the breaks found.", "2. Breaks found")

# %% [markdown]
# ## 7. Do breaks pile up in one calendar month?
# **Why:** a monitor moved or recalibrated at the start of a year would make a break in January that no policy explains. If breaks bunch in one calendar month that is a warning about data handling, not air.

# %%
cm = B.month.dt.month.value_counts().reindex(range(1, 13), fill_value=0)
fig, ax = plt.subplots(figsize=(8, 3.5)); ax.bar(cm.index, cm.values, color="#4c78a8"); ax.axhline(len(B) / 12, color="crimson", ls="--"); ax.set_xticks(range(1, 13)); ax.set_xlabel("calendar month of the break"); ax.set_ylabel("breaks")
rep.fig(fig, "break_calendar_month", f"Breaks per calendar month run from {cm.min()} to {cm.max()} (flat would be {len(B)/12:.0f}); the busiest is month {cm.idxmax()}. Month 1 has {cm[1]} breaks, {cm[1]/(len(B)/12):.1f} times the flat level.", "2. Breaks found")
rep.result("break calendar month busiest", int(cm.idxmax())); rep.result("break calendar month 1 ratio", float(cm[1] / (len(B) / 12)))

# %% [markdown]
# ## 8. How many breaks does the penalty buy?
# **Why:** to show the results do not hinge on one penalty. We rerun the search over several multipliers on the real series.

# %%
cs = [4, 6, 8, 12, 16]; nbp = {p: [] for p in POLS}
for c in cs:
    for p in POLS:
        ks = [k for k in ser if k[1] == p]; nbp[p].append(sum(len(pelt(inp[k][0], c * np.log(N), MS)) for k in ks) / len(ks))
fig, ax = plt.subplots(figsize=(7, 3.6))
for p in POLS: ax.plot(cs, nbp[p], marker="o", color=PC[p], label=p)
ax.axvline(C, color="grey", ls="--"); ax.set_xlabel("penalty multiplier c"); ax.set_ylabel("breaks per series"); ax.legend(ncol=4)
rep.fig(fig, "penalty_sensitivity", f"Breaks per series fall as the penalty grows: at c = {cs[0]} the four gases have " + ", ".join(f"{nbp[p][0]:.1f}" for p in POLS) + f" and at c = {cs[-1]} they have " + ", ".join(f"{nbp[p][-1]:.1f}" for p in POLS) + " (NO2, O3, SO2, CO).", "1. Calibration")

# %% [markdown]
# ## 9. Does monitor churn make breaks? (multi-monitor cities)
# **Why:** H10. In cities with 2 or more monitors we run the search on both the plain average and the like-for-like index and match breaks within 6 months. A plain-average break with no partner is a break that came from monitors, not air.

# %%
mk = [k for k in ser if nsC[k] >= 2]; rows = []
for k in mk:
    xr = usable(rawC[k]); 
    if not xr: continue
    xa = inp[k][0]; ia = inp[k][1]; xw, iw, _ = cp_input(rawC[k])
    ba = [ia[c] for c in pelt(xa, C * np.log(N), MS)]; bw = [iw[c] for c in pelt(xw, C * np.log(len(xw)), MS)]
    near = lambda m, L: any(abs((m.year - q.year) * 12 + m.month - q.month) <= 6 for q in L)
    rows.append((k[0], k[1], len(bw), sum(not near(m, ba) for m in bw), len(ba), sum(not near(m, bw) for m in ba)))
M = pd.DataFrame(rows, columns=["city", "pol", "raw_breaks", "raw_orphans", "adj_breaks", "adj_orphans"])
sh_raw = M.raw_orphans.sum() / max(M.raw_breaks.sum(), 1); sh_adj = M.adj_orphans.sum() / max(M.adj_breaks.sum(), 1)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.bar(["plain-average breaks with no partner", "like-for-like breaks with no partner"], [sh_raw * 100, sh_adj * 100], color=["#e15759", "#4e79a7"]); ax.set_ylabel("% of that method's breaks")
for i, v in enumerate([sh_raw, sh_adj]): ax.text(i, v * 100 + 1, f"{v*100:.0f}%", ha="center")
rep.fig(fig, "churn_made_breaks", f"In {len(M)} multi-monitor city-gas series, {M.raw_breaks.sum()} breaks were found in the plain average and {M.adj_breaks.sum()} in the like-for-like index. {sh_raw*100:.0f}% of the plain-average breaks have no like-for-like partner within 6 months, against {sh_adj*100:.0f}% the other way round.", "4. Churn and breaks")
rep.result("churn breaks: series compared", len(M)); rep.result("churn breaks: plain breaks without partner share", float(sh_raw)); rep.result("churn breaks: like-for-like breaks without partner share", float(sh_adj))

# %% [markdown]
# ## 10. Breaks by city size: single monitor against many
# **Why:** a single-monitor city series can break because the monitor was moved. Does that show up as more breaks?

# %%
sz = pd.DataFrame({"n": [nsC[k] for k in ser], "b": [nb_[k] for k in ser]}); sz["grp"] = np.where(sz.n >= 2, "2 or more monitors", "1 monitor")
g = sz.groupby("grp").b.agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(5.8, 3.6)); ax.bar(g.index, g["mean"], color=["#4c78a8", "#f28e2b"]); ax.set_ylabel("breaks per series")
for i, (m, c) in enumerate(zip(g["mean"], g["count"])): ax.text(i, m + .02, f"{m:.2f} (n={c})", ha="center")
rep.fig(fig, "breaks_by_city_size", "Breaks per series: " + ", ".join(f"{k} {g.loc[k,'mean']:.2f}" for k in g.index) + ". Few cities have several monitors, so the second bar rests on few series.", "4. Churn and breaks")

# %% [markdown]
# ## 11. Verdicts

# %%
Hv = [("H7 the search finds something", f"{allshare*100:.0f}% of real series show a break at c = {C} (null at most 5%)", allshare >= .30),
      ("H8 policy dates stand out", f"{pol_top} of 6 policy dates in the top 10%", pol_top >= 2),
      ("H9 timing cannot tell policy from economy", f"{ctl_top} recession pairs in the top 10%", ctl_top >= 1),
      ("H10 churn makes breaks", f"{sh_raw*100:.0f}% of plain-average breaks have no like-for-like partner", sh_raw >= .20)]
for h in Hv: rep.result("verdict: " + h[0], {"evidence": h[1], "held": bool(h[2])})
fig = verdict_fig(Hv)
rep.fig(fig, "verdicts_change_points", f"{sum(h[2] for h in Hv)} of {len(Hv)} hypotheses held: " + ", ".join(f"{h[0].split()[0]} {'held' if h[2] else 'failed'}" for h in Hv) + ".", "5. Verdicts")
