# %% [markdown]
# # Beijing air, part 1: rhythms, wind, and eight guesses tested
#
# Part 0 showed the file. Now I look for the patterns a forecast can use, and I test the idea the whole study stands on: **smog is carried by wind, so a station should see a change coming when a station upwind of it changes first.**
#
# **How this notebook works**
# 1. Daily, weekly and yearly rhythms of PM2.5.
# 2. How wind direction and wind speed change PM2.5.
# 3. Do neighbours move together, and how does that fade with distance?
# 4. **The compass check.** If wind blows smog from station A to station B, then A's changes should show up at B a bit later, and B's changes should NOT show up at A. I test that, and I test the same thing with the wind turned round and with calm air as controls.
# 5. Two event studies: the hours before a smog surge arrives, and before clean air arrives.
# 6. Eight guesses written down BEFORE each test, with verdicts computed from the numbers.
#
# **Words used here**
# * **Correlation**: a number from -1 to 1 for how closely two series move together. 0 means unrelated.
# * **Lead**: station A leads station B by k hours when A's change at hour t lines up with B's change at hour t+k.
# * **Alignment (cosine)**: 1 when the wind at B blows exactly from A toward B, 0 when it blows sideways, -1 when it blows from B toward A.
# * **3-hour change**: PM2.5 now minus PM2.5 three hours ago (on the log scale). Using changes removes the slow daily and seasonal waves that every station shares, so what is left is the part that could travel.
#
# **Scope.** This part uses only the development period (everything before 1 Mar 2016). The exam year is not looked at, so nothing later is chosen from it.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from reportkit import Report, stage
import bj
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(bj.OUT_DIR)
D = bj.load(); S = bj.STATIONS; t = D["t"]
dev = np.asarray(t < pd.Timestamp(bj.EXAM[0]))                 # development hours only
Dd = {k: (v[dev] if k != "t" else v[dev]) for k, v in D.items()}
td = Dd["t"]; L = np.log1p(Dd["PM2.5"]); WS, WD = Dd["WSPM"], Dd["WD"]
city = np.nanmean(L, axis=1)
ue, un, dist = bj.geometry()
print(f"development hours: {len(td):,} ({td[0]} to {td[-1]})")
HYP = {}

# %% [markdown]
# ## 1. Rhythms
# **Guess H1 (written before the test):** the winter heating season (Nov to Mar) is clearly dirtier than the rest; the median PM2.5 in those months is at least 1.5 times the median in Apr to Oct.
# **Guess H2:** office days differ little from weekends; the weekday effect is under 10%.

# %%
pm = pd.Series(np.nanmean(Dd["PM2.5"], axis=1), index=td)
mon = pm.groupby([pm.index.year, pm.index.month]).mean(); mon.index = [pd.Timestamp(y, m, 1) for y, m in mon.index]
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.plot(mon.index, mon.values, marker="o", ms=3); ax.set_ylabel("city-average PM2.5 (ug/m3)"); ax.set_title("Monthly average PM2.5 over the 12 stations")
rep.fig(fig, "monthly_city_mean", f"The city average swings from {mon.min():.0f} ug/m3 ({mon.idxmin():%b %Y}) to {mon.max():.0f} ug/m3 ({mon.idxmax():%b %Y}); a yearly wave is plain, and there is no steady drift up or down across {len(mon)} months (slope {np.polyfit(np.arange(len(mon)), mon.values, 1)[0]:+.1f} ug/m3 per month).", "1. Rhythms")
heat = pm[pm.index.month.isin([11, 12, 1, 2, 3])]; rest = pm[~pm.index.month.isin([11, 12, 1, 2, 3])]
ratio = heat.median() / rest.median()
DN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
wk = pm.groupby(pm.index.dayofweek).mean(); wk.index = DN; wk_eff = (wk.max() - wk.min()) / wk.mean()

# %%
fig, ax = plt.subplots(figsize=(8, 3.8)); seas = {"winter (Dec-Feb)": [12, 1, 2], "spring (Mar-May)": [3, 4, 5], "summer (Jun-Aug)": [6, 7, 8], "autumn (Sep-Nov)": [9, 10, 11]}
for k, mm in seas.items():
    s = pm[pm.index.month.isin(mm)]; ax.plot(range(24), s.groupby(s.index.hour).mean(), label=k)
ax.set_xlabel("hour of day"); ax.set_ylabel("city-average PM2.5"); ax.legend(fontsize=8); ax.set_title("A typical day, by season")
hr = pm.groupby(pm.index.hour).mean()
rep.fig(fig, "daily_cycle", f"PM2.5 is lowest around {hr.idxmin()}:00 ({hr.min():.0f} ug/m3) and highest around {hr.idxmax()}:00 ({hr.max():.0f}); the daily swing is {100*(hr.max()-hr.min())/hr.mean():.0f}% of the average, so the clock hour is a useful forecast input.", "1. Rhythms")
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.bar(DN, wk.values, color="#4c78a8"); ax.set_ylabel("average PM2.5"); ax.set_title("Average by weekday")
rep.fig(fig, "weekday", f"The weekday averages run from {wk.min():.0f} ug/m3 ({wk.idxmin()}) to {wk.max():.0f} ({wk.idxmax()}), a spread of {100*wk_eff:.1f}% of the mean. Weather systems last a few days and can line up with the calendar by chance, so this spread is not proof of a real weekly habit.", "1. Rhythms")
bx = pd.DataFrame({"m": pm.index.month, "v": pm.values})
fig, ax = plt.subplots(figsize=(9, 3.8)); sns.boxplot(data=bx, x="m", y="v", ax=ax, showfliers=False, color="#9ecae9"); ax.set_xlabel("month"); ax.set_ylabel("city-average PM2.5"); ax.set_title("PM2.5 by calendar month (heating season = Nov to Mar)")
rep.fig(fig, "month_box", f"The heating-season median ({heat.median():.0f} ug/m3) is {ratio:.2f} times the rest of the year ({rest.median():.0f}); the single dirtiest calendar month (by median) is month number {bx.groupby('m').v.median().idxmax()} and the cleanest is month number {bx.groupby('m').v.median().idxmin()}.", "1. Rhythms")
verdict("H1", ratio >= 1.5, f"heating-season median is {ratio:.2f} times the rest of the year (needed 1.5).")
verdict("H2", wk_eff < .10, f"weekday swing is {100*wk_eff:.1f}% (needed under 10%).")
HYP["H1 heating season at least 1.5x dirtier"] = (ratio >= 1.5, f"{ratio:.2f}x")
HYP["H2 weekday effect under 10%"] = (wk_eff < .10, f"{100*wk_eff:.1f}%")
rep.result("heating season over rest median ratio", round(float(ratio), 2))

# %% [markdown]
# ## 2. Wind
# **Guess H3:** strong wind from the north-west cleans the air: when the wind is 4 m/s or more and blows from the NW quadrant (WNW, NW, NNW, N), the median PM2.5 is under half of the median when the wind is under 1 m/s.

# %%
ph = np.radians(WD); sect = (np.round(WD / 22.5) % 16)
rows = []
for k in range(16):
    m = (sect == k) & np.isfinite(L)
    rows.append((bj.COMPASS[k], np.median(Dd["PM2.5"][m]), np.nanmedian(WS[(sect == k)])))
sec = pd.DataFrame(rows, columns=["dir", "median_pm", "median_ws"])
fig = plt.figure(figsize=(5.8, 5.8)); ax = fig.add_subplot(projection="polar"); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
ax.bar(np.radians(np.arange(16) * 22.5), sec.median_pm, width=.35, color="#e15759"); ax.set_title("Median PM2.5 by the direction the wind comes from")
rep.fig(fig, "pm_by_wind_direction", f"Smog is worst when wind comes from {sec.dir[sec.median_pm.idxmax()]} (median {sec.median_pm.max():.0f} ug/m3) and cleanest from {sec.dir[sec.median_pm.idxmin()]} ({sec.median_pm.min():.0f}); a {sec.median_pm.max()/sec.median_pm.min():.1f}x gap that depends only on where the air comes from.", "2. Wind")
bins = [0, 1, 2, 3, 4, 6, 20]; lab = ["<1", "1-2", "2-3", "3-4", "4-6", "6+"]
wsb = pd.cut(pd.Series(WS.reshape(-1)), bins, labels=lab, right=False)
fig, ax = plt.subplots(figsize=(8, 3.8))
nwq = np.isin(sect, [14, 15, 13, 0]); sq = np.isin(sect, [6, 7, 8, 5, 9]); both = {"from NW quadrant": nwq, "from SE/S quadrant": sq}
curve = {}
for k, m in both.items():
    d_ = pd.DataFrame({"v": Dd["PM2.5"].reshape(-1), "b": wsb.values, "m": m.reshape(-1)}).query("m").groupby("b", observed=True).v.median().reindex(lab); curve[k] = d_; ax.plot(lab, d_.values, marker="o", label=k)
ax.set_xlabel("wind speed (m/s)"); ax.set_ylabel("median PM2.5"); ax.legend(); ax.set_title("Stronger wind helps only when it comes from the north-west")
rep.fig(fig, "wind_speed_by_quadrant", f"From the NW quadrant the median falls from {curve['from NW quadrant']['<1']:.0f} ug/m3 in near-calm to {curve['from NW quadrant']['6+']:.0f} at 6+ m/s; from the south and south-east it goes from {curve['from SE/S quadrant']['<1']:.0f} to {curve['from SE/S quadrant']['6+']:.0f}. Wind speed alone does not clean the air; where the wind comes from decides it.", "2. Wind")
nw_strong = np.nanmedian(Dd["PM2.5"][nwq & (WS >= 4)]); calm = np.nanmedian(Dd["PM2.5"][WS < 1])
verdict("H3", nw_strong < .5 * calm, f"median with 4+ m/s from the NW quadrant is {nw_strong:.0f}, the near-calm median is {calm:.0f} (ratio {nw_strong/calm:.2f}, needed under 0.5).")
HYP["H3 strong NW wind halves PM2.5 vs calm"] = (nw_strong < .5 * calm, f"{nw_strong/calm:.2f}")
rep.result("median PM2.5 strong NW wind (ug/m3)", float(nw_strong)); rep.result("median PM2.5 calm air (ug/m3)", float(calm))

# %% [markdown]
# ## 3. Do neighbours move together?
# **Guess H4:** neighbouring stations' hourly PM2.5 is very strongly related (correlation of the log readings above 0.9 for the closest pairs) and fades slowly with distance, so most of what a neighbour could tell you is already known from the city-wide level.

# %%
C = pd.DataFrame(L, columns=S).corr()
iu = np.triu_indices(12, 1); dl = dist[iu]; cl = C.values[iu]
fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(dl, cl, s=28, color="#4c78a8"); ax.set_xlabel("distance between the two stations (km, approximate)"); ax.set_ylabel("correlation of hourly log PM2.5")
b = np.polyfit(dl, cl, 1); xs = np.linspace(dl.min(), dl.max(), 5); ax.plot(xs, np.polyval(b, xs), color="#e15759"); ax.set_title("Neighbours move together, a little less when farther")
near = cl[dl < 12]
rep.fig(fig, "corr_vs_distance", f"All {len(cl)} station pairs correlate at {cl.min():.2f} or higher; pairs under 12 km apart average {near.mean():.2f} and the farthest pairs {cl[dl > 40].mean():.2f}. The fall is only {-b[0]*10:.3f} per 10 km, so even distant stations carry nearly the same information.", "3. Neighbours")
fig, ax = plt.subplots(figsize=(7.5, 6)); sns.heatmap(C, ax=ax, cmap="mako", vmin=.7, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6}, cbar_kws={"label": "correlation"}); ax.set_title("Correlation of hourly log PM2.5 between stations")
rep.fig(fig, "corr_matrix", f"The lowest correlation anywhere is {C.values[iu].min():.2f} ({S[np.unravel_index(np.argmin(np.where(np.eye(12)==1, 9, C.values)), (12,12))[0]]} with {S[np.unravel_index(np.argmin(np.where(np.eye(12)==1, 9, C.values)), (12,12))[1]]}); the three northern stations (Dingling, Changping, Huairou) correlate {np.mean([C.loc[a,b] for a in ['Dingling','Changping','Huairou'] for b in S if b not in ['Dingling','Changping','Huairou']]):.2f} on average with the other nine, against {np.mean([C.loc[a,b] for a in S if a not in ['Dingling','Changping','Huairou'] for b in S if b not in ['Dingling','Changping','Huairou'] and a!=b]):.2f} among those nine.", "3. Neighbours")
verdict("H4", near.max() > .9, f"the closest pairs (under 12 km) reach {near.max():.2f}; the slope with distance is {b[0]*10:.3f} per 10 km.")
HYP["H4 close pairs correlate above 0.9"] = (near.max() > .9, f"max {near.max():.2f}")
rep.result("highest pair correlation", round(float(cl.max()), 3)); rep.result("lowest pair correlation", round(float(cl.min()), 3))

# %% [markdown]
# ## 4. The compass check (the heart of the idea)
# For each pair (A, B) and each hour I compute the **alignment** of the wind at B: how much it blows from A toward B. I then compare 3-hour changes of A with the 3-hour changes of B shifted by k hours.
# * **Guess H5:** when the wind is aligned (alignment above 0.8, speed at least 2 m/s), A leads B: the correlation at shifts of +1 to +3 hours is higher than at shifts of -1 to -3, for at least 65% of pairs.
# * **Guess H6 (control):** with the wind turned round (alignment below -0.8), the lead flips: B leads A, so the same score is negative for at least 65% of pairs.
# * **Guess H7 (control):** in nearly calm air (under 1 m/s) there is no lead either way: the average score is within 0.01 of zero.
# If H6 and H7 fail, the "lead" in H5 would be an artefact of how the series are built, with wind playing no part.

# %%
A3 = L - bj.lag(L, 3)                                          # 3-hour change
KS = list(range(-4, 7))
def lead_curves(cond):
    """cond(i, j) returns a boolean hour mask for the pair. Returns array (12, 12, len(KS)) of correlations corr(A_j(t), A_i(t+k))."""
    out = np.full((12, 12, len(KS)), np.nan)
    for i in range(12):
        for j in range(12):
            if i == j: continue
            m = cond(i, j)
            if m.sum() < 400: continue
            for a, k in enumerate(KS):
                x = A3[:, j]; y = np.roll(A3[:, i], -k); mm = m & np.isfinite(x) & np.isfinite(y)
                if mm.sum() > 300: out[i, j, a] = np.corrcoef(x[mm], y[mm])[0, 1]
    return out
def align(i, j): return ue[i, j] * np.sin(ph[:, i]) + un[i, j] * np.cos(ph[:, i])    # cos of angle between "toward j" and "wind from"
cA = lead_curves(lambda i, j: (align(i, j) > .8) & (WS[:, i] >= 2))
cR = lead_curves(lambda i, j: (align(i, j) < -.8) & (WS[:, i] >= 2))
cC = lead_curves(lambda i, j: (WS[:, i] < 1) & (dist[i, j] < 25))
pos = [a for a, k in enumerate(KS) if 1 <= k <= 3]; neg = [a for a, k in enumerate(KS) if -3 <= k <= -1]
def score(c): return np.nanmean(c[:, :, pos], axis=2) - np.nanmean(c[:, :, neg], axis=2)     # (i, j) positive = j leads i
sA, sR, sC = score(cA), score(cR), score(cC)
fig, ax = plt.subplots(figsize=(8.5, 4)); 
for c, nm, col in [(cA, "wind aligned (A upwind of B)", "#4c78a8"), (cR, "wind reversed (B upwind of A)", "#e15759"), (cC, "near-calm air", "#7f7f7f")]:
    mc = np.nanmean(c, axis=(0, 1)); ax.plot(KS, mc, marker="o", label=nm, color=col)
ax.axvline(0, color="k", lw=.6); ax.set_xlabel("shift k (hours): positive means A is compared with B k hours LATER"); ax.set_ylabel("correlation of 3-hour changes"); ax.legend(fontsize=8); ax.set_title("Average lead-lag curve over all station pairs")
mA, mR, mC = np.nanmean(cA, axis=(0, 1)), np.nanmean(cR, axis=(0, 1)), np.nanmean(cC, axis=(0, 1))
rep.fig(fig, "lead_lag_curves", f"With aligned wind the curve leans toward positive shifts (mean at +1..+3 h {np.nanmean(mA[pos]):.3f} against {np.nanmean(mA[neg]):.3f} at -1..-3 h); with the wind reversed it leans the other way ({np.nanmean(mR[pos]):.3f} against {np.nanmean(mR[neg]):.3f}); in calm air the two sides are {np.nanmean(mC[pos]):.3f} and {np.nanmean(mC[neg]):.3f}.", "4. The compass check")
fa, fr = np.nanmean(sA[np.isfinite(sA)] > 0), np.nanmean(sR[np.isfinite(sR)] < 0); mc_ = np.nanmean(sC)
verdict("H5", fa >= .65, f"{100*fa:.0f}% of the {int(np.isfinite(sA).sum())} usable pairs lead in the wind direction (needed 65%); mean score {np.nanmean(sA):+.4f}.")
verdict("H6", fr >= .65, f"with the wind reversed, {100*fr:.0f}% of the {int(np.isfinite(sR).sum())} usable pairs flip the lead (needed 65%); mean score {np.nanmean(sR):+.4f}.")
verdict("H7", abs(mc_) < .01, f"in near-calm air the mean score is {mc_:+.4f} (needed within 0.01 of zero).")
HYP["H5 aligned wind: upwind station leads in 65% of pairs"] = (fa >= .65, f"{100*fa:.0f}%"); HYP["H6 reversed wind flips the lead"] = (fr >= .65, f"{100*fr:.0f}%"); HYP["H7 calm air shows no lead"] = (abs(mc_) < .01, f"{mc_:+.4f}")
rep.result("share of pairs leading with the wind (%)", round(float(100 * fa), 1)); rep.result("share of pairs flipping when wind reverses (%)", round(float(100 * fr), 1)); rep.result("mean lead score, aligned wind", round(float(np.nanmean(sA)), 4)); rep.result("mean lead score, calm air", round(float(mc_), 4))

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a, (m, nm) in zip(ax, [(sA, "wind aligned"), (sR, "wind reversed"), (sC, "near-calm")]):
    sns.heatmap(pd.DataFrame(m, index=S, columns=S), ax=a, cmap="RdBu_r", center=0, vmin=-.3, vmax=.3, cbar=a is ax[2], xticklabels=True, yticklabels=a is ax[0]); a.set_title(nm); a.set_xlabel("station A (the one that may lead)"); a.set_ylabel("station B (the one that follows)" if a is ax[0] else "")
    a.tick_params(labelsize=7)
rep.fig(fig, "lead_matrix", f"Red cells mean A leads B. With aligned wind {int((np.nan_to_num(sA)>0.02).sum())} cells are clearly red (above +0.02) and {int((np.nan_to_num(sA)<-0.02).sum())} clearly blue; with the wind reversed the pattern is mirrored ({int((np.nan_to_num(sR)<-0.02).sum())} blue, {int((np.nan_to_num(sR)>0.02).sum())} red), and in calm air almost nothing is coloured ({int((abs(np.nan_to_num(sC))>0.02).sum())} cells beyond 0.02).", "4. The compass check")
fig, ax = plt.subplots(figsize=(6.8, 6)); lat = np.array([bj.COORD[s][0] for s in S]); lon = np.array([bj.COORD[s][1] for s in S])
ax.scatter(lon, lat, s=60, color="k", zorder=3)
for s_, x, y in zip(S, lon, lat): ax.annotate(s_, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
top = np.dstack(np.unravel_index(np.argsort(-np.nan_to_num(sA).ravel())[:14], (12, 12)))[0]
for i, j in top: ax.annotate("", xy=(lon[i], lat[i]), xytext=(lon[j], lat[j]), arrowprops=dict(arrowstyle="->", color="#e15759", lw=1.6, alpha=.8))
ax.set_aspect(1.3); ax.set_title("The 14 strongest 'A leads B' pairs under aligned wind")
w_ = np.array([np.degrees(np.arctan2(lon[i]-lon[j], lat[i]-lat[j])) % 360 for i, j in top])
rep.fig(fig, "lead_map", f"The strongest leaders (score up to {np.nanmax(sA):+.3f}) are not all one direction: the arrows point at bearings from {np.min(w_):.0f} to {np.max(w_):.0f} degrees, which fits winds that come from many sides. The map positions are approximate, so I trust the pattern more than any single arrow.", "4. The compass check")

# %% [markdown]
# **Guess H8:** the lag at which an upwind station's changes line up best with the downwind station grows with the distance and shrinks with the wind speed, the way a travel time (distance divided by speed) would. I test it as: among aligned-wind pairs more than 15 km apart, the best lag (1 to 6 hours) has a positive rank correlation with distance divided by the average wind speed.

# %%
bestlag, trav, dd_ = [], [], []
for i in range(12):
    for j in range(12):
        if i == j or dist[i, j] < 15 or not np.isfinite(cA[i, j]).any(): continue
        m = (align(i, j) > .8) & (WS[:, i] >= 2)
        cc = cA[i, j, [KS.index(k) for k in range(1, 7)]]
        if np.isfinite(cc).all():
            bestlag.append(1 + int(np.argmax(cc))); trav.append(dist[i, j] / (3.6 * np.nanmean(WS[m, i]))); dd_.append(dist[i, j])
bestlag, trav = np.array(bestlag), np.array(trav)
rho, pv = stats.spearmanr(trav, bestlag)
fig, ax = plt.subplots(figsize=(6.5, 4.2)); ax.scatter(trav, bestlag + np.random.default_rng(0).uniform(-.12, .12, len(bestlag)), s=26, color="#4c78a8"); ax.set_xlabel("distance / average wind speed (hours of travel)"); ax.set_ylabel("best lag found in the data (hours)")
ax.plot([0, 6], [0, 6], color="k", lw=.7, ls="--", label="equal"); ax.legend(); ax.set_title("Does the data lag match a travel time?")
rep.fig(fig, "travel_time", f"Across {len(bestlag)} aligned pairs the best lag and the travel time have a rank correlation of {rho:+.2f} (p={pv:.3f}); travel times run from {trav.min():.1f} to {trav.max():.1f} hours while the best lags sit between {bestlag.min()} and {bestlag.max()} hours.", "4. The compass check")
verdict("H8", rho > 0 and pv < .05, f"rank correlation {rho:+.2f}, p={pv:.3f} over {len(bestlag)} pairs.")
HYP["H8 best lag grows with distance/speed"] = (bool(rho > 0 and pv < .05), f"rho {rho:+.2f}, p {pv:.3f}")
rep.result("lag vs travel-time rank correlation", round(float(rho), 3))

# %% [markdown]
# ## 5. Event study: what do the upwind stations show before a surge or a clearing?
# A **surge** at station B is an hour tau where PM2.5 is 150 or more but was under 75 six hours earlier, and there was no other surge at B in the 12 hours before. A **clearing** is the mirror: 150 or more six hours earlier, under 75 now. For each event I take the wind at B at tau minus 6 hours, split the other stations into upwind (weighted by alignment) and downwind (weights with the wind turned round), and follow each group's average level from 12 hours before to the event.
# **Guess H9:** before a surge, the upwind group rises earlier than the downwind group: at 3 hours before the event, upwind has risen more than downwind (compared with 12 hours before), and the gap is positive.

# %%
P_ = Dd["PM2.5"]; wU = bj.weights(Dd, "up", 25.0); wDn = bj.weights(Dd, "down", 25.0)
def events(kind):
    ev = []
    for i in range(12):
        x = P_[:, i]; last = -99
        for tau in range(18, len(x)):
            a, b = x[tau - 6], x[tau]
            ok = (a < bj.CLEAN and b >= bj.HAZE) if kind == "surge" else (a >= bj.HAZE and b < bj.CLEAN)
            if ok and tau - last > 12 and np.isfinite(x[tau - 12]): ev.append((tau, i)); last = tau
    return np.array(ev)
def composite(ev, w):
    offs = np.arange(-12, 1); out = np.full((len(ev), len(offs)), np.nan)
    for q, o in enumerate(offs):
        ww = w[ev[:, 0] - 6, ev[:, 1], :]; vv = L[ev[:, 0] + o]; ok = np.isfinite(vv); den = (ww * ok).sum(1)
        out[:, q] = np.where(den > 1e-4, (ww * np.nan_to_num(vv) * ok).sum(1) / np.maximum(den, 1e-9), np.nan)
    return offs, out
res = {}
for kind in ("surge", "clearing"):
    ev = events(kind); offs, up = composite(ev, wU); _, dn = composite(ev, wDn)
    tg = L[ev[:, 0][:, None] + offs[None], ev[:, 1][:, None]]
    base = lambda a: a - a[:, [0]]
    res[kind] = (ev, offs, base(tg), base(up), base(dn))
for kind, nm in (("surge", "surge arrives"), ("clearing", "clearing arrives")):
    ev, offs, tg, up, dn = res[kind]
    fig, ax = plt.subplots(figsize=(8, 4)); 
    for a, lab_, col in [(tg, "the station itself", "k"), (up, "upwind stations", "#4c78a8"), (dn, "downwind stations", "#e15759")]:
        m = np.nanmean(a, 0); se = np.nanstd(a, 0) / np.sqrt(np.isfinite(a).sum(0)); ax.plot(offs, m, label=lab_, color=col); ax.fill_between(offs, m - 1.96 * se, m + 1.96 * se, color=col, alpha=.15)
    ax.axvline(-6, color="gray", ls=":"); ax.set_xlabel(f"hours relative to when the {nm}"); ax.set_ylabel("change in log PM2.5 since 12 h before"); ax.legend(fontsize=8); ax.set_title(f"{len(ev)} events: before the {nm.split()[0]}")
    i3 = list(offs).index(-3); gap = np.nanmean(up[:, i3]) - np.nanmean(dn[:, i3]); res[kind] += (gap,)
    rep.fig(fig, f"event_{kind}", f"Across {len(ev)} {kind} events, 3 hours before the event the upwind group has moved {np.nanmean(up[:, i3]):+.2f} log units since 12 hours earlier and the downwind group {np.nanmean(dn[:, i3]):+.2f} (gap {gap:+.2f}); the station itself has moved {np.nanmean(tg[:, i3]):+.2f}.", "5. Events")
gs = res["surge"][-1]
_, _o, _tg, _up, _dn, _g = res["surge"]; i3 = list(_o).index(-3); dif = (_up[:, i3] - _dn[:, i3]); dif = dif[np.isfinite(dif)]
bs = np.array([np.random.default_rng(k).choice(dif, len(dif)).mean() for k in range(500)]); lo, hi = np.percentile(bs, [2.5, 97.5])
verdict("H9", lo > 0, f"3 h before a surge the upwind group is {gs:+.3f} log units above the downwind group (95% range {lo:+.3f} to {hi:+.3f} over {len(dif)} events; confirmed only if the range stays above zero).")
HYP["H9 upwind rises before downwind ahead of a surge"] = (bool(lo > 0), f"{gs:+.3f}, range {lo:+.3f} to {hi:+.3f}")
rep.result("surge events in development data", int(len(res['surge'][0]))); rep.result("clearing events in development data", int(len(res['clearing'][0]))); rep.result("surge: upwind minus downwind at -3 h (log units)", round(float(gs), 3))
rep.result("clearing: upwind minus downwind at -3 h (log units)", round(float(res['clearing'][-1]), 3))

# %%
ev = res["surge"][0]; mon_ = pd.Series(td[ev[:, 0]].month).value_counts().sort_index().reindex(range(1, 13), fill_value=0)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); ax.flat[0].bar(mon_.index, mon_.values, color="#e15759"); ax.flat[0].set_xlabel("month"); ax.flat[0].set_ylabel("surge events"); ax.flat[0].set_title("When surges arrive")
sc = pd.Series([S[i] for i in ev[:, 1]]).value_counts().reindex(S).fillna(0); ax.flat[1].barh(sc.index, sc.values, color="#e15759"); ax.flat[1].set_xlabel("surge events"); ax.flat[1].set_title("Where surges arrive")
rep.fig(fig, "surge_when_where", f"{len(ev)} surges in the development data; {100*mon_[[11,12,1,2,3]].sum()/mon_.sum():.0f}% fall in the heating months and the busiest station is {sc.idxmax()} ({int(sc.max())} surges, {int(sc.min())} at the quietest). Surges are rare and mostly in winter, so an alarm has to be judged by how many of its warnings come true (precision) and how many surges it catches (recall), and the overall average error says little about it.", "5. Events")
hrs_ = pd.Series(td[ev[:, 0]].hour).value_counts().reindex(range(24), fill_value=0)
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.bar(hrs_.index, hrs_.values, color="#f28e2b"); ax.set_xlabel("hour of day the surge reaches 150"); ax.set_ylabel("events")
rep.fig(fig, "surge_hour", f"Surges reach 150 ug/m3 most often at {hrs_.idxmax()}:00 ({int(hrs_.max())} events) and least at {hrs_.idxmin()}:00 ({int(hrs_.min())}); the {int(hrs_.loc[[0,1,2,3,4,5,6,7]].sum())} events between midnight and 07:00 are {100*hrs_.loc[0:7].sum()/hrs_.sum():.0f}% of all.", "5. Events")

# %% [markdown]
# ## 6. Own memory and horizon
# **Why:** before adding any neighbour, how far ahead does a station's own past predict its own PM2.5? This sets how much room a neighbour has to add anything.

# %%
lags = np.arange(1, 73); ac = np.array([np.nanmean([pd.Series(L[:, i]).autocorr(k) for i in range(12)]) for k in lags])
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.plot(lags, ac); ax.axvline(24, color="gray", ls=":"); ax.set_xlabel("hours back"); ax.set_ylabel("autocorrelation of log PM2.5 (mean over stations)"); ax.set_title("How long does a station remember itself?")
rep.fig(fig, "autocorrelation", f"The correlation with the reading 1 hour ago is {ac[0]:.2f}, 6 hours ago {ac[5]:.2f}, 24 hours ago {ac[23]:.2f} and 72 hours ago {ac[71]:.2f}; it falls fastest in the first 12 hours, which is where an extra source of information has the most to add.", "6. Own memory")
d1 = np.nanstd(L - bj.lag(L, 1)); d6 = np.nanstd(L - bj.lag(L, 6)); d24 = np.nanstd(L - bj.lag(L, 24))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); hs = [1, 3, 6, 12, 24]; sd = [np.nanstd(L - bj.lag(L, h)) for h in hs]; ax.bar([str(h) for h in hs], sd, color="#4c78a8"); ax.set_xlabel("hours ahead"); ax.set_ylabel("typical size of the change (std of log difference)")
rep.fig(fig, "change_size", f"A reading typically moves by {sd[0]:.2f} log units in 1 hour, {sd[2]:.2f} in 6 and {sd[4]:.2f} in 24; that is a factor of about {np.exp(sd[0]):.2f}, {np.exp(sd[2]):.2f} and {np.exp(sd[4]):.2f}, which is what any forecast of that horizon has to beat.", "6. Own memory")
rep.result("autocorrelation at 1 h", round(float(ac[0]), 3)); rep.result("autocorrelation at 24 h", round(float(ac[23]), 3))

# %% [markdown]
# ## 7. Scoreboard of the guesses
# Written down before each test; verdicts above are computed from the numbers.

# %%
tab = pd.DataFrame([(k, "confirmed" if v[0] else "rejected", v[1]) for k, v in HYP.items()], columns=["guess", "verdict", "number"]); display(tab)
fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(tab) + .8)); ax.axis("off")
tb = ax.table(cellText=tab.values, colLabels=tab.columns, loc="center", cellLoc="left", colWidths=[.55, .13, .32]); tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.5)
for r in range(len(tab)): tb[r + 1, 1].set_facecolor("#c7e9c0" if tab.verdict[r] == "confirmed" else "#fcbba1")
nok = int((tab.verdict == "confirmed").sum())
rep.fig(fig, "hypothesis_scoreboard", f"{nok} of {len(tab)} written-down guesses were confirmed and {len(tab)-nok} rejected; the compass check (H5 to H8) and the surge study (H9) decide whether wind-aware neighbour features have a physical reason to work.", "7. Scoreboard")
rep.result("guesses confirmed", f"{nok} of {len(tab)}")
print(rep.count(), "figures so far")
