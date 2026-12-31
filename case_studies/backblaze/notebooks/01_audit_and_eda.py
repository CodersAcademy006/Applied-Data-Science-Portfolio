# %% [markdown]
# # Backblaze Drive Stats, part 1: one row per drive, survival curves, failure rates, SMART audit
#
# **The question.** How long do drives live, and does that depend on maker, model, size and age? This is a **time-to-event** question, so a plain average or a plain classifier gives wrong answers. The right tools are survival curves.
#
# **The key idea, in plain words.** The files have one row per drive per day. A drive that is still running at the end of the data has not failed *yet*. I cannot say it "survived forever", only that it survived at least this long. That is called **censoring**. Throwing those drives away would make drives look much more fragile than they are. Counting them as healthy forever would make drives look too sturdy. A survival curve uses them for exactly as long as they were watched, and no longer.
#
# **Words used here**
# * **Censored**: still running (or left the files without a failure) when the data ended. We know a minimum lifetime only.
# * **Age**: the drive's power-on hours (SMART 9) divided by 24. It tells how old a drive was the first day I saw it.
# * **Delayed entry**: a drive that was 4 years old on the first day of the quarter is only watched from age 4 onward. It must not count as "at risk" at age 1, because a drive that died at age 1 is not in the files at all.
# * **Kaplan-Meier (KM) curve**: the chance a drive is still alive at age t. Built by multiplying, at each failure age, the share of at-risk drives that survived.
# * **Hazard**: the failure rate at a given age, per drive-year.
# * **AFR (annualised failure rate)**: failures divided by drive-years watched, as a percent.
# * **Log-rank test**: asks whether two or more survival curves could come from the same population.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from data import SMOKE, OUT, MAKER_COLOR, prepare, smart_id, maker, HORIZON
import survival as sv
from pred import single_feature_auc, w_auc, RULE_IDS
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT)
YR = 365.25
T, days, lab, log = prepare()
days["maker"] = days.model.astype(str).map(maker)
U = T[T.usable].copy()
MIN_DRIVES = 50 if SMOKE else 500        # a model needs this many drives to get its own curve
SMALL_DAYS = 20_000                      # under this many drive-days a model counts as a small fleet (an assumption, same order as Backblaze's own cut-off)
print(f"{len(T):,} drives; {len(U):,} usable for age analysis ({100*U.shape[0]/len(T):.1f}%); {int(U.event.sum()):,} failures; {int(U.exposure_days.sum()/YR):,} drive-years")
print("drives with unknown or impossible age (dropped from age curves):", int((~T.age_known).sum()))

# %% [markdown]
# ## 1. From a million rows to one row per drive
# **Why:** failure happens once per drive. If I keep one row per drive-day, a drive that lived 400 days appears 400 times and counts 400 times in every average. Collapsing to one row per drive puts each drive in once. Each row records: first day seen, last day seen, failed or still running, and the age at the first day.

# %%
T[["serial_number", "model", "maker", "first_date", "last_date", "n_days", "event", "status", "age_in", "age_out"]].sample(8, random_state=3)

# %%
rng = np.random.default_rng(5)
healthy_pick = U[U.event == 0].sample(40, random_state=5)
fail_pick = U[U.event == 1].sample(min(10, int(U.event.sum())), random_state=5)
sel = pd.concat([healthy_pick, fail_pick]).sample(frac=1, random_state=1).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 6))
for i, r in sel.iterrows():
    c = "#c0392b" if r.event else "#4c78a8"
    ax.plot([r.age_in / YR, r.age_out / YR], [i, i], color=c, lw=1.6, alpha=.85)
    ax.scatter(r.age_out / YR, i, marker="x" if r.event else "o", color=c, s=28, zorder=3)
ax.set_yticks([]); ax.set_xlabel("drive age (years)"); ax.set_title("Each line is one drive, watched from the day it entered the files")
ax.plot([], [], color="#c0392b", marker="x", label="failed (end of line = failure)"); ax.plot([], [], color="#4c78a8", marker="o", label="still running or left the files (censored)"); ax.legend(loc="lower right")
fr = T.event.mean()
rep.fig(fig, "swimlane_censoring", f"A random picture of the fleet (40 healthy drives plus 10 failed, over-sampled on purpose so some failures show). In the real fleet only {100*fr:.2f}% of drives failed in this window; the other {100*(1-fr):.2f}% are censored, meaning we only know they lived at least as long as the line. The lines start at very different ages, because each drive was already some age when the files began.", "1. One row per drive")

# %%
st = T.status.value_counts()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].barh(st.index[::-1], st.values[::-1], color=["#4c78a8", "#aaa", "#c0392b"][::-1][:len(st)] if len(st) == 3 else "#4c78a8"); ax[0].set_xlabel("drives"); ax[0].set_title("What happened to each drive")
for i, v in enumerate(st.values[::-1]): ax[0].text(v, i, f" {v:,} ({100*v/len(T):.2f}%)", va="center", fontsize=8)
ax[0].set_xlim(0, st.max() * 1.45)
ax[1].hist(T.n_days, bins=40, color="#4c78a8"); ax[1].set_xlabel("days watched"); ax[1].set_ylabel("drives"); ax[1].set_title("How long each drive was watched")
full = (T.n_days >= T.n_days.max() - 2).mean()
rep.fig(fig, "status_and_days_watched", f"{100*st.get('still running', 0)/len(T):.2f}% of drives were still running on the last day, {100*st.get('left the data without failing', 0)/len(T):.2f}% left the files without a failure flag (retired or moved) and {100*st.get('failed', 0)/len(T):.2f}% failed. {100*full:.0f}% of drives were watched for the whole window, so most of the information is long, quiet observation with rare failures.", "1. One row per drive")

# %%
ak = U.age_in / YR
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].hist(ak, bins=40, color="#7570b3"); ax[0].set_xlabel("age on the first day seen (years)"); ax[0].set_ylabel("drives"); ax[0].set_title("Drives enter the files at every age")
ok = U.dropna(subset=["first_h9", "last_h9"]); ok = ok[ok.n_days > 10]
hpd = (ok.last_h9 - ok.first_h9) / (ok.n_days - 1)
ax[1].hist(hpd.clip(0, 60), bins=50, color="#1b9e77"); ax[1].axvline(24, color="k", ls="--", lw=1); ax[1].set_xlabel("power-on hours added per calendar day"); ax[1].set_title("Does SMART 9 count real hours?")
good = ((hpd > 20) & (hpd < 28)).mean()
rep.fig(fig, "age_at_entry_and_hours_check", f"Median age on the first day is {ak.median():.1f} years and {100*(ak > 1).mean():.0f}% of drives were already over a year old, so I must start watching each drive at its own age (delayed entry). SMART 9 adds between 20 and 28 hours per day for {100*good:.0f}% of drives (the dashed line is 24), so I accept it as an age clock.", "1. One row per drive")

# %%
def km_of(df): return sv.km(df.age_in.to_numpy(), df.age_out.to_numpy(), df.event.to_numpy())
MIN_RISK = 10 if SMOKE else 30
def trim(c, min_risk=MIN_RISK): return c[c.n_risk >= min_risk]
all_km = km_of(U); all_tr = trim(all_km)
naive = sv.km(np.zeros(len(U)), U.age_out.to_numpy(), U.event.to_numpy())                   # wrong: pretends every drive was watched from age 0
since = sv.km(np.zeros(len(U)), U.n_days.to_numpy(), U.event.to_numpy())                    # watched time only, ignores age
tmax = all_tr.time.max() if len(all_tr) else 3 * YR
fig, ax = plt.subplots(figsize=(8, 4.4))
for c, lbl, col in [(all_tr, "delayed entry (correct)", "#1b9e77"), (trim(naive), "everyone starts at age 0 (wrong)", "#c0392b"), (trim(since), "time since first seen (ignores age)", "#888")]:
    x, y, _, _ = sv.step_xy(c, tmax); ax.step(x / YR, y, where="post", label=lbl, color=col, lw=2)
ax.set_xlabel("age (years)"); ax.set_ylabel("chance still alive"); ax.set_title("The same drives, three ways to count them"); ax.legend()
s_ok, s_bad, s_since = sv.km_at(all_tr, 3 * YR)[0], sv.km_at(trim(naive), 3 * YR)[0], sv.km_at(trim(since), 3 * YR)[0]
rep.fig(fig, "why_delayed_entry", f"Chance a drive is alive at age 3: {100*s_ok:.2f}% with delayed entry, {100*s_bad:.2f}% if every drive is wrongly assumed to be watched since birth, {100*s_since:.2f}% if age is ignored. The gap between the first two is {abs(s_ok - s_bad)*100:.2f} percentage points; it is the cost of ignoring that old drives were only seen after they had already survived.", "1. One row per drive")

# %% [markdown]
# ## 2. Hypotheses, written before looking at the curves
# I write down what I expect so the data can prove me wrong. Each gets a verdict computed in code in section 7.
#
# | # | What I expect | Test |
# |---|---|---|
# | H1 | Young drives (under 1 year) fail more often than drives aged 1 to 3 years (infant deaths) | failure-rate ratio with 95% range |
# | H2 | Old drives (5 years or more) fail more often than drives aged 1 to 3 | failure-rate ratio with 95% range |
# | H3 | The four makers do not have the same survival curve | log-rank test |
# | H4 | Bigger drives (12 TB and up) fail more often than smaller ones | failure-rate ratio with 95% range |
# | H5 | A drive that already had re-mapped sectors (SMART 5 above zero) on the first day fails more often | failure-rate ratio with 95% range |
# | H6 | Failure rates of small fleets are more extreme and less reliable than those of big fleets | rank correlation of distance from the overall rate with fleet size |
# | H7 | The SMART counters 187 and 188 are only reported by some makers | share filled by maker |
# | H8 | A SMART reading in the last days before failure is a symptom of a failure already under way, so it must be handled with care in a prediction | leak check, section 8 |

# %% [markdown]
# ## 3. Survival curves
# **Why Kaplan-Meier:** it is the standard honest estimate when some drives are still running. I write it by hand (about 15 lines in `src/survival.py`) and check it against a hand-worked example in the tests. The shaded band is a 95% range (log-log Greenwood). I cut each curve where fewer than 30 drives are still at risk (10 in the tiny smoke run), because the tail of a curve built on a handful of drives is not trustworthy.

# %%
x, y, lo, hi = sv.step_xy(all_tr, tmax)
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.step(x / YR, y, where="post", color="#1b9e77", lw=2); ax.fill_between(x / YR, lo, hi, step="post", color="#1b9e77", alpha=.25)
ax.set_xlabel("age (years)"); ax.set_ylabel("chance a drive is still alive"); ax.set_title("Kaplan-Meier survival of the whole fleet")
ax2 = ax.twinx(); grid = np.arange(0, tmax + 1, YR)
nr = [(((U.age_in < t) & (U.age_out >= t)).sum()) for t in grid]
ax2.bar(grid / YR, nr, width=.3, alpha=.12, color="k"); ax2.set_ylabel("drives at risk at that age"); ax2.set_yscale("log"); ax2.grid(False)
surv = {k: sv.km_at(all_tr, k * YR) for k in (1, 2, 3, 4, 5)}
low_ok = {k: v for k, v in surv.items() if k * YR <= tmax}
rep.fig(fig, "km_overall", "Chance a drive is still alive: " + ", ".join(f"{100*v[0]:.2f}% at {k} y (range {100*v[1]:.2f} to {100*v[2]:.2f})" for k, v in low_ok.items()) + f". The curve stops at age {tmax/YR:.1f} years where fewer than {MIN_RISK} drives remain at risk. The grey bars show how many drives each age is built on.", "2. Survival curves")
rep.result("KM survival at 3 years", float(sv.km_at(all_tr, 3 * YR)[0]))
rep.result("KM survival at 5 years", float(sv.km_at(all_tr, 5 * YR)[0]) if 5 * YR <= tmax else "beyond data")

# %%
mk_cnt = U.groupby("maker").agg(n=("event", "size"), f=("event", "sum"))
mk_ok = mk_cnt[(mk_cnt.f >= 5) & (mk_cnt.n >= MIN_DRIVES)].index.tolist()
print("makers with their own curve:", mk_ok, "| skipped:", sorted(set(mk_cnt.index) - set(mk_ok)))
Um = U[U.maker.isin(mk_ok)]
chi, dof, p_mk = sv.logrank(Um.age_in.to_numpy(), Um.age_out.to_numpy(), Um.event.to_numpy(), Um.maker.to_numpy())
fig, ax = plt.subplots(figsize=(8.5, 4.6)); s5 = {}
for m in mk_ok:
    c = trim(km_of(Um[Um.maker == m]))
    if len(c) < 2: print("skipped curve (too few drives at risk):", m); continue
    x, y, lo, hi = sv.step_xy(c, c.time.max())
    ax.step(x / YR, y, where="post", color=MAKER_COLOR[m], lw=2, label=f"{m} ({mk_cnt.n[m]:,} drives, {int(mk_cnt.f[m])} failures)"); ax.fill_between(x / YR, lo, hi, step="post", color=MAKER_COLOR[m], alpha=.2)
    s5[m] = sv.km_at(c, min(3 * YR, c.time.max()))[0]
ax.set_xlabel("age (years)"); ax.set_ylabel("chance still alive"); ax.set_title(f"Survival by maker (log-rank p = {p_mk:.2g})"); ax.legend(fontsize=8)
worst, best = min(s5, key=s5.get), max(s5, key=s5.get)
rep.fig(fig, "km_by_maker", f"Log-rank test across {len(mk_ok)} makers: chi-square {chi:.1f}, p = {p_mk:.2g}, so the curves {'differ more than chance would explain' if p_mk < .05 else 'are not clearly different at the 5% level'}. At age 3 the lowest is {worst} ({100*s5[worst]:.2f}%) and the highest {best} ({100*s5[best]:.2f}%). Bands that overlap mean the data cannot separate those makers.", "2. Survival curves")
rep.result("logrank by maker p", float(p_mk))

# %%
mc = U.groupby("model").agg(n=("event", "size"), f=("event", "sum"), maker=("maker", "first")).sort_values("n", ascending=False)
big = mc[(mc.n >= MIN_DRIVES) & (mc.f >= 3)].head(8)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.1, 1]}, layout="constrained"); rows = []
for i, (m, r) in enumerate(big.iterrows()):
    c = trim(km_of(U[U.model == m]))
    if len(c) == 0: continue
    x, y, lo, hi = sv.step_xy(c, c.time.max()); ax[0].step(x / YR, y, where="post", lw=1.8, color=f"C{i}", label=m[:22])
    tt = min(3 * YR, c.time.max()); s, l, h = sv.km_at(c, tt); rows.append((m, s, l, h, tt / YR, r.n, r.f))
ax[0].set_xlabel("age (years)"); ax[0].set_ylabel("chance still alive"); ax[0].set_title("Survival of the largest models"); ax[0].legend(fontsize=7)
R = pd.DataFrame(rows, columns=["model", "s", "lo", "hi", "t", "n", "f"]).sort_values("s")
ax[1].errorbar(R.s * 100, range(len(R)), xerr=[np.clip((R.s - R.lo) * 100, 0, None), np.clip((R.hi - R.s) * 100, 0, None)], fmt="o", color="#333", capsize=3)
ax[1].set_yticks(range(len(R))); ax[1].set_yticklabels([f"{m[:20]} ({t:.1f}y)" for m, t in zip(R.model, R.t)], fontsize=8); ax[1].set_xlabel("chance alive at age 3 y (or the last trusted age shown in brackets), % with 95% range"); ax[1].set_title("Compared with ranges")
overl = (R.hi.min() >= R.lo.max())
rep.fig(fig, "km_by_model", f"For the {len(R)} largest models the chance of surviving to age 3 (or the last age with {MIN_RISK} drives at risk) runs from {100*R.s.min():.2f}% ({R.model.iloc[0]}) to {100*R.s.max():.2f}% ({R.model.iloc[-1]}). The widest range is {100*(R.hi-R.lo).max():.2f} points wide ({R.model.iloc[int((R.hi-R.lo).values.argmax())]}); {'all ranges overlap, so no model is clearly better or worse' if overl else 'at least two ranges do not overlap, so some models really differ'}.", "2. Survival curves")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for m in mk_ok:
    d = U[U.maker == m]; na = sv.nelson_aalen(d.age_in.to_numpy(), d.age_out.to_numpy(), d.event.to_numpy()); na = na[na.time <= trim(km_of(d)).time.max()] if len(trim(km_of(d))) else na
    ax[0].step(na.time / YR, na.H, where="post", color=MAKER_COLOR[m], label=m, lw=1.8)
    c = trim(km_of(d))
    if len(c) > 3: ax[1].plot(np.log(c.time / YR + 1e-9), np.log(-np.log(np.clip(c.S, 1e-12, 1 - 1e-12))), color=MAKER_COLOR[m], lw=1.6)
ax[0].set_xlabel("age (years)"); ax[0].set_ylabel("cumulative hazard"); ax[0].set_title("Cumulative hazard (Nelson-Aalen)"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("log age"); ax[1].set_ylabel("log(-log survival)"); ax[1].set_title("Parallel lines would mean proportional hazards")
slopes = {}
for m in mk_ok:
    c = trim(km_of(U[U.maker == m])); c = c[(c.S > 0) & (c.S < 1) & (c.time > 30)]
    if len(c) > 5: slopes[m] = np.polyfit(np.log(c.time / YR), np.log(-np.log(c.S)), 1)[0]
Hy = {m: float(sv.nelson_aalen(U[U.maker == m].age_in.to_numpy(), U[U.maker == m].age_out.to_numpy(), U[U.maker == m].event.to_numpy()).H.iloc[-1]) for m in mk_ok if U[U.maker == m].event.sum() > 0}
spread = (max(slopes.values()) - min(slopes.values())) if len(slopes) > 1 else np.nan
rep.fig(fig, "cumulative_hazard_and_ph_check", f"Left: total cumulative hazard at each maker's last trusted age ranges from {min(Hy.values()):.2f} to {max(Hy.values()):.2f}. Right: the slope of log(-log S) against log age is {', '.join(f'{k} {v:.2f}' for k, v in slopes.items())}; the slopes differ by {spread:.2f}, so the proportional hazards assumption of the Cox model looks {'reasonable (similar slopes)' if spread < .3 else 'only roughly true (the slopes differ), so hazard ratios are averages over age'}.", "2. Survival curves")

# %% [markdown]
# ## 4. Hazard by age: is there a bathtub?
# **Why:** the textbook "bathtub" says failure rates are high at the start (infant deaths), low in mid-life, and rising again at old age. I cut age into bands and compute failures per drive-year in each band, with exact ranges. Exposure inside a band counts only the days each drive spent inside that age band, so delayed entry is handled.

# %%
edges = np.array([0, .25, .5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 15]) * YR
edges = edges[edges <= U.age_out.max() + YR]
H = sv.hazard_by_age(U.age_in.to_numpy(), U.age_out.to_numpy(), U.event.to_numpy(), edges)
H["yrs_mid"] = (H.a + H.b) / 2 / YR
Hs = H[H.drive_years >= 20].copy() if not SMOKE else H[H.drive_years >= 2].copy()
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.errorbar(Hs.yrs_mid, Hs.afr, yerr=[np.clip(Hs.afr - Hs.lo, 0, None), np.clip(Hs.hi - Hs.afr, 0, None)], fmt="o-", color="#333", capsize=3)
ax.axhline(100 * U.event.sum() / (U.exposure_days.sum() / YR), color="#c0392b", ls="--", lw=1, label="whole-fleet AFR")
ax.set_xlabel("drive age (years, middle of each band)"); ax.set_ylabel("failures per 100 drive-years (AFR %)"); ax.set_title("Failure rate by age"); ax.legend()
bands = {"under 1 year": (0, 1), "1 to 3 years": (1, 3), "3 to 5 years": (3, 5), "5 years or more": (5, 99)}
B = sv.hazard_by_age(U.age_in.to_numpy(), U.age_out.to_numpy(), U.event.to_numpy(), np.array([0, 1, 3, 5, 100]) * YR)
B.index = list(bands)
def rr(i, j):
    a, b = B.iloc[i], B.iloc[j]
    if min(a.failures, b.failures) == 0: return np.nan, np.nan, np.nan
    r = (a.failures / a.drive_years) / (b.failures / b.drive_years); se = np.sqrt(1 / a.failures + 1 / b.failures)
    return r, r * np.exp(-1.96 * se), r * np.exp(1.96 * se)
r_young, r_old = rr(0, 1), rr(3, 1)
shape = ("a bathtub: young drives and old drives both fail more than mid-life drives" if (r_young[1] > 1 and r_old[1] > 1) else
         "a falling then flat curve: young drives fail more, but old drives are not clearly worse" if (r_young[1] > 1) else
         "a rising curve: old drives fail more, young drives are not clearly worse" if (r_old[1] > 1) else "no clear bathtub; neither end differs clearly from mid-life")
rep.fig(fig, "hazard_by_age", f"Failure rate by age band: {', '.join(f'{k} {v.afr:.2f}%' for k, v in B.iterrows() if v.drive_years > 0)}. Young vs mid-life ratio {r_young[0]:.2f} (95% range {r_young[1]:.2f} to {r_young[2]:.2f}); old vs mid-life ratio {r_old[0]:.2f} (range {r_old[1]:.2f} to {r_old[2]:.2f}). The data show {shape}.", "3. Hazard and failure rate")
rep.result("bathtub verdict", shape)

# %%
fig, ax = plt.subplots(figsize=(9, 4.4)); minyrs = 5 if SMOKE else 50
for m in mk_ok:
    d = U[U.maker == m]; h = sv.hazard_by_age(d.age_in.to_numpy(), d.age_out.to_numpy(), d.event.to_numpy(), edges); h = h[h.drive_years >= minyrs]
    ax.plot((h.a + h.b) / 2 / YR, h.afr, "o-", color=MAKER_COLOR[m], label=m, lw=1.6)
ax.set_xlabel("drive age (years)"); ax.set_ylabel("AFR %"); ax.set_title(f"Failure rate by age and maker (bands with at least {minyrs} drive-years)"); ax.legend(fontsize=8)
rep.fig(fig, "hazard_by_age_maker", f"Each maker has its own age profile. Bands with fewer than {minyrs} drive-years are hidden because a rate from a handful of drive-years can jump around. Where a line has only a few points, that maker was watched across a narrow age range.", "3. Hazard and failure rate")

# %% [markdown]
# ## 5. Annualised failure rate (AFR) per model, and why small fleets mislead
# **Why exact ranges:** AFR is a count of rare events divided by exposure. With few failures the usual "plus or minus" formula breaks down (it can go below zero). The exact Poisson range (Garwood) is valid even for 0 failures.

# %%
A = sv.afr_table(T, "model").merge(T.groupby("model").maker.first().reset_index(), on="model")
overall = 100 * T.event.sum() / (T.exposure_days.sum() / YR)
A["small"] = A.drive_days < SMALL_DAYS
Ashow = A[A.drives >= (20 if SMOKE else 100)].sort_values("drive_days", ascending=False).head(25).sort_values("afr")
fig, ax = plt.subplots(figsize=(9, 0.28 * len(Ashow) + 1.5))
cols = ["#bbb" if s else MAKER_COLOR[m] for s, m in zip(Ashow.small, Ashow.maker)]
ax.barh(range(len(Ashow)), Ashow.afr, color=cols, xerr=[np.clip(Ashow.afr - Ashow.lo, 0, None), np.clip(Ashow.hi - Ashow.afr, 0, None)], capsize=2, ecolor="#333")
ax.set_yticks(range(len(Ashow))); ax.set_yticklabels([f"{m[:24]}  ({int(d):,} drives)" for m, d in zip(Ashow.model, Ashow.drives)], fontsize=7)
ax.axvline(overall, color="#c0392b", ls="--", lw=1); ax.set_xlabel("AFR % with exact 95% range (grey = small fleet)"); ax.set_title("Annualised failure rate per model")
below = int((Ashow.lo > overall).sum()); above = int((Ashow.hi < overall).sum())
rep.fig(fig, "afr_per_model", f"Whole-fleet AFR is {overall:.2f}% (dashed). Of the {len(Ashow)} models shown, clearly above it: {int((Ashow.lo > overall).sum())}; clearly below: {int((Ashow.hi < overall).sum())}; the rest have ranges that include the fleet rate. The widest range belongs to a model with {int(Ashow.loc[(Ashow.hi - Ashow.lo).idxmax(), 'drives']):,} drives: {Ashow.loc[(Ashow.hi - Ashow.lo).idxmax(), 'lo']:.2f}% to {Ashow.loc[(Ashow.hi - Ashow.lo).idxmax(), 'hi']:.2f}%. Grey bars are fleets under {SMALL_DAYS:,} drive-days.", "3. Hazard and failure rate")
rep.result("fleet AFR %", float(overall))

# %%
Af = A[A.drive_days > 0]
xs = np.logspace(np.log10(max(Af.drive_days.min(), 100)), np.log10(Af.drive_days.max()), 60)
yrs = xs / YR; fig, ax = plt.subplots(figsize=(8.5, 4.6))
lower, upper = (100 * v for v in sv.funnel_limits(overall / 100, yrs))
ax.fill_between(xs, lower, upper, color="#1b9e77", alpha=.2, label="95% range if every model had the fleet rate"); ax.axhline(overall, color="#1b9e77", lw=1)
ax.scatter(Af.drive_days, Af.afr, c=[MAKER_COLOR[m] for m in Af.maker], s=30, edgecolor="k", lw=.3, zorder=3)
ax.set_xscale("log"); ax.set_xlabel("drive-days watched (log scale)"); ax.set_ylabel("AFR %"); ax.set_title("Funnel plot: small fleets scatter wide"); ax.legend(fontsize=8)
ax.set_ylim(0, max(Af.afr.max() * 1.3, overall * 3, 5))      # the funnel is huge at 100 drive-days; cap the axis so the dots stay readable
lim_lo, lim_hi = sv.funnel_limits(overall / 100, Af.drive_days.values / YR)     # exact limits at each model's own exposure
out = int(((Af.afr > 100 * lim_hi + 1e-9) | (Af.afr < 100 * lim_lo - 1e-9)).sum())
rho, pv = stats.spearmanr(np.log(Af.drive_days), np.abs(np.log((Af.afr + .01) / (overall + .01)))) if len(Af) > 4 else (np.nan, np.nan)
rep.fig(fig, "afr_funnel", f"Models outside the funnel: {out} of {len(Af)} ({100*out/len(Af):.0f}%); chance alone would put about 5% outside. The distance of a model's AFR from the fleet rate shrinks as the fleet grows (Spearman {rho:.2f}, p = {pv:.2g}), which is why a tiny fleet at the top or bottom of a league table is weak evidence.", "3. Hazard and failure rate")
H6 = (rho, pv)

# %%
ac = sv.afr_table(T[T.cap_tb.notna()], "cap_tb"); ac = ac[ac.drives >= (10 if SMOKE else 50)]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(ac.cap_tb.astype(int).astype(str), ac.afr, yerr=[np.clip(ac.afr - ac.lo, 0, None), np.clip(ac.hi - ac.afr, 0, None)], capsize=3, color="#4c78a8"); ax[0].set_xlabel("capacity (TB)"); ax[0].set_ylabel("AFR %"); ax[0].set_title("Failure rate by drive size"); ax[0].set_ylim(0, max(ac.afr.max() * 1.8, 5))      # one tiny fleet can have a huge error bar; the cap keeps the other bars readable
Tm = T[T.maker.isin(mk_ok)].assign(ageband=lambda d: pd.cut(d.age_in / YR, [0, 1, 3, 5, 100], labels=["<1y", "1-3y", "3-5y", "5y+"], right=False))
piv = {}
for m in mk_ok:
    d = U[U.maker == m]; h = sv.hazard_by_age(d.age_in.to_numpy(), d.age_out.to_numpy(), d.event.to_numpy(), np.array([0, 1, 3, 5, 100]) * YR)
    piv[m] = h.afr.where(h.drive_years >= (3 if SMOKE else 30)).values
P = pd.DataFrame(piv, index=["<1y", "1-3y", "3-5y", "5y+"]).T
im = ax[1].imshow(P.values, cmap="YlOrRd", aspect="auto"); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(P.columns); ax[1].set_yticks(range(len(P))); ax[1].set_yticklabels(P.index)
for i in range(P.shape[0]):
    for j in range(P.shape[1]): ax[1].text(j, i, "n/a" if np.isnan(P.values[i, j]) else f"{P.values[i, j]:.1f}", ha="center", va="center", fontsize=9)
ax[1].set_title("AFR % by maker and age band"); ax[1].grid(False); plt.colorbar(im, ax=ax[1]); fig.tight_layout()
ac_big = ac[ac.drive_days >= 100 * 365.25]
if not len(ac_big): ac_big = ac
rep.fig(fig, "afr_capacity_and_maker_age", f"Among sizes with at least 100 drive-years watched ({len(ac_big)} of {len(ac)} sizes), the highest AFR is {ac_big.loc[ac_big.afr.idxmax(), 'afr']:.2f}% at {ac_big.loc[ac_big.afr.idxmax(), 'cap_tb']:.0f} TB and the lowest {ac_big.loc[ac_big.afr.idxmin(), 'afr']:.2f}% at {ac_big.loc[ac_big.afr.idxmin(), 'cap_tb']:.0f} TB (ranges are the error bars; compare them before reading a trend; sizes with very few drive-years have huge bars). The heat map shows the maker/age cells; n/a means too little exposure to trust.", "3. Hazard and failure rate")

# %%
mo = days.assign(month=days.date.dt.to_period("M")).groupby("month").weight.sum() / YR
fm = T[T.event == 1].assign(month=lambda d: d.last_date.dt.to_period("M")).groupby("month").size().reindex(mo.index, fill_value=0)
mt = pd.DataFrame({"fail": fm, "yrs": mo}); mt["afr"] = 100 * mt.fail / mt.yrs
lo_m, hi_m = sv.poisson_ci(mt.fail.values, mt.yrs.values); mt["lo"], mt["hi"] = 100 * lo_m, 100 * hi_m
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.errorbar(range(len(mt)), mt.afr, yerr=[np.clip(mt.afr - mt.lo, 0, None), np.clip(mt.hi - mt.afr, 0, None)], fmt="o-", color="#333", capsize=3)
ax.set_xticks(range(len(mt))); ax.set_xticklabels([str(p) for p in mt.index]); ax.set_ylabel("AFR %"); ax.set_title("Failure rate by calendar month")
ax.axhline(overall, color="#c0392b", ls="--", lw=1)
rep.fig(fig, "afr_by_month", f"Monthly AFR runs from {mt.afr.min():.2f}% ({mt.afr.idxmin()}) to {mt.afr.max():.2f}% ({mt.afr.idxmax()}); the first and last month of a window can be partial. {int(((mt.lo > overall) | (mt.hi < overall)).sum())} of {len(mt)} months have a range that excludes the fleet rate, so {'the rate drifts over calendar time' if ((mt.lo > overall) | (mt.hi < overall)).sum() > 1 else 'calendar time shows no clear drift'}.", "3. Hazard and failure rate")

# %% [markdown]
# ## 6. Cox model: several factors at once
# **Why:** the curves compare one factor at a time. But big drives are also often new, and makers differ in size, so the factors tangle. A **Cox proportional hazards model** estimates, for each factor, a **hazard ratio**: how many times higher (above 1) or lower (below 1) a drive's failure rate is when that factor is higher by one step, with the other factors held fixed. I fit it by hand (Newton steps on the Breslow partial likelihood, delayed entry included) and, when `lifelines` is installed, compare to it.
#
# **Factors known on the first day (no peeking):** maker, size, whether SMART 5 / 197 / 187 were above zero on the first day, and first-day temperature. Age is the clock.

# %%
ref = mk_cnt.n.idxmax()
X = pd.DataFrame(index=U.index)
for m in mk_ok:
    if m != ref: X[f"maker: {m} (vs {ref})"] = (U.maker == m).astype(float)
X["capacity, per 4 TB"] = (U.cap_tb - U.cap_tb.mean()) / 4
X["SMART 5 above 0 on day 1"] = (U.first_s5.fillna(0) > 0).astype(float)
X["SMART 197 above 0 on day 1"] = (U.first_s197.fillna(0) > 0).astype(float)
if U.first_s187.notna().mean() > .2: X["SMART 187 above 0 on day 1"] = (U.first_s187.fillna(0) > 0).astype(float)
temp = U.first_s194.where(U.first_s194.between(5, 80)); X["temperature, per 10 C"] = (temp.fillna(temp.median()) - temp.median()) / 10
X = X.loc[:, X.std() > 0]
with stage("cox", 600):
    cox = sv.cox_fit(X.to_numpy(), U.age_in.to_numpy(), U.age_out.to_numpy(), U.event.to_numpy())
hr = pd.DataFrame({"hazard ratio": np.exp(cox["beta"]), "lo": np.exp(cox["beta"] - 1.96 * cox["se"]), "hi": np.exp(cox["beta"] + 1.96 * cox["se"])}, index=X.columns)
print("converged:", cox["converged"], "| drives:", len(X), "| failures:", int(U.event.sum()))
try:
    from lifelines import CoxPHFitter
    # lifelines is slow on hundreds of thousands of rows, so the cross-check uses a random 40,000 drives (the hand-written fit is repeated on the same drives)
    sub = np.random.default_rng(0).choice(len(X), min(len(X), 40_000), replace=False)
    Xs, Us = X.iloc[sub], U.iloc[sub]
    cox_s = sv.cox_fit(Xs.to_numpy(), Us.age_in.to_numpy(), Us.age_out.to_numpy(), Us.event.to_numpy())
    df_l = Xs.copy(); df_l["entry"], df_l["exit"], df_l["event"] = Us.age_in.to_numpy(), Us.age_out.to_numpy(), Us.event.to_numpy()
    cph = CoxPHFitter(penalizer=1e-4).fit(df_l, duration_col="exit", event_col="event", entry_col="entry")      # tiny penalty, like the ridge in the hand-written fit
    if np.max(np.abs(cph.params_.reindex(X.columns).to_numpy() - cox_s["beta"])) > 1:                           # first try diverged: retry with smaller steps so we compare two converged fits
        print("lifelines first fit looks diverged; retrying with step_size 0.2")
        cph = CoxPHFitter(penalizer=1e-4).fit(df_l, duration_col="exit", event_col="event", entry_col="entry", fit_options={"step_size": 0.2, "max_steps": 200})
    print("partial log-likelihood: hand fit", round(cox_s["loglik"], 2), "| lifelines", round(float(cph.log_likelihood_), 2), "(lifelines uses Efron ties, the hand fit Breslow, so a small gap is expected; a large gap means one fit did not converge)")
    diff = float(np.max(np.abs(cph.params_.reindex(X.columns).to_numpy() - cox_s["beta"]))); print("largest coefficient difference to lifelines:", diff); rep.result("cox hand vs lifelines max abs coef diff", diff)
    print(pd.DataFrame({"hand": cox_s["beta"], "lifelines": cph.params_.reindex(X.columns).to_numpy(), "failures in subset": [int(Us.event[Xs[c] > 0].sum()) if set(Xs[c].unique()) <= {0.0, 1.0} else -1 for c in X.columns]}, index=X.columns).round(3)); print("hand fit converged on the subset:", cox_s["converged"])
except ImportError:
    print("lifelines is not installed here; the hand-written Cox is checked against a simulation in tests/test_smoke.py")
except Exception as e:                                       # the cross-check is optional: a failure of the library must not stop the study
    print("lifelines cross-check skipped:", type(e).__name__, str(e)[:200]); rep.result("cox hand vs lifelines max abs coef diff", "skipped (library did not converge)")
hr.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 0.5 * len(hr) + 1.5)); y = np.arange(len(hr))[::-1]
sig = (hr.lo > 1) | (hr.hi < 1)
ax.errorbar(hr["hazard ratio"], y, xerr=[np.clip(hr["hazard ratio"] - hr.lo, 0, None), np.clip(hr.hi - hr["hazard ratio"], 0, None)], fmt="none", ecolor="#333", capsize=3)
ax.scatter(hr["hazard ratio"], y, c=np.where(sig, "#c0392b", "#888"), zorder=3, s=40)
ax.axvline(1, color="k", lw=1); ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels(hr.index, fontsize=8); ax.set_xlabel("hazard ratio (log scale) with 95% range; red = range excludes 1")
ax.set_title("Cox model: what changes a drive's failure rate")
top = hr.loc[(hr["hazard ratio"].apply(np.log).abs()).idxmax()]
rep.fig(fig, "cox_forest", f"{int(sig.sum())} of {len(hr)} factors have a range that excludes 1. The largest effect is '{top.name}' with hazard ratio {top['hazard ratio']:.2f} (range {top.lo:.2f} to {top.hi:.2f}). A ratio of 2 means twice the failure rate at the same age with the other factors fixed. The model uses only first-day information, so it describes risk, it does not use anything that happens later.", "4. Cox model")
for k, v in hr["hazard ratio"].items(): rep.result(f"Cox HR: {k}", float(v))

# %% [markdown]
# ## 7. SMART audit: what is filled, what do the numbers mean
# **Why:** a model can only use what exists. I check which columns are empty for whom, whether `raw` and `normalized` carry the same information, and which counters are measured by only some makers.

# %%
rawc = [c for c in days.columns if c.startswith("smart_") and c.endswith("_raw")]
wnn = days[rawc].notna().mul(days.weight, axis=0).groupby(days.maker).sum() / days.groupby("maker").weight.sum().to_numpy()[:, None]
cov_overall = days[rawc].notna().mul(days.weight, axis=0).sum() / days.weight.sum()
keep = cov_overall[cov_overall > .01].sort_values(ascending=False).index[:30]
keep = sorted(keep, key=smart_id)
M = wnn[keep]
fig, ax = plt.subplots(figsize=(12, 0.6 * len(M) + 1.8))
im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(keep))); ax.set_xticklabels([smart_id(c) for c in keep], fontsize=8); ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index)
for i in range(M.shape[0]):
    for j in range(M.shape[1]): ax.text(j, i, f"{100*M.values[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if M.values[i, j] > .6 else "black")
ax.set_xlabel("SMART attribute number"); ax.set_title("Share of drive-days with the raw column filled, by maker (%)"); plt.colorbar(im, ax=ax)
gaps = {i: [m for m in M.index if f"smart_{i}_raw" in M.columns and M.loc[m, f"smart_{i}_raw"] < .1] for i in RULE_IDS if f"smart_{i}_raw" in M.columns}
rep.fig(fig, "smart_coverage_by_maker", "Warning counters filled for under 10% of a maker's drive-days: " + "; ".join(f"SMART {i}: {', '.join(v) if v else 'none'}" for i, v in gaps.items()) + f". So H7 is {'confirmed' if any(gaps.get(i) for i in (187, 188)) else 'not confirmed'} for 187 and 188. {len(info_empty) if (info_empty := json.loads((__import__('data').DATA / 'columns.json').read_text())['empty_in_kept_rows']) else 0} columns were empty everywhere and dropped.", "5. SMART audit")
H7 = gaps

# %%
pairs = [c for c in ("smart_5", "smart_9", "smart_194", "smart_187", "smart_197") if f"{c}_raw" in days and f"{c}_normalized" in days][:4]
samp = days.sample(min(30000, len(days)), random_state=2)
fig, ax = plt.subplots(1, len(pairs), figsize=(3.4 * len(pairs), 3.3)); ax = np.atleast_1d(ax); rhos = {}
for a_, c in zip(ax, pairs):
    d = samp[[f"{c}_raw", f"{c}_normalized"]].dropna()
    a_.scatter(np.log1p(d.iloc[:, 0].clip(lower=0)), d.iloc[:, 1], s=3, alpha=.3, color="#4c78a8"); a_.set_title(f"SMART {smart_id(c)}", fontsize=9); a_.set_xlabel("log(1 + raw)")
    rhos[c] = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0] if len(d) > 5 else np.nan
ax[0].set_ylabel("normalized (1 to 253)")
strong = ", ".join("SMART %d" % smart_id(c) for c, v in rhos.items() if v < -.5) or "none"
weak = ", ".join("SMART %d" % smart_id(c) for c, v in rhos.items() if v >= -.5) or "none"
top_share = ", ".join("S%d %.0f%%" % (smart_id(c), 100 * samp[c + "_normalized"].value_counts(normalize=True).iloc[0]) for c in rhos)
rep.fig(fig, "raw_vs_normalized", "Raw is the drive's own count, normalized is the maker's score. Rank correlation between the two: " + ", ".join(f"SMART {smart_id(c)} {v:.2f}" for c, v in rhos.items()) + f". Columns with rank correlation below -0.5 ({strong}) mostly keep the same ordering; the others ({weak}) lose detail in the normalized version. Share of normalized values sitting on the single most common value: {top_share}.", "5. SMART audit")

# %%
rule_raw = [f"smart_{i}_raw" for i in RULE_IDS if f"smart_{i}_raw" in days]
fl = days[days.serial_number.isin(T.loc[T.event == 1, "serial_number"])]
fd = T.set_index("serial_number").last_date
dtf = (fl.serial_number.map(fd) - fl.date).dt.days
fl = fl.assign(dtf=dtf, anyc=(fl[rule_raw].fillna(0) > 0).any(axis=1))
curve = fl[fl.dtf.between(0, 60)].groupby("dtf").anyc.mean()
hl = days[~days.serial_number.isin(fl.serial_number.unique())]
base = np.average((hl[rule_raw].fillna(0) > 0).any(axis=1), weights=hl.weight)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(curve.index, curve.values * 100, "o-", color="#c0392b", ms=3, label="failing drives"); ax.axhline(base * 100, color="#4c78a8", ls="--", label="healthy drives (weighted)")
ax.invert_xaxis(); ax.set_xlabel("days before failure (0 = the day it failed)"); ax.set_ylabel("% with a warning counter above 0"); ax.set_title("Do the counters rise before a failure?"); ax.legend()
two = curve[curve > 2 * base]; first_two = two.index.max() if len(two) else None
rep.fig(fig, "warning_counters_before_failure", f"{100*base:.1f}% of healthy drive-days have one of SMART {', '.join(str(i) for i in RULE_IDS)} above zero. For failing drives the share is {100*curve.get(60, np.nan):.0f}% 60 days out, {100*curve.get(30, np.nan):.0f}% at 30 days, {100*curve.get(7, np.nan):.0f}% at 7 days, {100*curve.get(1, np.nan):.0f}% one day before and {100*curve.get(0, np.nan):.0f}% on the failure day itself. " + (f"The earliest day with a share above twice the healthy level was {int(first_two)} days before failing" + (" (the edge of the 60-day window I looked at, so the real start may be earlier)." if int(first_two) >= 60 else ".") if first_two is not None else "It never reaches twice the healthy level."), "5. SMART audit")
H_leak = (curve.get(0, np.nan), curve.get(1, np.nan))

# %% [markdown]
# ## 8. Leak check: which readings are symptoms of a failure already under way?
# **The trap.** The last row of a failed drive is the day it failed. Its readings are often already extreme (the drive is dying that very day). A model that sees that row learns "extreme counters mean failure" and looks brilliant, but nobody can use a reading taken on the day of the failure to prevent it. Readings in the last few days are also symptoms of a failure already under way. So the prediction in notebook 02 is set up like this: at each day, use today's readings to predict whether the drive fails **in the next 1 to 30 days**, and **the failure-day row is removed**. Below I measure how much a leak would have cost.
#
# I also check three things a model could cheat with: the weight column (failed drives always have weight 1, a sampling artefact), the date (a time-trend proxy) and random noise (what a useless feature scores).

# %%
NEED = ["serial_number", "date", "y", "weight", "days_to_fail"] + rule_raw + [c for c in ("smart_9_raw", "smart_12_raw", "smart_194_raw", "smart_241_raw") if c in lab]
Lk = lab[NEED].copy(); Lk["noise"] = np.random.default_rng(0).random(len(Lk)); Lk["date_ordinal"] = Lk.date.map(pd.Timestamp.toordinal).astype(float); Lk["sampling flag (weight = 1)"] = (Lk.weight == 1).astype(float)
feats = rule_raw + [c for c in ("smart_9_raw", "smart_12_raw", "smart_194_raw", "smart_241_raw") if c in Lk] + ["date_ordinal", "sampling flag (weight = 1)", "noise"]
auc_ok = single_feature_auc(Lk, feats)
d0 = days[days.serial_number.isin(fl.serial_number.unique())].copy(); d0["dtf"] = (d0.serial_number.map(fd) - d0.date).dt.days
withd0 = pd.concat([lab[NEED], d0[d0.dtf == 0].assign(y=1, days_to_fail=0)[NEED]], ignore_index=True)
withd0["noise"] = 0.0; withd0["date_ordinal"] = withd0.date.map(pd.Timestamp.toordinal).astype(float); withd0["sampling flag (weight = 1)"] = (withd0.weight == 1).astype(float)
auc_leak = single_feature_auc(withd0, feats)
fig, ax = plt.subplots(figsize=(10, 4.2)); xx = np.arange(len(feats))
ax.bar(xx - .2, auc_ok.values, .4, label="correct set-up (failure-day row removed)", color="#1b9e77"); ax.bar(xx + .2, auc_leak.values, .4, label="leaky (failure-day row kept)", color="#c0392b")
ax.axhline(.5, color="k", lw=1); ax.set_xticks(xx); ax.set_xticklabels([f.replace("smart_", "S").replace("_raw", "").replace("sampling flag (weight = 1)", "weight flag") for f in feats], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("single-feature AUC (0.5 = coin flip)"); ax.set_ylim(.3, 1); ax.set_title("What each column alone can tell about 'fails within 30 days'"); ax.legend(fontsize=8)
gain = (auc_leak - auc_ok).drop(["noise", "date_ordinal"], errors="ignore"); gmax = gain.idxmax()
rep.fig(fig, "leak_check_auc", f"Keeping the failure-day row lifts single-column AUC by up to {gain.max():.3f} (largest for {gmax}). Controls: random noise scores {auc_ok['noise']:.2f}, the date scores {auc_ok['date_ordinal']:.2f}, and the sampling flag (weight = 1) scores {auc_ok['sampling flag (weight = 1)']:.2f}. {'The flag is a leak: weight and serial number are never given to a model.' if abs(auc_ok['sampling flag (weight = 1)'] - .5) > .05 else 'The flag carries little signal here, but it is still excluded.'}", "6. Leak check")

# %%
hs = [1, 3, 7, 14, 30]; ah = {}
for h in hs:
    y = ((lab.days_to_fail <= h) & lab.days_to_fail.notna()).astype(int)
    ah[h] = w_auc(y.to_numpy(), (lab[rule_raw].fillna(0) > 0).sum(axis=1).to_numpy(float), lab.weight.to_numpy())
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.plot(list(ah), list(ah.values()), "o-", color="#333"); ax.axhline(.5, color="k", lw=1)
ax.set_xlabel("prediction horizon h (days): 'fails within h days'"); ax.set_ylabel("AUC of the rule 'how many counters above 0'"); ax.set_title("A longer horizon is harder for the counters")
rep.fig(fig, "auc_by_horizon", f"The counter rule scores AUC {ah[1]:.3f} for failure within 1 day, {ah[7]:.3f} within 7 days and {ah[30]:.3f} within 30 days. {'The shorter the horizon the more the counters look like a symptom of an imminent failure' if ah[1] > ah[30] else 'The horizon barely changes the score'}, so a 30-day question is the honest test of an early warning.", "6. Leak check")
print("hours check done")

# %% [markdown]
# ## 9. Verdicts on the hypotheses (computed)

# %%
def verdict(r, expect=">1"):
    if np.isnan(r[0]): return "cannot say (no failures in a group)"
    if expect == ">1":
        return "confirmed" if r[1] > 1 else ("rejected (ratio below 1)" if r[2] < 1 else "unclear (range includes 1)")
rows = []
rows.append(("H1 young fail more than mid-life", f"ratio {r_young[0]:.2f} ({r_young[1]:.2f} to {r_young[2]:.2f})", verdict(r_young)))
rows.append(("H2 old fail more than mid-life", f"ratio {r_old[0]:.2f} ({r_old[1]:.2f} to {r_old[2]:.2f})", verdict(r_old)))
rows.append(("H3 makers differ", f"log-rank p {p_mk:.2g}", "confirmed" if p_mk < .05 else "unclear (p above 0.05)"))
big_m = U.cap_tb >= 12
def two_group_rr(mask_a, mask_b):
    a, b = U[mask_a], U[mask_b]; ka, kb = a.event.sum(), b.event.sum()
    if min(ka, kb) == 0: return np.nan, np.nan, np.nan
    r = (ka / (a.exposure_days.sum() / YR)) / (kb / (b.exposure_days.sum() / YR)); se = np.sqrt(1 / ka + 1 / kb); return r, r * np.exp(-1.96 * se), r * np.exp(1.96 * se)
r4 = two_group_rr(big_m, ~big_m)
rows.append(("H4 12 TB and up fail more", f"ratio {r4[0]:.2f} ({r4[1]:.2f} to {r4[2]:.2f})", verdict(r4)))
r5 = two_group_rr(U.first_s5.fillna(0) > 0, U.first_s5.fillna(0) == 0)
rows.append(("H5 SMART 5 above 0 on day 1 fail more", f"ratio {r5[0]:.2f} ({r5[1]:.2f} to {r5[2]:.2f})", verdict(r5)))
rows.append(("H6 small fleets are more extreme", f"Spearman {H6[0]:.2f}, p {H6[1]:.2g}", "confirmed" if (H6[0] < 0 and H6[1] < .05) else "unclear"))
rows.append(("H7 187 and 188 only for some makers", "; ".join(f"S{i}: low for {v or 'nobody'}" for i, v in H7.items() if i in (187, 188)) or "columns not present", "confirmed" if any(H7.get(i) for i in (187, 188)) else "rejected or columns missing"))
rows.append(("H8 failure-day reading is a leak risk", f"counter share {100*H_leak[0]:.0f}% on day 0 vs {100*H_leak[1]:.0f}% on day 1", "confirmed" if H_leak[0] > H_leak[1] + .02 else "small effect here"))
V = pd.DataFrame(rows, columns=["hypothesis", "evidence", "verdict"])
for k, v in V.set_index("hypothesis").verdict.items(): rep.result(f"verdict {k}", v)
V

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
rrs = [("H1 young vs mid", r_young), ("H2 old vs mid", r_old), ("H4 12 TB and up", r4), ("H5 SMART 5 on day 1", r5)]
for i, (n, r) in enumerate(rrs):
    if np.isnan(r[0]): continue
    ax.errorbar(r[0], i, xerr=[[max(r[0] - r[1], 0)], [max(r[2] - r[0], 0)]], fmt="o", color="#c0392b" if r[1] > 1 else ("#4c78a8" if r[2] < 1 else "#888"), capsize=4)
ax.axvline(1, color="k", lw=1); ax.set_xscale("log"); ax.set_yticks(range(len(rrs))); ax.set_yticklabels([n for n, _ in rrs]); ax.set_xlabel("failure-rate ratio (log scale), 95% range"); ax.set_title("Hypotheses with a ratio: where does the range sit against 1?")
rep.fig(fig, "hypothesis_ratios", "Red = the whole range is above 1 (a confirmed higher failure rate), blue = the whole range is below 1, grey = the range includes 1 so the data cannot tell. Verdicts: " + "; ".join(f"{n.split(' ')[0]} {v.verdict.split(' (')[0]}" for (n, _), (_, v) in zip(rrs, V.set_index('hypothesis').loc[[r[0] for r in rows if r[0][:2] in ('H1', 'H2', 'H4', 'H5')]].iterrows())) + ".", "7. Verdicts")

# %% [markdown]
# ## What I take into notebook 02
# * Failures are a tiny share of drive-days (see the weights figure in notebook 00), so plain accuracy would look great for a model that never warns. I will use precision, recall at a fixed alert budget, and lead time.
# * How often failing drives show warning counters first is measured above. Notebook 02 measures how many failures a SMART alarm misses and how many healthy drives it flags.
# * The failure-day row is removed, healthy drives are weighted, and a drive never appears on both sides of a train/test split.

# %%
print("figures:", rep.count())
for k, v in [("drives usable for age analysis", int(len(U))), ("drive-years watched", float(U.exposure_days.sum() / YR)), ("failures", int(U.event.sum()))]: rep.result(k, v)
