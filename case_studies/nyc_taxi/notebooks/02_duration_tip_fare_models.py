# %% [markdown]
# # NYC yellow taxis, part 2: three targets, honest baselines, tuning on time-ordered weeks
#
# **What is predicted**
# 1. **Trip duration** in minutes (modelled as log minutes), with a likely range (10th to 90th percentile).
# 2. **Tip share** for card payers: tip divided by the bill before the tip.
# 3. **Fare**: the metered price, compared against the published meter formula, to see what a model adds.
#
# **Validation that matches real use.** A taxi app trains on the past and predicts the future. So the training weeks come first, the **tune week** (7 days) comes next and is used to choose settings, and the **exam week** (the last 7 days) stays sealed until part 3. Inside the training weeks, the checks are **rolling-origin folds**: train on the earlier blocks of weeks, check on the next block. Later weeks never help predict earlier ones.
#
# **Two honesty levels for duration.** `at booking` means only what a rider or dispatcher knows when the ride is requested: time, pickup zone, dropoff zone and the distance between zone centres. `after the ride` adds the meter distance, which only exists once the trip is over. Mixing those up is the classic leak, so both are scored and labelled.
#
# **Words I use**
# * **MAE (mean absolute error)**: the average size of the miss, in minutes (or dollars). Lower is better.
# * **Median % error**: the typical miss as a share of the true value; half of trips are closer than this.
# * **Within 20%**: the share of trips predicted to within one fifth of the true time.
# * **Boosted trees (LightGBM)**: many small decision trees added one at a time, each fixing the previous ones' mistakes.
# * **Quantile model**: a model trained to hit a chosen percentile, such as the 10th or 90th, which gives a range.
# * **Coverage**: the share of true values that fall inside the predicted range. A 10th-to-90th range should cover about 80%.

# %%
import sys, pathlib, warnings, json, os, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, features as F, zones as Z, models as M
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/nyc_smoke" if D.SMOKE else PROJ); SEED = 42
S1, S2, S3, S4, S5, S6 = "1. The split", "2. Duration baselines", "3. Duration models and tuning", "4. Duration ranges", "5. Tip share", "6. Fare check"
N_FIT = int(os.environ.get("NYC_NFIT", "120000")); N_CV = int(os.environ.get("NYC_NCV", "30000")); N_TREES = 200
with stage("build", 900): d, zt = F.build()                       # exam rows are never returned here
assert "exam" not in set(d.split), "exam rows leaked into notebook 02"
tr, tu = d[d.split == "train"].sort_values("tpep_pickup_datetime").reset_index(drop=True), d[d.split == "tune"].reset_index(drop=True)
print(f"train {len(tr):,} rows ({tr.tpep_pickup_datetime.min():%d %b} to {tr.tpep_pickup_datetime.max():%d %b}) | tune {len(tu):,} rows ({tu.tpep_pickup_datetime.min():%d %b} to {tu.tpep_pickup_datetime.max():%d %b})")
fit_s = tr.sample(min(len(tr), N_FIT), random_state=SEED).sort_values("tpep_pickup_datetime").reset_index(drop=True)
cv_s = tr.sample(min(len(tr), N_CV), random_state=SEED + 1).sort_values("tpep_pickup_datetime").reset_index(drop=True)
folds = M.time_folds(cv_s)
P = dict(n_estimators=N_TREES)
def fitm(rows, feats, y="y_log", obj="regression", **kw):
    return M.lgbm(obj, **{**P, **kw}).fit(F.as_model_frame(rows, feats), rows[y])
def pr(m, rows, feats): return m.predict(F.as_model_frame(rows, feats))
def srow(name, y, p): return {"model": name, **M.dur_scores(y, p)}
yt = tu.y_log.values

# %% [markdown]
# ## 1. The split
# Rows are cut by pickup time, so a trip on the exam week is never used for training or tuning.

# %%
cnt = d.groupby(["date", "split"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(10, 3.8))
for sname, c in (("train", "#4472c4"), ("tune", "#ed7d31")):
    if sname in cnt: ax.bar(cnt.index, cnt[sname], color=c, label=sname, width=.9)
ax.set_ylabel("trips in sample per day"); ax.legend(); ax.set_title("Train weeks, tune week (exam week is sealed)")
wk_ = tr.groupby("is_weekend").size()
rep.result("train rows", len(tr)); rep.result("tune rows", len(tu))
rep.fig(fig, "split_timeline", f"Training holds {len(tr):,} trips from {tr.tpep_pickup_datetime.min():%d %b} to {tr.tpep_pickup_datetime.max():%d %b}; the tune week holds {len(tu):,} from {tu.tpep_pickup_datetime.min():%d %b} to {tu.tpep_pickup_datetime.max():%d %b}. A model fitted on {len(fit_s):,} training rows is scored here, because that is how it would be used: past data, future trips.", S1)

# %% [markdown]
# ## 2. Duration baselines: dumb rules first
# If a boosted-tree model cannot beat "the median trip time for this pickup zone and hour", it has not earned its place.

# %%
rows = []; pb = {}
with stage("baselines", 600):
    for name, b in M.baselines().items():
        b.fit(tr, tr.y_log.values); p = b.predict(tu); pb[name] = p; rows.append(srow(name, yt, p))
    for name, col in (("line on log meter miles (after the ride)", "trip_distance"), ("line on log zone-centre miles (at booking)", "dist_c")):
        ll = M.LogLine(col).fit(tr.dropna(subset=[col]), tr.dropna(subset=[col]).y_log.values)
        p = ll.predict(tu.assign(**{col: tu[col].fillna(tu[col].median())})); pb[name] = p; rows.append(srow(name, yt, p))
bl = pd.DataFrame(rows).sort_values("MAE min").reset_index(drop=True)
display(bl.style.format({"MAE min": "{:.2f}", "median % error": "{:.1f}", "within 20% share": "{:.3f}", "bias min": "{:+.2f}"}))

# %%
fig, ax = plt.subplots(figsize=(9, 4.4))
b2 = bl.sort_values("MAE min", ascending=False)
ax.barh(b2.model, b2["MAE min"], color=["#70ad47" if "after" in m else "#4472c4" for m in b2.model])
for i, v in enumerate(b2["MAE min"]): ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
ax.set_xlabel("average miss in minutes on the tune week"); ax.set_title("Duration baselines (green line uses the meter distance, known only after the ride)")
best_b = bl.iloc[0]; worst_b = bl.iloc[-1]
book_b = bl[~bl.model.str.contains("after the ride")].iloc[0]
rep.result("best at-booking baseline", book_b.model); rep.result("best at-booking baseline MAE min", round(book_b["MAE min"], 3))
rep.result("duration baseline same-guess MAE min", round(float(bl[bl.model.str.startswith("same guess")]["MAE min"].iloc[0]), 3))
rep.fig(fig, "baselines_duration", f"Best simple rule: '{best_b.model}' with an average miss of {best_b['MAE min']:.2f} minutes. The best rule that works at booking time is '{book_b.model}' ({book_b['MAE min']:.2f} min); the same-guess-for-everyone rule misses by {worst_b['MAE min']:.2f} minutes. The models below must beat {book_b['MAE min']:.2f}.", S2)

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
sm = tr.sample(min(len(tr), 20000), random_state=1); SL = []
for a, col, lab, c in zip(axs, ["trip_distance", "dist_c"], ["meter miles (after the ride)", "straight-line miles between zone centres (at booking)"], ["#70ad47", "#4472c4"]):
    s = sm.dropna(subset=[col]); s = s[s[col] > .05]
    a.hexbin(np.log10(s[col]), s.y_log, gridsize=60, bins="log", cmap="Greys", mincnt=1)
    ll = M.LogLine(col).fit(s, s.y_log.values); xs = np.linspace(np.log10(.1), np.log10(s[col].max()), 50)
    a.plot(xs, ll.a + ll.b * np.log(10 ** xs), color=c, lw=2); a.set_xlabel(f"log10 of {lab}"); a.set_ylabel("log of trip minutes")
    a.set_title(f"slope {ll.b:.2f}"); SL.append(ll.b)
r1 = np.corrcoef(np.log(sm.trip_distance.clip(.05)), sm.y_log)[0, 1]; r2 = np.corrcoef(np.log(sm.dist_c.fillna(sm.dist_c.median()).clip(.05)), sm.y_log)[0, 1]
rep.fig(fig, "distance_lines", f"Meter distance tracks log minutes with correlation {r1:.2f}; the booking-time centre-to-centre distance reaches {r2:.2f}. The slopes are {SL[0]:.2f} (meter miles) and {SL[1]:.2f} (zone centres), {'both below 1' if max(SL) < 1 else 'at least one is 1 or higher'} (trips of twice the distance take less than twice as long), which fits longer trips using faster roads.", S2)

# %% [markdown]
# ## 3. Boosted trees on duration: an ablation ladder
# I add one group of features at a time. Each rung is scored two ways: rolling-origin folds inside the training weeks (mean and spread over 3 folds) and the tune week.

# %%
ladder = {
    "time only (hour, weekday, rush, passengers)": F.BOOK_TIME,
    "+ pickup and dropoff zone ids": F.BOOK_TIME + F.BOOK_ZONE,
    "+ zone-centre geometry (at booking)": F.BOOK,
    "+ meter miles (after the ride)": F.BOOK + F.AFTER,
}
lad = []; models = {}
with stage("ladder", 1500):
    for name, feats in ladder.items():
        cvs = M.cv_scores(lambda f=feats: M.lgbm(**P), F.as_model_frame(cv_s, feats), cv_s.y_log.values, folds, lambda y, p: M.dur_scores(y, p)["MAE min"])
        m = fitm(fit_s, feats); models[name] = (m, feats)
        sc = M.dur_scores(yt, pr(m, tu, feats)); tc = M.dur_scores(fit_s.y_log.values, pr(m, fit_s, feats))
        lad.append({"features": name, "CV MAE mean": cvs[0].mean(), "CV MAE std": cvs[0].std(), "tune MAE min": sc["MAE min"], "tune median % error": sc["median % error"], "tune within 20%": sc["within 20% share"], "train MAE min": tc["MAE min"]})
        print(f"{name}: tune MAE {sc['MAE min']:.2f}")
lad = pd.DataFrame(lad); display(lad.style.format(precision=3))

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
x = np.arange(len(lad)); axs[0].bar(x, lad["CV MAE mean"], yerr=np.clip(lad["CV MAE std"], 0, None), color="#4472c4", capsize=4, label="rolling folds (mean, spread)")
axs[0].plot(x, lad["tune MAE min"], "o", color="#ed7d31", ms=8, label="tune week")
axs[0].axhline(book_b["MAE min"], color="k", ls="--", lw=1, label="best at-booking baseline")
axs[0].set_xticks(x); axs[0].set_xticklabels([f"rung {i+1}" for i in x]); axs[0].set_ylabel("MAE in minutes"); axs[0].legend(fontsize=8); axs[0].set_title("Ablation ladder (rungs listed on the right)")
axs[1].axis("off"); axs[1].text(0, .95, "\n".join(f"rung {i+1}: {n}" for i, n in enumerate(lad.features)), va="top", fontsize=9)
bk = lad.iloc[2]; tm = lad.iloc[0]; af = lad.iloc[3]
gain = 100 * (book_b["MAE min"] - bk["tune MAE min"]) / book_b["MAE min"]
rep.result("duration best at-booking model tune MAE min", round(bk["tune MAE min"], 3)); rep.result("duration after-the-ride model tune MAE min", round(af["tune MAE min"], 3))
rep.result("duration gain over best at-booking baseline %", round(gain, 1))
rep.fig(fig, "ablation_ladder", f"Time alone gives {tm['tune MAE min']:.2f} minutes of average miss; adding zones and centre geometry reaches {bk['tune MAE min']:.2f} ({abs(gain):.1f}% {'better' if gain > 0 else 'worse'} than the best simple rule). Adding the meter distance (only known after the ride) reaches {af['tune MAE min']:.2f}. The rolling-fold average ({bk['CV MAE mean']:.2f} +/- {bk['CV MAE std']:.2f}) and the tune week ({bk['tune MAE min']:.2f}) tell a {'matching' if abs(bk['CV MAE mean']-bk['tune MAE min']) < 2*max(bk['CV MAE std'], .05) else 'different'} story.", S3)

# %%
m3, f3 = models["+ zone-centre geometry (at booking)"]; p3 = pr(m3, tu, f3)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
axs[0].hexbin(np.exp(yt).clip(0, 80), np.exp(p3).clip(0, 80), gridsize=70, bins="log", cmap="viridis", mincnt=1); axs[0].plot([0, 80], [0, 80], "r--", lw=1)
axs[0].set_xlabel("actual minutes"); axs[0].set_ylabel("predicted minutes"); axs[0].set_title("At-booking model, tune week")
res_ = np.exp(p3) - np.exp(yt); axs[1].hist(res_.clip(-30, 30), bins=100, color="#4472c4"); axs[1].axvline(0, color="k", lw=.8); axs[1].set_xlabel("predicted minus actual minutes"); axs[1].set_title("Miss size")
lg = np.exp(yt) > 40
LONG = (f"For actual trips over 40 minutes the average prediction is {np.exp(p3)[lg].mean():.1f} minutes against {np.exp(yt)[lg].mean():.1f} actual ({'predicted short' if np.exp(p3)[lg].mean() < np.exp(yt)[lg].mean() else 'predicted long'}). " if lg.any() else "")
rep.fig(fig, "pred_vs_actual", f"The at-booking model's predictions follow the diagonal with a spread of misses (average {np.abs(res_).mean():.2f} minutes). {LONG}Bias overall is {res_.mean():+.2f} minutes.", S3)

# %%
sizes = [s for s in (2000, 5000, 15000, 40000, N_FIT) if s <= len(fit_s)]
lc = []
with stage("learning curve", 600):
    for s in sizes:
        sub = tr.sample(s, random_state=SEED); m = fitm(sub, F.BOOK); lc.append((s, M.dur_scores(yt, pr(m, tu, F.BOOK))["MAE min"]))
lc = pd.DataFrame(lc, columns=["rows", "MAE"])
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.plot(lc.rows, lc.MAE, "o-", color="#4472c4"); ax.set_xscale("log"); ax.set_xlabel("training rows (log scale)"); ax.set_ylabel("tune-week MAE minutes"); ax.set_title("Does more data help?")
last = lc.iloc[-1]; prev = lc.iloc[-2] if len(lc) > 1 else lc.iloc[-1]
drop = 100 * (prev.MAE - last.MAE) / prev.MAE
rep.fig(fig, "learning_curve", f"Going from {int(prev.rows):,} to {int(last.rows):,} training rows moves the tune-week miss from {prev.MAE:.2f} to {last.MAE:.2f} minutes ({abs(drop):.1f}% {'better' if drop > 0 else 'worse'}). " + ("The curve is still falling, so the full sample on Kaggle should beat this." if drop > 1 else "The curve has flattened; more rows of the same kind give little."), S3)

# %% [markdown]
# ### Tuning
# Two settings matter most for trees on this data: **leaves** (how detailed each tree may get) and **minimum rows per leaf** (how many trips a rule needs before it is trusted). I try four combinations on the rolling folds only; the tune week picks nothing here.

# %%
grid = [(nl, mc) for nl in (15, 63) for mc in (20, 120)]
tg = []
with stage("tuning", 900):
    for nl, mc in grid:
        c = M.cv_scores(lambda nl=nl, mc=mc: M.lgbm(**P, num_leaves=nl, min_child_samples=mc), F.as_model_frame(cv_s, F.BOOK), cv_s.y_log.values, folds, lambda y, p: M.dur_scores(y, p)["MAE min"])[0]
        tg.append({"leaves": nl, "min rows per leaf": mc, "CV MAE": c.mean(), "CV std": c.std()})
tg = pd.DataFrame(tg); best = tg.sort_values("CV MAE").iloc[0]; display(tg)
BEST = dict(num_leaves=int(best.leaves), min_child_samples=int(best["min rows per leaf"]))
fig, ax = plt.subplots(figsize=(5.5, 4))
piv = tg.pivot(index="leaves", columns="min rows per leaf", values="CV MAE")
heat_ = ax.imshow(piv.values, cmap="viridis_r"); ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", color="w", fontsize=9)
ax.set_xlabel("minimum rows per leaf"); ax.set_ylabel("leaves per tree"); ax.set_title("Tuning grid (rolling-fold MAE minutes)"); ax.grid(False)
spread = tg["CV MAE"].max() - tg["CV MAE"].min()
rep.result("tuned num_leaves", BEST["num_leaves"]); rep.result("tuned min_child_samples", BEST["min_child_samples"])
rep.fig(fig, "tuning_grid", f"Best setting: {BEST['num_leaves']} leaves and at least {BEST['min_child_samples']} rows per leaf ({best['CV MAE']:.3f} minutes). The whole grid spans only {spread:.3f} minutes while the fold-to-fold spread is about {best['CV std']:.3f}, so the settings matter {'little' if spread < 2 * best['CV std'] else 'a visible amount'} compared with the choice of features.", S3)
pathlib.Path(PROJ / "data").mkdir(exist_ok=True)
(PROJ / "data" / ("params_smoke.json" if D.SMOKE else "params.json")).write_text(json.dumps(BEST))

# %%
with stage("log vs raw target", 600):
    mraw = M.lgbm(**{**P, **BEST}).fit(F.as_model_frame(fit_s, F.BOOK), np.exp(fit_s.y_log)); pr_raw = mraw.predict(F.as_model_frame(tu, F.BOOK)).clip(.5, None)
    mlog = M.lgbm(**{**P, **BEST}).fit(F.as_model_frame(fit_s, F.BOOK), fit_s.y_log); pr_log = np.exp(mlog.predict(F.as_model_frame(tu, F.BOOK)))
yt_min = np.exp(yt)
tt = pd.DataFrame({"target": ["minutes", "log of minutes"], "MAE min": [np.abs(pr_raw - yt_min).mean(), np.abs(pr_log - yt_min).mean()],
                   "median % error": [100 * np.median(np.abs(pr_raw - yt_min) / yt_min), 100 * np.median(np.abs(pr_log - yt_min) / yt_min)],
                   "bias min": [(pr_raw - yt_min).mean(), (pr_log - yt_min).mean()]})
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for a, c in zip(axs, ["MAE min", "median % error", "bias min"]):
    a.bar(tt.target, tt[c], color=["#c0504d", "#4472c4"]); a.set_title(c); a.axhline(0, color="k", lw=.6)
    for i, v in enumerate(tt[c]): a.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
w = tt.set_index("target")
rep.fig(fig, "log_vs_raw", f"Training on log minutes gives MAE {w.loc['log of minutes','MAE min']:.2f} against {w.loc['minutes','MAE min']:.2f} for raw minutes, and a typical % error of {w.loc['log of minutes','median % error']:.1f}% against {w.loc['minutes','median % error']:.1f}%. The log target {'wins' if w.loc['log of minutes','MAE min'] < w.loc['minutes','MAE min'] else 'loses'} on average miss and {'wins' if w.loc['log of minutes','median % error'] < w.loc['minutes','median % error'] else 'loses'} on typical % error; its bias in minutes is {w.loc['log of minutes','bias min']:+.2f} against {w.loc['minutes','bias min']:+.2f}.", S3)

# %% [markdown]
# ## 4. A likely range for every trip
# A rider cares about "usually 15 to 25 minutes". I train two more models aimed at the 10th and 90th percentile. A good range covers about 80% of real trips and is narrower than a one-size-fits-all band.

# %%
with stage("quantiles", 900):
    q = {a: fitm(fit_s, F.BOOK, obj="quantile", alpha=a, **BEST) for a in (.1, .5, .9)}
    pq = {a: pr(m, tu, F.BOOK) for a, m in q.items()}
    lo_, md_, hi_ = np.minimum(pq[.1], pq[.9]), pq[.5], np.maximum(pq[.1], pq[.9])         # sort in case two quantile models cross
    resid_tr = fit_s.y_log.values - pr(m3, fit_s, F.BOOK); b10, b90 = np.percentile(resid_tr, [10, 90])
    flat_lo, flat_hi = p3 + b10, p3 + b90
cov = float(((yt >= lo_) & (yt <= hi_)).mean()); cov_flat = float(((yt >= flat_lo) & (yt <= flat_hi)).mean())
wid, wid_flat = float(np.mean(np.exp(hi_) - np.exp(lo_))), float(np.mean(np.exp(flat_hi) - np.exp(flat_lo)))
rep.result("duration range coverage tune week (target 0.80)", round(cov, 3)); rep.result("duration range mean width min", round(wid, 2))
print(f"quantile range: coverage {cov:.3f}, mean width {wid:.1f} min | one-size band: coverage {cov_flat:.3f}, width {wid_flat:.1f}")

# %%
ok_ = (yt >= lo_) & (yt <= hi_)
bins_p = pd.qcut(np.exp(md_), 10, duplicates="drop")
cb = pd.DataFrame({"cov": ok_, "wq": np.exp(hi_) - np.exp(lo_), "wf": np.exp(flat_hi) - np.exp(flat_lo), "okf": (yt >= flat_lo) & (yt <= flat_hi)}).groupby(bins_p, observed=True).mean()
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].plot(range(len(cb)), cb["cov"], "o-", color="#4472c4", label="quantile model"); axs[0].plot(range(len(cb)), cb["okf"], "s--", color="#c0504d", label="one-size band"); axs[0].axhline(.8, color="k", lw=.8)
axs[0].set_xlabel("predicted-duration decile (short to long)"); axs[0].set_ylabel("share of trips inside the range"); axs[0].set_ylim(0, 1.02); axs[0].legend(); axs[0].set_title("Coverage by predicted length")
axs[1].plot(range(len(cb)), cb.wq, "o-", color="#4472c4", label="quantile model"); axs[1].plot(range(len(cb)), cb.wf, "s--", color="#c0504d", label="one-size band"); axs[1].set_xlabel("predicted-duration decile"); axs[1].set_ylabel("range width in minutes"); axs[1].legend(); axs[1].set_title("Width of the range")
rep.fig(fig, "interval_calibration", f"Overall coverage is {100*cov:.1f}% for the quantile model (target 80%) and {100*cov_flat:.1f}% for a one-size band; the mean widths are {wid:.1f} and {wid_flat:.1f} minutes. Coverage across deciles runs from {100*cb['cov'].min():.0f}% to {100*cb['cov'].max():.0f}% for the quantile model and from {100*cb['okf'].min():.0f}% to {100*cb['okf'].max():.0f}% for the band. The quantile model {'falls short of' if cov < .78 else 'is close to'} the 80% target.", S4)

# %%
i = np.random.default_rng(3).choice(len(tu), 70, replace=False); i = i[np.argsort(md_[i])]
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.vlines(range(len(i)), np.exp(lo_[i]), np.exp(hi_[i]), color="#9dc3e6", lw=3, label="predicted 10th to 90th range")
ax.plot(range(len(i)), np.exp(md_[i]), "_", color="#1f4e79", ms=8, label="predicted median")
hit = ok_[i]; ax.plot(np.where(hit)[0], np.exp(yt[i][hit]), "o", color="#70ad47", ms=4, label="actual, inside"); ax.plot(np.where(~hit)[0], np.exp(yt[i][~hit]), "o", color="#c0504d", ms=4, label="actual, outside")
ax.set_xlabel("70 random tune-week trips, sorted by predicted median"); ax.set_ylabel("minutes"); ax.legend(fontsize=8, ncol=2); ax.set_yscale("log"); ax.set_title("Ranges for single trips")
rep.fig(fig, "interval_examples", f"Of these 70 trips, {int(hit.sum())} actual times fall inside their range ({100*hit.mean():.0f}%). The ranges widen as the predicted time grows, so a 40-minute prediction comes with a visibly wider band than a 6-minute one.", S4)

# %%
bc = pd.DataFrame({"b": tu.pu_borough.values, "ok": ok_, "w": np.exp(hi_) - np.exp(lo_)}).groupby("b").agg(cov=("ok", "mean"), n=("ok", "size"), w=("w", "mean")); bc = bc[bc.n >= 100]
fig, ax = plt.subplots(figsize=(7.5, 3.8)); se = np.clip(1.96 * np.sqrt(bc["cov"] * (1 - bc["cov"]) / bc.n), 0, None)
ax.bar(bc.index, bc["cov"], yerr=se, color="#4472c4", capsize=4); ax.axhline(.8, color="k", lw=.8); ax.set_ylim(0, 1); ax.set_ylabel("coverage (95% range)"); ax.set_title("Range coverage by pickup borough")
wb = bc["cov"].idxmin(); bb = bc["cov"].idxmax()
rep.fig(fig, "interval_borough", (f"Coverage by borough runs from {100*bc['cov'].min():.0f}% ({wb}, {int(bc.loc[wb,'n']):,} trips) to {100*bc['cov'].max():.0f}% ({bb}). The target is 80%; " + ("every borough is within 6 points of it." if (bc['cov'].sub(.8).abs() < .06).all() else f"the borough furthest away is {(bc['cov'].sub(.8).abs()).idxmax()} at {100*bc.loc[(bc['cov'].sub(.8).abs()).idxmax(),'cov']:.0f}%.") if len(bc) > 1 else f"Only {', '.join(bc.index)} has 100 or more trips here, so there is nothing to compare across boroughs in this run."), S4)

# %% [markdown]
# ## 5. Tip share (card payers)
# Cash tips are never recorded, so cash rows always show a tip of zero. The study trains on card trips only. To show why, I also train the "trap" model on every payment type and score it on card trips.

# %%
def tipset(x):
    c = x[(x.payment_type == 1) & x.tip_share.notna() & (x.tip_share < 1)].copy(); c["tip_pts"] = (c.tip_share.clip(0, .5) * 100); return c
ctr, ctu = tipset(tr), tipset(tu)
trap_tr = tr[tr.tip_share.notna() & (tr.tip_share < 1)].copy(); trap_tr["tip_pts"] = trap_tr.tip_share.clip(0, .5) * 100
def tscore(y, p): return {"MAE points": float(np.mean(np.abs(y - p))), "within 2 points": float(np.mean(np.abs(y - p) <= 2)), "bias points": float(np.mean(p - y))}
tb = []
glob = ctr.tip_pts.median()
tb.append({"model": "same guess for everyone (median)", **tscore(ctu.tip_pts.values, np.full(len(ctu), glob))})
for nm, col in (("median by pickup borough", "pu_borough"), ("median by hour", "hour")):
    mm = ctr.groupby(col).tip_pts.median(); tb.append({"model": nm, **tscore(ctu.tip_pts.values, ctu[col].map(mm).fillna(glob).values)})
fb_ = pd.cut(ctr.fare_amount, [0, 8, 12, 18, 30, 60, 1000]); mm = ctr.groupby(fb_, observed=True).tip_pts.median()
tb.append({"model": "median by fare size", **tscore(ctu.tip_pts.values, pd.cut(ctu.fare_amount, [0, 8, 12, 18, 30, 60, 1000]).map(mm).astype(float).fillna(glob).values)})
tfit = ctr.sample(min(len(ctr), N_FIT), random_state=SEED)
with stage("tip models", 900):
    tm_ = M.lgbm("l1", **{**P, **BEST}).fit(F.as_model_frame(tfit, F.TIP_FEATS), tfit.tip_pts); ptip = tm_.predict(F.as_model_frame(ctu, F.TIP_FEATS))
    tb.append({"model": "boosted trees (L1 loss), card payers only", **tscore(ctu.tip_pts.values, ptip)})
    no_fare = [f for f in F.TIP_FEATS if f not in ("fare_amount", "tolls_amount", "extra")]
    tm2 = M.lgbm("l1", **{**P, **BEST}).fit(F.as_model_frame(tfit, no_fare), tfit.tip_pts); tb.append({"model": "boosted trees without fare and extras", **tscore(ctu.tip_pts.values, tm2.predict(F.as_model_frame(ctu, no_fare)))})
    tr_s = trap_tr.sample(min(len(trap_tr), N_FIT), random_state=SEED)
    tm3 = M.lgbm("l1", **{**P, **BEST}).fit(F.as_model_frame(tr_s, F.TIP_FEATS), tr_s.tip_pts); ptrap = tm3.predict(F.as_model_frame(ctu, F.TIP_FEATS))
    tb.append({"model": "TRAP: trees trained on cash and card together", **tscore(ctu.tip_pts.values, ptrap)})
    tm4 = M.lgbm("l2", **{**P, **BEST}).fit(F.as_model_frame(tfit, F.TIP_FEATS), tfit.tip_pts); tb.append({"model": "boosted trees (squared loss)", **tscore(ctu.tip_pts.values, tm4.predict(F.as_model_frame(ctu, F.TIP_FEATS)))})
tb = pd.DataFrame(tb); display(tb.style.format(precision=3))

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
t2 = tb.sort_values("MAE points", ascending=False)
axs[0].barh(t2.model, t2["MAE points"], color=["#c0504d" if "TRAP" in m else "#4472c4" for m in t2.model]); axs[0].set_xlabel("average miss in percentage points of tip share"); axs[0].set_title("Tip share models, tune week (card payers)")
for i, v in enumerate(t2["MAE points"]): axs[0].text(v, i, f" {v:.2f}", va="center", fontsize=8)
axs[1].barh(t2.model, t2["within 2 points"] * 100, color=["#c0504d" if "TRAP" in m else "#70ad47" for m in t2.model]); axs[1].set_xlabel("% of trips predicted within 2 points"); axs[1].set_yticklabels([])
sg = tb.iloc[0]; tt_ = tb[tb.model.str.startswith("boosted trees (L1")].iloc[0]; trap = tb[tb.model.str.startswith("TRAP")].iloc[0]
rep.result("tip share same-guess MAE points", round(sg["MAE points"], 3)); rep.result("tip share model MAE points", round(tt_["MAE points"], 3)); rep.result("tip trap model bias points on card trips", round(trap["bias points"], 3))
rep.fig(fig, "tip_models", f"The boosted model misses by {tt_['MAE points']:.2f} points on average against {sg['MAE points']:.2f} for the same guess, {abs(100*(sg['MAE points']-tt_['MAE points'])/sg['MAE points']):.1f}% {'better' if tt_['MAE points'] < sg['MAE points'] else 'worse'}{', too small a gain to matter in practice' if abs(sg['MAE points']-tt_['MAE points']) < .02 * sg['MAE points'] else ''}. The trap model, trained with the cash rows included, misses card payers by {trap['MAE points']:.2f} points and its average error is {trap['bias points']:+.2f} points ({'predicts too low' if trap['bias points'] < 0 else 'predicts too high'}).", S5)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(ctu.tip_pts, bins=np.arange(0, 50.5, .5), color="#7030a0", alpha=.6, label="actual"); ax.hist(ptip, bins=np.arange(0, 50.5, .5), color="#ed7d31", alpha=.6, label="predicted")
ax.set_xlabel("tip share (%)"); ax.set_ylabel("card trips"); ax.legend(); ax.set_title("Actual and predicted tip share are different shapes")
sp_ = float((np.abs(ctu.tip_pts - 20) < .5).mean()); pp_ = float((np.abs(ptip - 20) < .5).mean())
rep.fig(fig, "tip_pred_shape", f"{100*sp_:.0f}% of real card trips tip within half a point of 20%, and {100*pp_:.0f}% of predictions land there. A model that minimises average error predicts a typical share, so its predictions form {'a narrower pile' if pp_ > sp_ else 'a wider spread'} than the real lumpy tips and give no sign of the next customer's exact tip.", S5)

# %%
leak = ctr.sample(min(len(ctr), N_FIT), random_state=SEED)
with stage("leak check", 300):
    ml = M.lgbm("l1", **{**P, **BEST}).fit(F.as_model_frame(leak.assign(pre_tip=leak.pre_tip), F.TIP_FEATS).assign(pre_tip=leak.pre_tip.values), leak.tip_pts)
    pl = ml.predict(F.as_model_frame(ctu, F.TIP_FEATS).assign(pre_tip=ctu.pre_tip.values))
    ml2 = M.lgbm("l1", **{**P, **BEST}).fit(F.as_model_frame(leak, F.TIP_FEATS).assign(tot=leak.total_amount.values), leak.tip_pts)
    pl2 = ml2.predict(F.as_model_frame(ctu, F.TIP_FEATS).assign(tot=ctu.total_amount.values))
lk = pd.DataFrame({"setup": ["clean features", "plus bill before tip (fair input, known at the card screen)", "plus total_amount (contains the tip: leak)"],
                   "MAE points": [tt_["MAE points"], np.abs(ctu.tip_pts - pl).mean(), np.abs(ctu.tip_pts - pl2).mean()]})
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.barh(lk.setup[::-1], lk["MAE points"][::-1], color=["#c0504d", "#ed7d31", "#70ad47"])
for i, v in enumerate(lk["MAE points"][::-1]): ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
ax.set_xlabel("tune-week MAE in points"); ax.set_title("Leakage check: columns that would give the answer away")
rep.result("tip leak check MAE with total_amount", round(float(lk["MAE points"].iloc[2]), 3))
rep.fig(fig, "tip_leakage", f"Adding total_amount (it contains the tip) moves the miss from {lk['MAE points'].iloc[0]:.2f} to {lk['MAE points'].iloc[2]:.2f} points, a gain that comes from the answer hiding in the input, so it is never used. The pre-tip bill is a fair input and gives {lk['MAE points'].iloc[1]:.2f}; fare, extras and tolls already carry almost all of it.", S5)

# %% [markdown]
# ## 6. The plain fare check: metered formula against a model
# The meter charges 3.00 to start, then 0.70 for every fifth of a mile when moving above 12 mph or every 60 seconds when slower. The fare column is that metered part only (extras and tolls are separate). So for ordinary city trips the formula should explain nearly everything, and the question is **what is left for a model to add**.

# %%
met = lambda x: x[x.regime == "metered city trip"]
mtr, mtu = met(tr), met(tu); ya = mtu.fare_amount.values
def fscore(y, p): ae = np.abs(p - y); return {"MAE $": float(ae.mean()), "median % error": float(100 * np.median(ae / y)), "within $1": float((ae <= 1).mean()), "bias $": float((p - y).mean())}
fr = []
fr.append({"method": "published meter formula (needs minutes and miles)", **fscore(ya, M.meter_formula(mtu))})
Xl = np.c_[np.ones(len(mtr)), mtr.trip_distance, mtr.dur_min]; coef = np.linalg.lstsq(Xl, mtr.fare_amount.values, rcond=None)[0]
fr.append({"method": "refitted line: base + per mile + per minute", **fscore(ya, np.c_[np.ones(len(mtu)), mtu.trip_distance, mtu.dur_min] @ coef)})
AFT = F.BOOK + F.AFTER + ["dur_min"]
mfit = mtr.sample(min(len(mtr), N_FIT), random_state=SEED)
with stage("fare models", 900):
    fb1 = fitm(mfit, F.BOOK, y="fare_amount", **BEST); fr.append({"method": "trees at booking (zones and time only)", **fscore(ya, pr(fb1, mtu, F.BOOK))})
    fb2 = fitm(mfit, AFT, y="fare_amount", **BEST); fr.append({"method": "trees after the ride (adds miles and minutes)", **fscore(ya, pr(fb2, mtu, AFT))})
    mfit = mfit.assign(res=mfit.fare_amount - M.meter_formula(mfit)); fb3 = fitm(mfit, AFT, y="res", **BEST)
    pf3 = M.meter_formula(mtu) + pr(fb3, mtu, AFT); fr.append({"method": "formula plus trees on what the formula misses", **fscore(ya, pf3)})
fr = pd.DataFrame(fr); display(fr.style.format(precision=3))
jf = tu[tu.regime == "JFK flat fare"]
jfk_mae = float(np.abs(jf.fare_amount - 70).mean()) if len(jf) else float("nan")

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
f2 = fr.sort_values("MAE $", ascending=False)
axs[0].barh(f2.method, f2["MAE $"], color="#4472c4"); axs[0].set_xlabel("average miss in dollars on the tune week"); axs[0].set_title("Metered city trips")
for i, v in enumerate(f2["MAE $"]): axs[0].text(v, i, f" {v:.2f}", va="center", fontsize=8)
axs[1].barh(f2.method, f2["within $1"] * 100, color="#70ad47"); axs[1].set_xlabel("% of trips within one dollar"); axs[1].set_yticklabels([])
pf, bk_, af_, bo_ = fr.iloc[0], fr.iloc[2], fr.iloc[3], fr.iloc[4]
for k, v in (("fare published formula MAE $", pf["MAE $"]), ("fare trees at booking MAE $", bk_["MAE $"]), ("fare formula plus trees MAE $", bo_["MAE $"])): rep.result(k, round(float(v), 3))
rep.fig(fig, "fare_methods", f"The published formula misses by ${pf['MAE $']:.2f} on average. The refit line gives ${fr.iloc[1]['MAE $']:.2f}. Trees that know only time and zones (a quote at booking) miss by ${bk_['MAE $']:.2f}. Adding the formula's own inputs and letting trees fix what it misses reaches ${bo_['MAE $']:.2f} ({100*(pf['MAE $']-bo_['MAE $'])/pf['MAE $']:.0f}% better than the formula alone). " + (f"JFK flat-fare trips miss by ${jfk_mae:.2f} if you simply say $70." if len(jf) else "No JFK flat-fare trips fall in this tune week."), S6)

# %%
rs = pd.DataFrame({"f": mtu.fare_amount.values - M.meter_formula(mtu), "t": ya - pf3, "d": pd.cut(mtu.trip_distance.values, [0, 1, 2, 3, 5, 8, 12, 50])})
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].hist(rs.f.clip(-8, 12), bins=100, alpha=.6, color="#c0504d", label="formula alone"); axs[0].hist(rs.t.clip(-8, 12), bins=100, alpha=.6, color="#4472c4", label="formula plus trees"); axs[0].legend(); axs[0].set_xlabel("actual minus predicted fare (dollars)"); axs[0].set_title("Fare misses")
g_ = rs.groupby("d", observed=True).agg(f=("f", lambda x: x.abs().mean()), t=("t", lambda x: x.abs().mean()))
axs[1].plot(range(len(g_)), g_.f, "o-", color="#c0504d", label="formula alone"); axs[1].plot(range(len(g_)), g_.t, "o-", color="#4472c4", label="formula plus trees"); axs[1].set_xticks(range(len(g_))); axs[1].set_xticklabels([str(i) for i in g_.index], rotation=30, fontsize=8)
axs[1].set_xlabel("meter miles"); axs[1].set_ylabel("average miss in dollars"); axs[1].legend(); axs[1].set_title("Where the trees help")
bigg = (g_.f - g_.t).idxmax()
rep.fig(fig, "fare_residuals", f"The trees help most on trips of {bigg} miles (average miss ${g_.loc[bigg,'f']:.2f} falls to ${g_.loc[bigg,'t']:.2f}). The other distance bands are shown on the right.", S6)
print("figures:", rep.count())
