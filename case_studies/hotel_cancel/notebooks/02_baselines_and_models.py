# %% [markdown]
# # Hotel cancellations, part 2: baselines, models and one-change experiments
#
# Part 1 found what the data looks like and which columns are late information. Now I build the predictor. The rule for this notebook: **every choice is tested, and I write why I made it.** Everything here uses only the practice data (arrivals up to the end of 2016). The 2017 exam stays locked until part 3.
#
# **How I score, in plain words.**
# * **AUC**: the chance that a random cancelled booking gets a higher cancel probability than a random kept one. 0.5 is a coin flip, 1.0 is perfect. It ignores which cut-off I pick, so it is a fair first comparison.
# * **PR-AUC**: how well the model puts real cancellations at the top of the list while keeping the list clean. A model that guesses blindly scores the cancel rate (about 0.37).
# * **Brier score**: the average squared gap between the probability and what happened (0 is perfect, lower is better). It checks that the probabilities themselves are sensible.
# * **Log loss**: like Brier but it punishes confident wrong answers much harder. Lower is better.
#
# **Cross-validation (CV) that respects time.** Instead of shuffling, I train on all the early months, test on the next block of months, then move forward. Five blocks give five scores. I report the **mean and the spread (standard deviation, sd)** of those five, because a mean without a spread hides how much the score jumps around.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from sklearn.metrics import roc_auc_score
from reportkit import Report, stage
from data import load_raw, clean, DEV_END, out_dir
from features import add_features, NUM, CAT, LATE_NUM
from models import scores, month_folds, logit, lgbm, forest, baseline, SEED

rep = Report(out_dir(PROJ))
SEC = "2. Baselines, models and experiments"
with stage("load", 180): raw = load_raw()
df, _ = clean(raw); f = add_features(df)
dev = f[f.arrival_date <= DEV_END].sort_values("arrival_date").reset_index(drop=True)
y = dev.is_canceled
MAIN = NUM + CAT
dev["ym"] = dev.arrival_date.dt.year * 12 + dev.arrival_date.dt.month
twin = dev.drop(columns=["arrival_date", "status_date", "booking_date", "ym"]).duplicated(keep=False).values   # row has an identical twin
dupe = dev.drop(columns=["arrival_date", "status_date", "booking_date", "ym"]).duplicated(keep="first").values  # row is a later copy
print(f"practice rows {len(dev):,}, cancel rate {100*y.mean():.1f}%, rows with an identical twin {100*twin.mean():.0f}%, {len(MAIN)} booking-time columns")

def cv(make, cols=MAIN, train_ok=None, window=None, keep_pred=False):
    """Time-ordered CV: one row of scores per fold. train_ok = boolean mask of allowed training rows, window = only the last N months of history."""
    rows, preds = [], []
    for tr, te, lab in month_folds(dev, 5):
        if train_ok is not None: tr = tr[train_ok[tr]]
        if window is not None: tr = tr[dev.ym.values[tr] >= dev.ym.values[te].min() - window]
        m = make().fit(dev.iloc[tr][cols], y.iloc[tr]); p = m.predict_proba(dev.iloc[te][cols])[:, 1]
        r = scores(y.iloc[te], p); r.update(fold=lab, n_train=len(tr), n_test=len(te), base_rate=y.iloc[te].mean()); rows.append(r)
        if keep_pred: preds.append(pd.Series(p, index=dev.index[te]))
    out = pd.DataFrame(rows)
    return (out, pd.concat(preds)) if keep_pred else out
def ms(t, c="auc"): return f"{t[c].mean():.3f} (sd {t[c].std():.3f})"

# %% [markdown]
# ## 1. The dumb guesses first (baselines)
# **Why:** a model only means something next to a simple alternative. If a fancy model cannot beat "guess the overall cancel rate for everyone", the fancy model is pointless. A one-column model shows how much of the signal sits in a single obvious column.

# %%
BASE = {"Guess the overall rate for everyone": (baseline, ["lead_time"]),
        "Lead time alone (logistic)": (lambda: logit(["lead_time"], []), ["lead_time"]),
        "Hotel + segment + lead time (logistic)": (lambda: logit(["lead_time"], ["hotel", "market_segment"]), ["lead_time", "hotel", "market_segment"])}
bt = {}
with stage("baselines", 300):
    for n, (mk, cols) in BASE.items(): bt[n] = cv(mk, cols)
bs = pd.DataFrame({n: pd.Series({"AUC": t.auc.mean(), "AUC sd": t.auc.std(), "PR-AUC": t.pr_auc.mean(), "PR-AUC sd": t.pr_auc.std(), "Brier": t.brier.mean(), "Log loss": t.logloss.mean()}) for n, t in bt.items()}).T.round(3); display(bs)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a_, (c, t) in zip(ax, [("auc", "AUC (0.5 = coin flip)"), ("pr_auc", "PR-AUC (blind guess = cancel rate)")]):
    m_ = [bt[n][c].mean() for n in BASE]; s_ = [bt[n][c].std() for n in BASE]
    a_.barh(list(BASE)[::-1], m_[::-1], xerr=s_[::-1], color=["C0", "C0", "C7"], capsize=3); a_.set_title(t)
    for i, v in enumerate(m_[::-1]): a_.text(v, i, f" {v:.3f}", va="center", fontsize=8)
ax[1].set_yticklabels([])
rep.fig(fig, "baselines", f"The blind guess scores AUC {bt['Guess the overall rate for everyone'].auc.mean():.2f}. Lead time alone reaches {ms(bt['Lead time alone (logistic)'])}, and adding hotel and market segment gives {ms(bt['Hotel + segment + lead time (logistic)'])}. These are the numbers any real model has to beat.", SEC)
rep.result("baseline AUC: blind guess", bt['Guess the overall rate for everyone'].auc.mean()); rep.result("baseline AUC: lead time alone", bt['Lead time alone (logistic)'].auc.mean())

# %% [markdown]
# ## 2. Three real models
# **Why these three:** a logistic regression (a weighted sum turned into a probability, easy to read), a random forest (many decision trees voting) and LightGBM (trees built one after another, each fixing the last one's mistakes, usually strongest on tables like this). All three get the same booking-time columns, so any difference comes from the model alone.

# %%
ZOO = {"Logistic": lambda: logit(), "Random forest": lambda: forest(), "LightGBM": lambda: lgbm()}
zt = {}
with stage("model zoo", 900):
    for n, mk in ZOO.items(): zt[n] = cv(mk)
alln = {**{k: v for k, v in bt.items() if k.startswith("Guess")}, **zt}
zs = pd.DataFrame({n: pd.Series({"AUC": t.auc.mean(), "AUC sd": t.auc.std(), "PR-AUC": t.pr_auc.mean(), "Brier": t.brier.mean(), "Log loss": t.logloss.mean()}) for n, t in alln.items()}).T.round(3); display(zs)
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4)); cols_ = ["C7", "C0", "C1", "C2"]
for a_, (c, t) in zip(ax, [("auc", "AUC (higher is better)"), ("pr_auc", "PR-AUC (higher)"), ("brier", "Brier (lower)"), ("logloss", "log loss (lower)")]):
    m_ = [alln[n][c].mean() for n in alln]; s_ = [alln[n][c].std() for n in alln]
    a_.bar(range(len(alln)), m_, yerr=s_, color=cols_, capsize=3); a_.set_xticks(range(len(alln)), ["blind", "logistic", "forest", "LightGBM"], rotation=20); a_.set_title(t)
    for i, v in enumerate(m_): a_.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "model_zoo", f"On the same five time-ordered folds, logistic scores AUC {ms(zt['Logistic'])}, random forest {ms(zt['Random forest'])} and LightGBM {ms(zt['LightGBM'])}. The best model is {zs.AUC.iloc[1:].idxmax()}; the gap between best and worst is {zs.AUC.iloc[1:].max()-zs.AUC.iloc[1:].min():.3f} AUC, against a fold-to-fold spread of up to {max(t.auc.std() for t in zt.values()):.3f}.", SEC)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
for n, c in zip(zt, ["C0", "C1", "C2"]): ax.plot(zt[n].fold, zt[n].auc, marker="o", color=c, label=n)
ax.plot(bt["Lead time alone (logistic)"].fold, bt["Lead time alone (logistic)"].auc, marker="s", color="C7", ls="--", label="lead time alone")
ax.set_ylabel("AUC on the test block"); ax.set_xlabel("test block (months)"); ax.legend(); ax.tick_params(axis="x", rotation=15); ax.set_title("each model on each future block")
w = zt["LightGBM"].auc; rep.fig(fig, "folds_over_time", f"LightGBM's AUC runs from {w.min():.3f} ({zt['LightGBM'].fold[w.idxmin()]}) to {w.max():.3f} ({zt['LightGBM'].fold[w.idxmax()]}) across the five future blocks. LightGBM beats the logistic model in {int((zt['LightGBM'].auc > zt['Logistic'].auc).sum())} of 5 blocks and the forest in {int((zt['LightGBM'].auc > zt['Random forest'].auc).sum())} of 5.", SEC)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6)); t_ = zt["LightGBM"]; xs = range(len(t_))
ax[0].bar(xs, t_.n_train, color="C0", label="training rows"); ax[0].bar(xs, t_.n_test, color="C1", label="test rows"); ax[0].set_xticks(xs, t_.fold, rotation=15, fontsize=8); ax[0].legend(); ax[0].set_title("how much data each fold has")
ax[1].bar(xs, 100 * t_.base_rate, color="C3"); ax[1].axhline(100 * y.mean(), color="k", ls="--", lw=1); ax[1].set_xticks(xs, t_.fold, rotation=15, fontsize=8); ax[1].set_ylabel("% cancelled in the test block"); ax[1].set_title("cancel rate of each test block")
rep.fig(fig, "fold_sizes_and_rates", f"Test blocks hold {t_.n_test.min():,} to {t_.n_test.max():,} bookings. Their cancel rate runs from {100*t_.base_rate.min():.0f}% to {100*t_.base_rate.max():.0f}% (overall {100*y.mean():.0f}%, dashed), so a model is asked to cope with a target that moves between blocks. That is the drift from part 1 showing up in the folds.", SEC)

# %% [markdown]
# ## 3. One change at a time
# **Why:** when I change three things and the score moves, I learn nothing about which one mattered. Each experiment below changes **one** thing from the base LightGBM and re-runs the same five folds. I compare fold by fold, so the "change" bars carry a spread too. A difference smaller than that spread is not evidence.

# %%
base_t = zt["LightGBM"]; EXP = {}
with stage("experiments", 1200):
    EXP["add late-info columns (parking, room change, ...)"] = cv(lambda: lgbm(), MAIN + LATE_NUM)
    EXP["train without duplicate rows"] = cv(lambda: lgbm(), train_ok=~dupe)
    EXP["drop deposit_type"] = cv(lambda: lgbm(), [c for c in MAIN if c != "deposit_type"])
    EXP["drop country"] = cv(lambda: lgbm(), [c for c in MAIN if c != "country_grp"])
    EXP["drop all date columns"] = cv(lambda: lgbm(), [c for c in MAIN if c not in ("arr_month", "arr_week", "arr_dow", "booked_month")])
    EXP["balance the classes"] = cv(lambda: lgbm(class_weight="balanced"))
    EXP["600 trees instead of 300"] = cv(lambda: lgbm(n_estimators=600))
    EXP["only the last 12 months of history"] = cv(lambda: lgbm(), window=12)
rows = []
for n, t in EXP.items():
    d = t.auc - base_t.auc; rows.append({"change": n, "AUC": t.auc.mean(), "change vs base": d.mean(), "sd of change": d.std(), "folds better": int((d > 0).sum()), "Brier": t.brier.mean(), "log loss": t.logloss.mean()})
ex = pd.DataFrame(rows).set_index("change"); display(ex.round(4))
LATE_K = 'add late-info columns (parking, room change, ...)'; OTH = ex.drop(LATE_K)['change vs base']
fig, ax = plt.subplots(figsize=(10, 4.2)); e_ = ex.iloc[::-1]
ax.barh(e_.index, e_["change vs base"], xerr=e_["sd of change"], color=["C3" if i.startswith("add late") else "C0" for i in e_.index], capsize=3); ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("change in AUC against the base LightGBM (bars = spread over the 5 folds)")
rep.fig(fig, "one_change", f"Adding the late-info columns moves AUC by {ex.loc[LATE_K,'change vs base']:+.3f}. Among the other changes the largest is '{OTH.abs().idxmax()}' at {OTH.loc[OTH.abs().idxmax()]:+.3f}; {int((OTH.abs() < ex.loc[OTH.index,'sd of change']).sum())} of the {len(OTH)} other changes are smaller than their own fold-to-fold spread. Dropping deposit_type changes AUC by {ex.loc['drop deposit_type','change vs base']:+.3f}, and training without duplicates by {ex.loc['train without duplicate rows','change vs base']:+.3f}.", SEC)

# %%
late = EXP["add late-info columns (parking, room change, ...)"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(base_t.fold, base_t.auc, marker="o", label="booking-time columns only"); ax[0].plot(late.fold, late.auc, marker="o", color="C3", label="plus late-info columns"); ax[0].legend(); ax[0].tick_params(axis="x", rotation=15); ax[0].set_ylabel("AUC"); ax[0].set_title("score per future block")
ax[1].bar(["booking time only", "plus late info"], [base_t.logloss.mean(), late.logloss.mean()], color=["C0", "C3"]); ax[1].set_ylabel("log loss (lower is better)"); ax[1].set_title("probabilities get sharper")
rep.fig(fig, "late_info_flatter", f"Giving the model parking, room change, booking changes and special requests lifts AUC from {base_t.auc.mean():.3f} to {late.auc.mean():.3f} and log loss from {base_t.logloss.mean():.3f} to {late.logloss.mean():.3f}. That is a flattering number: those columns are filled in after the booking, so a hotel scoring a new booking would not have them. The main model keeps them out.", SEC)
rep.result("CV AUC main LightGBM (booking-time only)", base_t.auc.mean()); rep.result("CV AUC with late-info columns (not usable)", late.auc.mean())

# %% [markdown]
# ## 4. Which groups of columns matter?
# **Why:** 29 columns is too many to read one by one, and many say the same thing (lead time and its log, for instance). I drop one **group** at a time and see how much the score falls. A big fall means that group carries signal nobody else covers.

# %%
GROUPS = {"lead time": ["lead_time", "log_lead"], "deposit, segment, channel, agent": ["deposit_type", "market_segment", "distribution_channel", "has_agent", "has_company"],
          "hotel and country": ["hotel", "country_grp"], "dates": ["arr_month", "arr_week", "arr_dow", "booked_month"], "price, room, meal": ["adr", "adr_zero", "reserved_room_type", "meal"],
          "stay and party size": ["nights", "weekend_nights", "week_nights", "adults", "children", "babies", "party"],
          "guest history and type": ["previous_cancellations", "previous_bookings_not_canceled", "is_repeated_guest", "customer_type", "days_in_waiting_list"]}
assert set(sum(GROUPS.values(), [])) == set(MAIN), set(MAIN) ^ set(sum(GROUPS.values(), []))
gt = {}
with stage("group ablation", 900):
    for g, cs in GROUPS.items(): gt[g] = cv(lambda: lgbm(), [c for c in MAIN if c not in cs])
gd = pd.DataFrame({g: pd.Series({"AUC without it": t.auc.mean(), "drop": base_t.auc.mean() - t.auc.mean(), "sd of drop": (base_t.auc - t.auc).std()}) for g, t in gt.items()}).T.sort_values("drop"); display(gd.round(4))
fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(gd.index, gd["drop"], xerr=gd["sd of drop"], color="C1", capsize=3); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("AUC lost when the group is removed (bars = spread over folds)")
rep.fig(fig, "group_ablation", f"Removing {gd.index[-1]} costs the most AUC ({gd['drop'].iloc[-1]:.3f}), followed by {gd.index[-2]} ({gd['drop'].iloc[-2]:.3f}). Removing {gd.index[0]} changes AUC by {-gd['drop'].iloc[0]:+.3f}. {int((gd['drop'] < gd['sd of drop']).sum())} of the {len(gd)} groups cost less than their own fold-to-fold spread, so the other columns cover for them.", SEC)

# %% [markdown]
# ## 5. A small tuning grid
# **Why small:** nine settings is enough to see whether the model is sensitive to them. A huge search on only five folds mostly finds luck. I vary the number of leaves per tree (tree size) and the learning rate (how big a step each new tree takes), with 300 trees each time.

# %%
grid = {}
with stage("tuning grid", 1500):
    for nl in [15, 31, 63]:
        for lr in [.03, .06, .1]: grid[(nl, lr)] = cv(lambda: lgbm(num_leaves=nl, learning_rate=lr))
gm = pd.Series({k: t.auc.mean() for k, t in grid.items()}).unstack(); gs = pd.Series({k: t.auc.std() for k, t in grid.items()}).unstack()
best = max(grid, key=lambda k: grid[k].auc.mean()); bt_ = grid[best]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
sns.heatmap(gm, annot=True, fmt=".4f", cmap="viridis", ax=ax[0], cbar=False); ax[0].set_title("mean CV AUC"); ax[0].set_xlabel("learning rate"); ax[0].set_ylabel("leaves per tree")
sns.heatmap(gs, annot=True, fmt=".4f", cmap="magma_r", ax=ax[1], cbar=False); ax[1].set_title("spread (sd) over folds"); ax[1].set_xlabel("learning rate"); ax[1].set_ylabel("")
rep.fig(fig, "tuning_grid", f"Across the nine settings mean AUC runs from {gm.values.min():.4f} to {gm.values.max():.4f}, a range of {gm.values.max()-gm.values.min():.4f}, while the fold-to-fold spread is about {gs.values.mean():.3f}. The best is {best[0]} leaves with learning rate {best[1]} at {bt_.auc.mean():.4f}. {'The setting matters less than the fold-to-fold spread.' if gm.values.max()-gm.values.min() < gs.values.mean() else 'The setting matters more than the fold-to-fold spread.'}", SEC)
rep.result("tuned LightGBM: leaves", best[0]); rep.result("tuned LightGBM: learning rate", best[1]); rep.result("CV AUC tuned LightGBM", bt_.auc.mean()); rep.result("CV AUC sd tuned LightGBM", bt_.auc.std())

# %%
fig, ax = plt.subplots(figsize=(9, 3.8)); w_ = .38; xs = np.arange(5)
ax.bar(xs - w_ / 2, base_t.auc, w_, label="default settings (31 leaves, 0.05)"); ax.bar(xs + w_ / 2, bt_.auc, w_, label=f"tuned ({best[0]} leaves, {best[1]})", color="C2")
ax.set_xticks(xs, base_t.fold, rotation=15, fontsize=8); ax.set_ylim(min(base_t.auc.min(), bt_.auc.min()) - .02, None); ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False); ax.set_ylabel("AUC")
d_ = bt_.auc - base_t.auc
rep.fig(fig, "tuned_vs_default", f"Tuned settings beat the defaults in {int((d_ > 0).sum())} of 5 folds, by {d_.mean():+.4f} on average (the spread of the difference is {d_.std():.4f}). That is a {'real but tiny' if d_.mean() > d_.std() else 'tiny, within-noise'} gain, which fits the flat grid above.", SEC)

# %% [markdown]
# ## 6. Learning curve: would more data help?
# **Why:** if the score is still climbing when I use all the training rows, more bookings would help. If it has flattened, the model is limited by the columns, and only better information helps. I use the last test block, train on growing random shares of the earlier months, and also show the score on the training rows to see overfitting.

# %%
tr, te, lab = list(month_folds(dev, 5))[-1]; rng = np.random.RandomState(SEED); lc = []
with stage("learning curve", 900):
    for frac in [.05, .1, .2, .4, .6, .8, 1.0]:
        sub = rng.choice(tr, int(len(tr) * frac), replace=False); m = lgbm(num_leaves=best[0], learning_rate=best[1]).fit(dev.iloc[sub][MAIN], y.iloc[sub])
        lc.append({"rows": len(sub), "train": roc_auc_score(y.iloc[sub], m.predict_proba(dev.iloc[sub][MAIN])[:, 1]), "test": roc_auc_score(y.iloc[te], m.predict_proba(dev.iloc[te][MAIN])[:, 1])})
lc = pd.DataFrame(lc); display(lc.round(4))
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(lc.rows, lc.train, marker="o", label="on the training rows"); ax.plot(lc.rows, lc.test, marker="o", color="C3", label=f"on the future block ({lab})"); ax.set_xscale("log"); ax.set_xlabel("training rows (log scale)"); ax.set_ylabel("AUC"); ax.legend()
rep.fig(fig, "learning_curve", f"With {lc.rows.iloc[0]:,} training rows the future-block AUC is {lc.test.iloc[0]:.3f}; with {lc.rows.iloc[-1]:,} it is {lc.test.iloc[-1]:.3f}. Going from {lc.rows.iloc[-3]:,} rows to all {lc.rows.iloc[-1]:,} changes it by {lc.test.iloc[-1]-lc.test.iloc[-3]:+.3f}. The training score is {lc.train.iloc[-1]:.3f}, a gap of {lc.train.iloc[-1]-lc.test.iloc[-1]:.3f} above the future score, which is how much the model memorises its training rows.", SEC)

# %%
wins = [3, 6, 9, 12, None]; wt = {}
with stage("training window", 900):
    for w in wins: wt[w] = cv(lambda: lgbm(num_leaves=best[0], learning_rate=best[1]), window=w)
wd = pd.DataFrame({("all history" if w is None else f"last {w} months"): pd.Series({"auc": t.auc.mean(), "sd": t.auc.std()}) for w, t in wt.items()}).T; display(wd.round(4))
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.errorbar(range(len(wd)), wd.auc, yerr=wd.sd, marker="o", capsize=4, color="C1"); ax.set_xticks(range(len(wd)), wd.index, rotation=15); ax.set_ylabel("mean CV AUC")
rep.fig(fig, "training_window", f"Training on only the last 3 months of history gives AUC {wd.auc.iloc[0]:.3f}, the last 12 months {wd.auc.iloc[3]:.3f} and everything {wd.auc.iloc[4]:.3f}. {('The 3-month window scores ' + format(wd.auc.iloc[0] - wd.auc.iloc[4], '+.3f') + ' against all history, which is ' + ('inside' if abs(wd.auc.iloc[0] - wd.auc.iloc[4]) < wd.sd.iloc[4] else 'beyond') + ' the fold-to-fold spread of ' + format(wd.sd.iloc[4], '.3f') + (', so there is no clear winner and I keep all the history. A small hint that recent data matters, which fits the drift in part 1.' if abs(wd.auc.iloc[0] - wd.auc.iloc[4]) < wd.sd.iloc[4] else ', so a recent window does better, which points to drift.'))}", SEC)

# %% [markdown]
# ## 7. Where do the out-of-fold predictions go wrong?
# **Why:** I keep the predictions made on each test block (the model never saw those rows) and slice them. This is a cheap look at whether duplicates and the two hotels behave differently, before the exam.

# %%
with stage("oof", 600): tuned, oof = cv(lambda: lgbm(num_leaves=best[0], learning_rate=best[1]), keep_pred=True)
o = dev.loc[oof.index].assign(p=oof); ot = twin[oof.index.values]
def au(g): return roc_auc_score(g.is_canceled, g.p) if g.is_canceled.nunique() > 1 else np.nan
sl = {"all rows": au(o), "rows with an identical twin": au(o[ot]), "rows without a twin": au(o[~ot]), "City Hotel": au(o[o.hotel == "City Hotel"]), "Resort Hotel": au(o[o.hotel == "Resort Hotel"])}
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(list(sl)[::-1], list(sl.values())[::-1], color="C0"); ax.set_xlim(.5, 1); ax.set_xlabel("AUC on out-of-fold predictions")
for i, v in enumerate(list(sl.values())[::-1]): ax.text(v, i, f" {v:.3f}", va="center")
rep.fig(fig, "oof_slices", f"On out-of-fold rows AUC is {sl['all rows']:.3f} overall, {sl['rows with an identical twin']:.3f} for rows with an identical twin ({100*ot.mean():.0f}% of them) and {sl['rows without a twin']:.3f} for the rest. By hotel it is {sl['City Hotel']:.3f} for the City Hotel and {sl['Resort Hotel']:.3f} for the Resort. A twin of a test row can also sit in the training rows, which would let the model look better than it is, so I report the exam both with and without duplicates in part 3.", SEC)

# %% [markdown]
# ## 8. What I take to part 3
# %%
best_name = zs.AUC.iloc[1:].idxmax()
rep.result("CV AUC by model: " + best_name, zs.AUC.loc[best_name]); rep.result("chosen model", "LightGBM, booking-time columns, tuned")
print(f"CV AUC: logistic {zt['Logistic'].auc.mean():.3f}, forest {zt['Random forest'].auc.mean():.3f}, LightGBM {zt['LightGBM'].auc.mean():.3f}, tuned LightGBM {bt_.auc.mean():.3f} (sd {bt_.auc.std():.3f})")
print("figures so far:", rep.count())

# %% [markdown]
# **Decisions for part 3 (written before the exam is opened):**
# 1. The final model is LightGBM on booking-time columns with the tuned setting above. It was picked on CV only.
# 2. Late-info columns stay out. The experiment shows how much they would flatter the score.
# 3. Duplicates stay in the data. I report the score both ways on the exam in part 3.
# 4. The exam is opened once. After that, nothing is changed.
