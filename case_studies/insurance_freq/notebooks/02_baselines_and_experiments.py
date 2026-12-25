# %% [markdown]
# # Insurance claims, part 2: baselines, a fair test, and what the common shortcuts cost
#
# **The job.** Build the simplest rule, then a plain Poisson model, then a boosted-tree model, test them fairly on the development part, and pick settings. The twist of this study sits in section 4: **five common shortcuts for handling insured time**, each run through the same pipeline, so the cost of each shows up in numbers.
#
# **Speed.** To keep this notebook short I run the many small experiments on a **15% sample** of the development part (sampled by whole groups of identical rows) with 3 folds. The sample is smaller than the full file, so differences between close models are noisy here; notebook 3 refits the chosen settings on the whole development part and scores the sealed exam.
#
# Plain-word glossary: **Poisson deviance** = the score for count predictions (smaller is better). **Skill** = how much smaller the deviance is than the constant-rate rule, in percent. **Gini** = how well the ranking puts high-claim policies at the top. **Calibration** = does the predicted number of claims match the actual number in each group? **Fold** = one third of the data held back while the models learn from the other two thirds.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, rate_ci, Results
from data import load_raw, prepare, split, folds, FEATS, NUM, CAT
from models import GLM, GBM, gbm_matrix, dev_rows, mean_dev, gini, lorenz, calib, binned
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
t0 = time.time()
dev, exam = split(prepare(load_raw()))
rs = np.random.RandomState(11)
us = dev.sig.unique(); keep = set(rs.choice(us, int(len(us) * .15), replace=False))
sub = dev[dev.sig.isin(keep)].reset_index(drop=True)
sub["fold"] = folds(sub, 3)
Y, E = sub.ClaimNb.values.astype(float), sub.Exposure.values
print("smoke run" if SMOKE else "full run", "| development", len(dev), "| sample used here", len(sub), "| claims in sample", int(Y.sum()))
R["sample rows for experiments"] = len(sub); R["sample claims"] = int(Y.sum())

def oof_mu(fitpred, k=3):
    """Out-of-fold expected claim counts: each row is predicted by a model that never saw it (or its identical twins)."""
    mu = np.zeros(len(sub))
    for f in range(k):
        te = (sub.fold == f).values
        mu[te] = fitpred(sub[~te], sub[te])
    return mu

def const_mu(tr, te):
    return np.full(len(te), tr.ClaimNb.sum() / tr.Exposure.sum()) * te.Exposure.values

def score(mu, mask=None):
    m = np.ones(len(sub), bool) if mask is None else mask
    return mean_dev(Y[m], mu[m])

def skill(mu, base, mask=None):
    return 100 * (1 - score(mu, mask) / score(base, mask))

mu_const = oof_mu(const_mu)
FOLDS = [(sub.fold == f).values for f in range(3)]

# %% [markdown]
# ## 1. The yardsticks, and why accuracy is useless here
# **Why:** about 95 policies in 100 have no claim. A rule that says "nobody will ever claim" is right 95% of the time and prices nothing. So I score with the Poisson deviance (it rewards good predicted numbers of claims) and the Gini ranking score.

# %%
acc0 = (Y == 0).mean()
def bm_tier(tr, te):
    b = pd.cut(tr.BonusMalus, [49, 50, 55, 60, 70, 80, 100, 130, 231]); m = tr.groupby(b, observed=True).apply(lambda g: g.ClaimNb.sum() / g.Exposure.sum())
    return pd.cut(te.BonusMalus, [49, 50, 55, 60, 70, 80, 100, 130, 231]).map(m).astype(float).fillna(m.mean()).values * te.Exposure.values
mu_bm = oof_mu(bm_tier)
none = np.full(len(sub), 1e-6)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(["says 'nobody claims'", "constant rate"], [100 * acc0, 100 * acc0], color=[RED, GREY]); ax[0].set_ylabel("rows called right (%)"); ax[0].set_ylim(80, 100)
ax[0].set_title("accuracy cannot tell them apart")
ax[1].bar(["says 'nobody claims'", "constant rate", "bonus-malus tiers"], [mean_dev(Y, none), score(mu_const), score(mu_bm)], color=[RED, GREY, BLUE]); ax[1].set_ylabel("Poisson deviance (smaller is better)"); ax[1].set_yscale("log")
ax[1].set_title("deviance does")
R["accuracy of 'nobody claims'"] = 100 * acc0
rep.fig(fig, "why_not_accuracy", f"'Nobody claims' is right on {100*acc0:.1f}% of rows, the same as the constant rate. The deviance scores differ hugely ({mean_dev(Y, none):.1f} against {score(mu_const):.3f}), so it is the yardstick that can tell a useful price from a useless one.", "1. Yardsticks and baselines")

# %% [markdown]
# ## 2. How I split, and what happens if I split carelessly
# **Why:** notebook 0 found that many rows repeat another row's features (probably the same car renewed). If twins land on both sides of a split, the model has seen the answer and the score looks better than it should. I test that by splitting the same sample two ways with the same model.

# %%
def leak_test(iters=200, leaves=63, min_leaf=20):
    rs2 = np.random.RandomState(5)
    res = {}
    for name in ("careful (identical rows kept together)", "careless (random rows)"):
        if name.startswith("careful"): te = (sub.fold == 0).values
        else: te = rs2.rand(len(sub)) < 1 / 3
        tr = sub[~te]; tt = sub[te]
        m = GBM(iters=iters, leaves=leaves, min_leaf=min_leaf).fit(tr)
        mu = m.rate(tt) * tt.Exposure.values; base = const_mu(tr, tt)
        res[name] = 100 * (1 - mean_dev(tt.ClaimNb, mu) / mean_dev(tt.ClaimNb, base))
    return res
lk = leak_test()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(["careful", "careless"], list(lk.values()), color=[GREEN, RED]); ax.set_ylabel("deviance skill over the constant rate (%)")
for i, v in enumerate(lk.values()): ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom")
c_, l_ = list(lk.values())
R["skill with careful split %"] = c_; R["skill with careless split %"] = l_; R["inflation from careless split (points)"] = l_ - c_
rep.fig(fig, "careless_split_inflation", f"The same flexible boosted model scores {c_:.2f}% skill when identical rows stay together and {l_:.2f}% when rows are split at random ({l_ - c_:+.2f} points). {'The careless split flatters the model.' if l_ > c_ else 'In this sample the careless split does not flatter the model.'}", "1. Yardsticks and baselines")
verdict("Splitting repeated rows across train and test makes the model look better than it is.", bool(l_ > c_), f"Skill {c_:.2f}% (careful) against {l_:.2f}% (careless).")

# %%
fr = pd.DataFrame({"fold": range(3), "rows": [m.sum() for m in FOLDS], "freq": [Y[m].sum() / E[m].sum() for m in FOLDS]})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].bar(fr.fold.astype(str), fr.rows, color=BLUE); ax[0].set_ylabel("rows"); ax[0].set_xlabel("fold")
ax[1].bar(fr.fold.astype(str), fr.freq, color=BLUE); ax[1].set_ylabel("claims per insured year"); ax[1].set_xlabel("fold"); ax[1].set_ylim(fr.freq.min() * .9, fr.freq.max() * 1.1)
rep.fig(fig, "fold_sizes", f"Three folds of {fr.rows.min():,} to {fr.rows.max():,} rows; claim frequency per fold runs from {fr.freq.min():.4f} to {fr.freq.max():.4f}. Folds are balanced enough that fold-to-fold differences mostly show noise.", "1. Yardsticks and baselines")

# %% [markdown]
# ## 3. Baselines and the two real models
# **Why:** a fancy model only earns its place if it beats a rule anyone could write. The ladder: constant rate, one-column rule (bonus-malus tiers), Poisson model with bins, boosted trees.

# %%
def glm_fp(tr, te, **kw): return GLM(**kw).fit(tr).rate(te) * te.Exposure.values
def gbm_fp(tr, te, **kw): return GBM(**kw).fit(tr).rate(te) * te.Exposure.values
mu_glm = oof_mu(glm_fp); mu_gbm = oof_mu(lambda tr, te: gbm_fp(tr, te, iters=100))
models = {"constant rate": mu_const, "bonus-malus tiers": mu_bm, "Poisson model with bins": mu_glm, "boosted trees": mu_gbm}
tab = pd.DataFrame({k: {"deviance": score(v), "skill %": skill(v, mu_const), "gini": gini(Y, v / E, E), "total predicted / actual": v.sum() / Y.sum()} for k, v in models.items()}).T
for k, row in tab.iterrows():
    R[f"cv skill % {k}"] = float(row["skill %"]); R[f"cv gini {k}"] = float(row["gini"])
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, col, lab in zip(ax, ["skill %", "gini", "total predicted / actual"], ["deviance skill over constant (%)", "Gini", "total predicted claims / actual claims"]):
    a.barh(tab.index, tab[col], color=[GREY, GOLD, BLUE, GREEN]); a.set_xlabel(lab)
    for i, v in enumerate(tab[col]): a.text(v, i, f" {v:.3f}", va="center", fontsize=8)
ax[1].set_yticks([]); ax[2].set_yticks([]); ax[2].set_xlim(.9, 1.1); ax[2].axvline(1, color="k", lw=.8)
rep.fig(fig, "baseline_ladder", f"Skill over the constant rate: bonus-malus tiers {tab.loc['bonus-malus tiers','skill %']:.2f}%, Poisson model {tab.loc['Poisson model with bins','skill %']:.2f}%, boosted trees {tab.loc['boosted trees','skill %']:.2f}%. Gini goes {tab.loc['constant rate','gini']:.3f}, {tab.loc['bonus-malus tiers','gini']:.3f}, {tab.loc['Poisson model with bins','gini']:.3f}, {tab.loc['boosted trees','gini']:.3f}.", "1. Yardsticks and baselines")

# %%
fig, ax = plt.subplots(figsize=(6.5, 6))
for k, c in zip(models, [GREY, GOLD, BLUE, GREEN]):
    cx, cy = lorenz(Y, models[k] / E, E); ax.plot(cx, cy, color=c, label=f"{k} (Gini {gini(Y, models[k] / E, E):.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.set_xlabel("share of insured years, lowest predicted risk first"); ax.set_ylabel("share of claims"); ax.legend(fontsize=8)
rep.fig(fig, "lorenz_curves", f"Out-of-fold Lorenz curves. The further a curve bends under the diagonal, the more claims sit in the riskiest policies. The safest half of insured years (by the boosted model) holds {float(np.interp(.5, *lorenz(Y, mu_gbm / E, E))):.0%} of claims.", "1. Yardsticks and baselines")
fold_sk = np.array([[skill(models[k], mu_const, m) for m in FOLDS] for k in list(models)[1:]])
fig, ax = plt.subplots(figsize=(8, 4)); w = .25
for i, (k, c) in enumerate(zip(list(models)[1:], [GOLD, BLUE, GREEN])): ax.bar(np.arange(3) + (i - 1) * w, fold_sk[i], w, color=c, label=k)
ax.set_xticks(range(3)); ax.set_xticklabels([f"fold {f}" for f in range(3)]); ax.set_ylabel("skill over constant (%)"); ax.legend(fontsize=8)
gap = fold_sk[2] - fold_sk[1]
R["fold gap boosted minus Poisson (points)"] = float(gap.mean())
rep.fig(fig, "skill_by_fold", f"Skill by fold. The boosted model beats the Poisson model by {gap.min():+.2f} to {gap.max():+.2f} points depending on the fold (average {gap.mean():+.2f}); that is a gap of the same size as the fold-to-fold wobble, so this small sample cannot separate them.", "1. Yardsticks and baselines")

# %% [markdown]
# ## 4. The five shortcuts with insured time
# **Why:** exposure is how long each policy was at risk. The textbook treatment says: expected claims = rate x exposure, so a half-year policy expects half the claims. Public notebooks often skip that, and notebook 1 already hinted that the textbook assumption may not hold in this file (very short policies had a much higher rate per year). Each shortcut below is run with the same boosted model, same folds, same score, and the only change is how exposure is handled. All scores are in claims per policy (expected count against actual count), so they are comparable.
#
# - **S0 textbook:** learn the rate per insured year (rows weighted by exposure), multiply by exposure. This is the standard choice in actuarial work.
# - **S1 ignore exposure:** predict the claim count as if every row were one year.
# - **S2 drop short policies:** train only on policies insured the whole year, then scale by exposure.
# - **S3 claim yes or no:** a classifier for "any claim", whose probability stands in for the count.
# - **S4 rate with plain squared error:** predict claims per year but give every row the same weight.
# - **S5 exposure as a plain column:** feed exposure in as one more feature, no scaling. A warning: at quote time nobody knows how long the customer will stay, so a real price cannot use this column. It is here to show what the score would look like if it could.

# %%
KW = dict(learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=200, max_iter=100, l2_regularization=1., early_stopping=False, random_state=0)
cat_mask = [c in CAT for c in FEATS]
def s0(tr, te): return GBM(iters=100).fit(tr).rate(te) * te.Exposure.values
def s1(tr, te): return HistGradientBoostingRegressor(loss="poisson", categorical_features=cat_mask, **KW).fit(gbm_matrix(tr), tr.ClaimNb).predict(gbm_matrix(te))
def s2(tr, te): return GBM(iters=100).fit(tr[tr.Exposure >= .99]).rate(te) * te.Exposure.values
def s3(tr, te): return HistGradientBoostingClassifier(categorical_features=cat_mask, **KW).fit(gbm_matrix(tr), tr.ClaimNb > 0).predict_proba(gbm_matrix(te))[:, 1]
def s4(tr, te): return np.maximum(HistGradientBoostingRegressor(loss="squared_error", categorical_features=cat_mask, **KW).fit(gbm_matrix(tr), tr.ClaimNb / tr.Exposure).predict(gbm_matrix(te)), 1e-6) * te.Exposure.values
def s5(tr, te): return HistGradientBoostingRegressor(loss="poisson", categorical_features=cat_mask + [False], **KW).fit(gbm_matrix(tr).assign(Exposure=tr.Exposure.values), tr.ClaimNb).predict(gbm_matrix(te).assign(Exposure=te.Exposure.values))
SC = {"S0 textbook": s0, "S1 ignore exposure": s1, "S2 drop short policies": s2, "S3 claim yes or no": s3, "S4 rate, plain squared error": s4, "S5 exposure as a column": s5}
t1 = time.time(); mus = {k: np.maximum(oof_mu(f), 1e-9) for k, f in SC.items()}; print("shortcuts took", round(time.time() - t1), "s")
st = pd.DataFrame({k: {"deviance": score(v), "skill %": skill(v, mu_const), "gini": gini(Y, v / E, E), "bias": v.sum() / Y.sum(), "skill sd": np.std([skill(v, mu_const, m) for m in FOLDS])} for k, v in mus.items()}).T
for k, row in st.iterrows():
    R[f"shortcut skill % {k}"] = float(row["skill %"]); R[f"shortcut gini {k}"] = float(row["gini"]); R[f"shortcut bias {k}"] = float(row["bias"])

# %%
fig, ax = plt.subplots(figsize=(9, 4.2)); cols = [GREEN] + [RED] * 5
ax.barh(st.index[::-1], st["skill %"][::-1], xerr=st["skill sd"][::-1], color=cols[::-1], capsize=3); ax.set_xlabel("deviance skill over the constant rate (%), bar = spread over folds")
for i, v in enumerate(st["skill %"][::-1]): ax.text(max(v, 0), i, f" {v:.2f}", va="center", fontsize=8)
worst = st["skill %"].idxmin(); best_s = st["skill %"].idxmax()
R["best exposure treatment"] = best_s; R["worst exposure treatment"] = worst
rep.fig(fig, "shortcut_skill", f"Same boosted model, same folds, only the handling of exposure changes. Best: {best_s} ({st.loc[best_s,'skill %']:.2f}%). Worst: {worst} ({st.loc[worst,'skill %']:.2f}%). The textbook treatment S0 scores {st.loc['S0 textbook','skill %']:.2f}% with a fold spread of {st.loc['S0 textbook','skill sd']:.2f} points.", "2. The cost of exposure shortcuts")
fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(st.index[::-1], st.bias[::-1], color=cols[::-1]); ax.axvline(1, color="k", lw=.8); ax.set_xlabel("total predicted claims / total actual claims (1 = right on average)"); ax.set_xlim(min(.8, st.bias.min() - .02), max(1.2, st.bias.max() + .02))
for i, v in enumerate(st.bias[::-1]): ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
rep.fig(fig, "shortcut_bias", f"Total predicted claims against actual claims: S1 {st.loc['S1 ignore exposure','bias']:.3f}, S3 {st.loc['S3 claim yes or no','bias']:.3f}, S4 {st.loc['S4 rate, plain squared error','bias']:.3f}, S5 {st.loc['S5 exposure as a column','bias']:.3f}, S2 {st.loc['S2 drop short policies','bias']:.3f}, S0 {st.loc['S0 textbook','bias']:.3f}. A price built on a biased total is wrong for everyone at once.", "2. The cost of exposure shortcuts")
fig, ax = plt.subplots(figsize=(6.5, 6))
for (k, v), c in zip(mus.items(), [GREEN, RED, GOLD, BLUE, GREY, "#8f5a8f"]):
    cx, cy = lorenz(Y, v / E, E); ax.plot(cx, cy, color=c, label=f"{k} ({gini(Y, v / E, E):.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.legend(fontsize=7); ax.set_xlabel("share of insured years, lowest predicted risk first"); ax.set_ylabel("share of claims")
rep.fig(fig, "shortcut_lorenz", f"Ranking quality by shortcut (Gini in the legend): from {st.gini.min():.3f} ({st.gini.idxmin()}) to {st.gini.max():.3f} ({st.gini.idxmax()}). Ranking is hurt less than the claim totals, which is why a Gini-only check hides some of these mistakes.", "2. The cost of exposure shortcuts")

# %%
eb = pd.cut(sub.Exposure, [0, .1, .25, .5, .99, 1.0]); lab = [f"{i.left:g}-{i.right:g}" for i in eb.cat.categories]
fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(len(lab))
actual = sub.groupby(eb, observed=True).apply(lambda g: g.ClaimNb.sum() / g.Exposure.sum()).values
ax.plot(x, actual, "k-o", lw=2, label="actual")
for (k, v), c in zip(mus.items(), [GREEN, RED, GOLD, BLUE, GREY, "#8f5a8f"]):
    p = pd.Series(v).groupby(eb.values, observed=True).sum().values / sub.groupby(eb, observed=True).Exposure.sum().values; ax.plot(x, p, "--o", color=c, label=k, ms=4)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("exposure band (years)"); ax.set_ylabel("predicted claims per insured year"); ax.legend(fontsize=7)
gapb = {}
for k, v in mus.items():
    p_ = pd.Series(v).groupby(eb.values, observed=True).sum().values / sub.groupby(eb, observed=True).Exposure.sum().values; gapb[k] = float(np.abs(p_ - actual).mean())
closest = min(gapb, key=gapb.get); R["closest treatment to actual rate by exposure band"] = closest; R["average gap by exposure band S0"] = gapb["S0 textbook"]
rep.fig(fig, "shortcut_by_exposure_band", f"Predicted claims per insured year for each exposure band, against the actual rate (black line, {actual[0]:.2f} in the shortest band and {actual[-1]:.2f} in the longest). Average gap across bands: S0 {gapb['S0 textbook']:.3f}, S1 {gapb['S1 ignore exposure']:.3f}, S5 {gapb['S5 exposure as a column']:.3f}. Closest to the black line: {closest}. The textbook treatment predicts a nearly flat rate by exposure, so it misses the high rate of short policies.", "2. The cost of exposure shortcuts")
pick = ("S1 ignore exposure", "S0 textbook")
short = (sub.Exposure < .25).values
ss = {k: skill(v, mu_const, short) for k, v in mus.items()}
full = (sub.Exposure >= .99).values; sf = {k: skill(v, mu_const, full) for k, v in mus.items()}
R["S0 skill on policies under 0.25 years %"] = float(ss["S0 textbook"]); R["S0 skill on full-year policies %"] = float(sf["S0 textbook"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
ax[0].barh(list(ss)[::-1], list(ss.values())[::-1], color=cols[::-1]); ax[0].set_xlabel("skill over constant (%), policies under 0.25 years")
ax[1].barh(list(sf)[::-1], list(sf.values())[::-1], color=cols[::-1]); ax[1].set_xlabel("skill over constant (%), full-year policies")
rep.fig(fig, "shortcut_short_policies", f"Left: policies insured less than a quarter year ({short.mean():.0%} of rows), skill S0 {ss['S0 textbook']:.2f}%, S1 {ss['S1 ignore exposure']:.2f}%, S5 {ss['S5 exposure as a column']:.2f}%. Right: policies insured the whole year ({full.mean():.0%} of rows), S0 {sf['S0 textbook']:.2f}%, S1 {sf['S1 ignore exposure']:.2f}%, S5 {sf['S5 exposure as a column']:.2f}%. Where the shortcuts differ from the textbook, they differ mostly on the short policies.", "2. The cost of exposure shortcuts")
verdict("The textbook treatment of exposure (S0) beats every shortcut.", bool(st["skill %"].idxmax() == "S0 textbook"), f"The best score is {best_s} at {st.loc[best_s,'skill %']:.2f}%; S0 is at {st.loc['S0 textbook','skill %']:.2f}%. {'' if best_s == 'S0 textbook' else 'Shortcuts that let the count differ from rate x exposure score higher, because short policies claim more per year than the textbook assumes. S5 cannot be used for pricing, since exposure is unknown at quote time.'}")

# %% [markdown]
# ## 5. Tuning on the sample
# **Why:** one train and one validation block (two folds against one) is enough to pick between a few settings and keeps the notebook fast. I choose settings by the validation deviance, and I look at how big the whole grid's spread is against the fold-to-fold noise before believing that any cell is special.

# %%
trm = (sub.fold != 0).values; tr_, va_ = sub[trm], sub[~trm]
def val_dev(model, d_=va_): return mean_dev(d_.ClaimNb, model.rate(d_) * d_.Exposure.values)
base_dev = mean_dev(va_.ClaimNb, const_mu(tr_, va_))
leaves_g, iters_g = [8, 16, 31, 63], [50, 100, 200]
grid = pd.DataFrame(index=leaves_g, columns=iters_g, dtype=float)
t2 = time.time()
for lv in leaves_g:
    for it in iters_g: grid.loc[lv, it] = 100 * (1 - val_dev(GBM(leaves=lv, iters=it, min_leaf=200).fit(tr_)) / base_dev)
print("grid took", round(time.time() - t2), "s")
bl, bi = np.unravel_index(np.nanargmax(grid.values), grid.shape); best_lv, best_it = leaves_g[bl], iters_g[bi]
fig, ax = plt.subplots(figsize=(6.5, 4)); im = ax.imshow(grid.values.astype(float), cmap="Greens", aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(iters_g); ax.set_yticks(range(4)); ax.set_yticklabels(leaves_g); ax.set_xlabel("boosting rounds"); ax.set_ylabel("leaves per tree"); fig.colorbar(im, ax=ax, label="validation skill (%)")
for i in range(4):
    for j in range(3): ax.text(j, i, f"{grid.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
span = np.nanmax(grid.values) - np.nanmin(grid.values); R["boosted tuning: best leaves"] = best_lv; R["boosted tuning: best rounds"] = best_it; R["boosted tuning: grid span (points)"] = float(span)
rep.fig(fig, "boosted_grid", f"Best cell: {best_lv} leaves and {best_it} rounds at {np.nanmax(grid.values):.2f}% skill; the worst cell is {np.nanmin(grid.values):.2f}%. The whole grid spans {span:.2f} points against a fold-to-fold spread of about {fold_sk[2].std():.2f}, so {'the choice matters' if span > 2 * max(fold_sk[2].std(), .01) else 'many cells are close to a tie'}.", "3. Tuning and experiments")
alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
ga = [100 * (1 - val_dev(GLM(alpha=a).fit(tr_)) / base_dev) for a in alphas]; best_a = alphas[int(np.argmax(ga))]
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.semilogx(alphas, ga, "o-", color=BLUE); ax.set_xlabel("penalty strength (alpha)"); ax.set_ylabel("validation skill (%)")
R["Poisson model: best alpha"] = best_a
rep.fig(fig, "glm_penalty_curve", f"The Poisson model scores between {min(ga):.2f}% and {max(ga):.2f}% across five penalty strengths; the best is alpha {best_a:g}. The penalty shrinks coefficients of thin bins toward zero.", "3. Tuning and experiments")

# %% [markdown]
# ## 6. Experiments: does a change earn its place?
# **Why:** every extra term or constraint costs simplicity. I keep a change only if validation skill goes up by more than the noise.

# %%
exps = {"Poisson model with bins (base)": lambda: GLM(alpha=best_a),
        "+ age x bonus-malus term": lambda: GLM(alpha=best_a, pairs=[("DrivAge", "BonusMalus")]),
        "+ car age x fuel term": lambda: GLM(alpha=best_a, pairs=[("VehAge", "VehGas")]),
        "+ both terms": lambda: GLM(alpha=best_a, pairs=[("DrivAge", "BonusMalus"), ("VehAge", "VehGas")]),
        "without Area (copy of Density)": lambda: GLM(alpha=best_a, cols=[c for c in FEATS if c != "Area"]),
        "boosted trees (tuned)": lambda: GBM(leaves=best_lv, iters=best_it, min_leaf=200),
        "boosted trees, bonus-malus forced upward": lambda: GBM(leaves=best_lv, iters=best_it, min_leaf=200, mono={"BonusMalus": 1}),
        "boosted trees, small leaves (overfit test)": lambda: GBM(leaves=63, iters=200, min_leaf=20)}
ex = {k: 100 * (1 - val_dev(f().fit(tr_)) / base_dev) for k, f in exps.items()}
for k, v in ex.items(): R[f"experiment skill % {k}"] = float(v)
base_k = "Poisson model with bins (base)"
fig, ax = plt.subplots(figsize=(9, 4.2)); names = list(ex); vals = [ex[k] for k in names]
ax.barh(names[::-1], vals[::-1], color=[GREEN if "boosted" in k else BLUE for k in names[::-1]]); ax.axvline(ex[base_k], color="k", lw=.8, ls="--"); ax.set_xlabel("validation skill over constant (%)"); ax.set_xlim(min(vals) - .3, max(vals) + .3)
for i, v in enumerate(vals[::-1]): ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
best_e = max(ex, key=ex.get)
rep.fig(fig, "experiments", f"Validation skill: base Poisson {ex[base_k]:.2f}%, with both interaction terms {ex['+ both terms']:.2f}%, tuned boosted trees {ex['boosted trees (tuned)']:.2f}%, forcing bonus-malus upward {ex['boosted trees, bonus-malus forced upward']:.2f}%. Best of all: {best_e} ({ex[best_e]:.2f}%).", "3. Tuning and experiments")
gain_pairs = ex["+ both terms"] - ex[base_k]
verdict("Adding two interaction terms to the Poisson model closes the gap to boosted trees.", bool(ex["+ both terms"] >= ex["boosted trees (tuned)"] - .05), f"Base {ex[base_k]:.2f}%, with terms {ex['+ both terms']:.2f}%, boosted {ex['boosted trees (tuned)']:.2f}%.")

# %%
abl = {}
base_glm = ex[base_k]
for c in FEATS:
    abl[c] = base_glm - 100 * (1 - val_dev(GLM(alpha=best_a, cols=[x for x in FEATS if x != c]).fit(tr_)) / base_dev)
sa = pd.Series(abl).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh(sa.index, sa.values, color=[RED if v > 0.05 else GREY for v in sa.values]); ax.set_xlabel("skill lost when the column is removed (points)"); ax.axvline(0, color="k", lw=.8)
for c, v in sa.items(): R[f"skill lost without {c} (points)"] = float(v)
rep.fig(fig, "column_ablation", f"Dropping {sa.index[-1]} costs {sa.iloc[-1]:.2f} points of skill, {sa.index[-2]} {sa.iloc[-2]:.2f}, {sa.index[-3]} {sa.iloc[-3]:.2f}. Dropping {sa.index[0]} costs {sa.iloc[0]:.2f} (a negative number means the model does a bit better without it on this sample).", "3. Tuning and experiments")

# %%
sizes = [.1, .25, .5, 1.0]; lc = []
for s in sizes:
    t_ = tr_.sample(frac=s, random_state=1) if s < 1 else tr_
    lc.append((len(t_), 100 * (1 - val_dev(GLM(alpha=best_a).fit(t_)) / mean_dev(va_.ClaimNb, const_mu(t_, va_))), 100 * (1 - val_dev(GBM(leaves=best_lv, iters=best_it, min_leaf=200).fit(t_)) / mean_dev(va_.ClaimNb, const_mu(t_, va_)))))
lc = pd.DataFrame(lc, columns=["n", "glm", "gbm"])
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.plot(lc.n, lc.glm, "o-", color=BLUE, label="Poisson model"); ax.plot(lc.n, lc.gbm, "o-", color=GREEN, label="boosted trees"); ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("validation skill (%)"); ax.legend()
R["learning curve: boosted minus Poisson at largest size (points)"] = float(lc.gbm.iloc[-1] - lc.glm.iloc[-1])
rep.fig(fig, "learning_curve", f"With {lc.n.iloc[0]:,} training rows the boosted model gains {lc.gbm.iloc[0]:.2f}% and the Poisson model {lc.glm.iloc[0]:.2f}%; with {lc.n.iloc[-1]:,} rows {lc.gbm.iloc[-1]:.2f}% and {lc.glm.iloc[-1]:.2f}%. {'Both curves still rise at the end, so the full development part should help.' if lc.gbm.iloc[-1] > lc.gbm.iloc[-2] and lc.glm.iloc[-1] >= lc.glm.iloc[-2] else 'The curves have flattened.'}", "3. Tuning and experiments")

# %% [markdown]
# ## 7. Where the models are wrong
# **Why:** a good overall score can hide a group the model prices badly. I split the validation block by decile of predicted risk and by driver age.

# %%
mg = GLM(alpha=best_a, pairs=[("DrivAge", "BonusMalus"), ("VehAge", "VehGas")]).fit(tr_); mb = GBM(leaves=best_lv, iters=best_it, min_leaf=200).fit(tr_)
rg_, rb_ = mg.rate(va_), mb.rate(va_); yv, ev = va_.ClaimNb.values.astype(float), va_.Exposure.values
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, r_, nm, c in zip(ax, (rg_, rb_), ("Poisson model", "boosted trees"), (BLUE, GREEN)):
    cb = calib(yv, r_, ev); a.errorbar(cb.pred, cb.actual, yerr=[cb.actual - cb.lo, cb.hi - cb.actual], fmt="o", color=c, capsize=3); m_ = max(cb.pred.max(), cb.actual.max()) * 1.05; a.plot([0, m_], [0, m_], "k:"); a.set_xlabel("predicted claims per year"); a.set_ylabel("actual claims per year"); a.set_title(nm)
cbg, cbb = calib(yv, rg_, ev), calib(yv, rb_, ev)
R["worst calibration gap Poisson (relative)"] = float(((cbg.actual - cbg.pred) / cbg.pred).abs().max()); R["worst calibration gap boosted (relative)"] = float(((cbb.actual - cbb.pred) / cbb.pred).abs().max())
rep.fig(fig, "calibration_deciles", f"Ten groups of equal insured years, ranked by predicted risk. The riskiest group is predicted at {cbg.pred.iloc[-1]:.3f} (Poisson) and {cbb.pred.iloc[-1]:.3f} (boosted) and actually runs at {cbg.actual.iloc[-1]:.3f} and {cbb.actual.iloc[-1]:.3f}. Bars are 95% ranges; wide ones come from few claims.", "4. Where the models are wrong")
ab = pd.cut(va_.DrivAge, [17, 24, 34, 44, 54, 64, 101], labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"])
rows = []
for lab_ in ab.cat.categories:
    m = (ab == lab_).values; rows.append((lab_, yv[m].sum() / ev[m].sum(), (rg_[m] * ev[m]).sum() / ev[m].sum(), (rb_[m] * ev[m]).sum() / ev[m].sum()))
ag = pd.DataFrame(rows, columns=["age", "actual", "glm", "gbm"]); x = np.arange(len(ag))
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(x, ag.actual, "k-o", lw=2, label="actual"); ax.plot(x, ag.glm, "--s", color=BLUE, label="Poisson model"); ax.plot(x, ag.gbm, "--^", color=GREEN, label="boosted trees"); ax.set_xticks(x); ax.set_xticklabels(ag.age); ax.set_xlabel("driver age"); ax.set_ylabel("claims per insured year"); ax.legend()
gap_ = ((ag.glm - ag.actual).abs().max(), (ag.gbm - ag.actual).abs().max())
rep.fig(fig, "error_by_driver_age", f"By driver age band the largest gap between predicted and actual claims per year is {gap_[0]:.3f} for the Poisson model and {gap_[1]:.3f} for the boosted model.", "4. Where the models are wrong")
dg_ = dev_rows(yv, rg_ * ev) - dev_rows(yv, rb_ * ev)
dd_ = pd.DataFrame({"d": dg_, "age": ab.values}).groupby("age", observed=True).d.agg(["mean", "sem"])
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.errorbar(np.arange(len(dd_)), dd_["mean"], yerr=1.96 * dd_["sem"], fmt="o", color=GREEN, capsize=4); ax.axhline(0, color="k", lw=.8); ax.set_xticks(np.arange(len(dd_))); ax.set_xticklabels(dd_.index); ax.set_xlabel("driver age"); ax.set_ylabel("deviance saved by boosted trees per policy")
R["deviance saved by boosted trees per policy (validation)"] = float(dg_.mean())
rep.fig(fig, "boosted_gain_by_age", f"Per policy, the boosted model saves {dg_.mean():.5f} deviance on average over the interaction Poisson model; by age band the average runs from {dd_['mean'].min():.5f} to {dd_['mean'].max():.5f}, and a bar that crosses zero means the two models are tied there.", "4. Where the models are wrong")

# %% [markdown]
# ## 8. Stability, and the settings I carry to the exam
# **Why:** one split can flatter a model by luck. I repeat the boosted-against-Poisson comparison on three different random validation blocks.

# %%
diffs = []
for sd in (1, 2, 3):
    rs3 = np.random.RandomState(sd); keep_s = set(rs3.choice(us, int(len(us) * .15), replace=False)); s3_ = dev[dev.sig.isin(keep_s)]
    te_ = s3_.sig.map(dict(zip(s3_.sig.unique(), rs3.rand(s3_.sig.nunique()) < 1 / 3))).values; a_, b_ = s3_[~te_], s3_[te_]
    bd = mean_dev(b_.ClaimNb, const_mu(a_, b_))
    sg = 100 * (1 - mean_dev(b_.ClaimNb, GLM(alpha=best_a, pairs=[("DrivAge", "BonusMalus"), ("VehAge", "VehGas")]).fit(a_).rate(b_) * b_.Exposure.values) / bd)
    sb = 100 * (1 - mean_dev(b_.ClaimNb, GBM(leaves=best_lv, iters=best_it, min_leaf=200).fit(a_).rate(b_) * b_.Exposure.values) / bd)
    diffs.append((sd, sg, sb))
dd = pd.DataFrame(diffs, columns=["seed", "glm", "gbm"]); x = np.arange(3)
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(x - .2, dd.glm, .4, color=BLUE, label="Poisson model + terms"); ax.bar(x + .2, dd.gbm, .4, color=GREEN, label="boosted trees"); ax.set_xticks(x); ax.set_xticklabels([f"split {i}" for i in dd.seed]); ax.set_ylabel("validation skill (%)"); ax.legend()
wins = int((dd.gbm > dd.glm).sum()); R["splits where boosted beats Poisson (of 3)"] = wins
rep.fig(fig, "stability_across_splits", f"Boosted trees beat the Poisson model with terms in {wins} of 3 random splits; the gap runs from {(dd.gbm - dd.glm).min():+.2f} to {(dd.gbm - dd.glm).max():+.2f} points.", "4. Where the models are wrong")
R["chosen boosted leaves"] = best_lv; R["chosen boosted rounds"] = best_it; R["chosen Poisson alpha"] = best_a
others = ", ".join(f"{k[:2]} {st.loc[k, 'skill %'] - st.loc['S0 textbook', 'skill %']:+.2f}" for k in st.index if k != "S0 textbook")
say(f"""**Settings carried to the exam (chosen on the sample, nothing from the exam used).**
- Boosted trees: {best_lv} leaves, {best_it} rounds, learning rate 0.1, at least 200 policies per leaf, Poisson loss, rows weighted by exposure.
- Poisson model: one-hot bins for every column, alpha {best_a:g}, plus the age x bonus-malus and car age x fuel terms.
- Exposure handled the textbook way (S0): a price needs a rate per insured year, and nobody knows at quote time how long the customer will stay. Against S0 the other treatments score {others} points on this sample.
- Notebook run time: {time.time() - t0:.0f} seconds.""")
print(len(rep.res), "results,", rep.count(), "figures so far,", round(time.time() - t0), "s")
