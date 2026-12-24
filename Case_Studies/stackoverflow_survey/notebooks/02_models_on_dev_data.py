# %% [markdown]
# # Stack Overflow Developer Survey, part 2: models on the development rows
#
# Two questions, both answered only with the **dev rows** (80% of people, chosen by a fixed rule on ResponseId). The other 20% stay sealed until notebook 03.
#
# **A. What should a developer with a given profile expect to earn, and how sure can I be?** Work in log pay, start with dumb rules, climb a ladder of models, and check each rung against the spread between folds.
# **B. What goes with job satisfaction?** Same discipline, but the expectation is modest, since satisfaction depends on many things a survey never asks.
#
# **Validation that matches real use.** The use case is "a new person from any country asks for an estimate", so I cut folds at random between people (3 folds). Countries with few people are the hard case, so I report errors by country size too.
#
# **Words I use**
# * **Fold / cross-validation**: split the dev rows in 3 parts; train on 2, score on the 3rd, rotate. The spread between folds tells how much a score wobbles.
# * **Shrinkage (partial pooling)**: a country with 3 respondents has an unreliable average. Shrinkage pulls it toward the overall average by an amount that depends on how few people it has.
# * **Target encoding**: replacing "country" by that country's average pay. Done carelessly it leaks the answer, so here each row is encoded using only the other folds.
# * **Quantile regression**: predicts a chosen point of the pay distribution (the 10th, the median, the 90th percentile) instead of the average.
# * **Conformal calibration**: a recipe that widens a predicted range just enough so that, on rows held out for calibration, the stated share of people (for example 80%) really falls inside.
# * **Typical percent off**: the middle value of the size of the miss, written as a percentage of pay.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, features as F, models as M, survey as S
import statsmodels.api as sm, statsmodels.formula.api as smf
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report("/tmp/so_smoke" if D.SMOKE else PROJ); SEED = 42
SEC = "02 Models on dev data"
pct = lambda x: f"{100 * x:.0f}%"
with stage("load", 600): raw, d = D.load_prepared()
t_all, _ = D.pay_table(d); t_all["outlier"] = D.country_outlier_flag(t_all)
dev, _exam = D.split(t_all); dev = dev.reset_index(drop=True)
vocab = F.make_vocab(dev); X = F.build(dev, vocab); y = dev.ly.values; ctry = dev.country.values
folds = M.folds_of(len(dev), 3); csize = dev.country.map(dev.country.value_counts()).values
bucket = pd.cut(csize, [0, 9, 29, 99, 10**6], labels=["under 10", "10-29", "30-99", "100+"])
print(f"dev pay rows {len(dev):,}; features {X.shape[1]}; countries {dev.country.nunique()}")
fold_sd = lambda r: float(r.mae_log.std())
best = lambda tab: tab.mae.idxmin()

# %% [markdown]
# ## A1. Dumb rules first
# **Why:** a model only earns its place if it beats a rule anybody could write on a napkin. Three rules: the overall median, the median of the person's country, and the median of country plus experience band.

# %%
dev["expb"] = pd.cut(dev.exp, [-1, 3, 8, 15, 60], labels=["0-3", "4-8", "9-15", "16+"]).astype(str)
rule_keys = {"overall median": None, "country median": ["country"], "country + experience band": ["country", "expb"]}
rows = {}
for name, keys in rule_keys.items():
    r = []
    for tr, va in folds:
        p = np.full(len(va), dev.ly.iloc[tr].median()) if keys is None else M.rule_predict(dev.iloc[tr], dev.iloc[va], keys)
        r.append(M.scores(y[va], p))
    rows[name] = pd.DataFrame(r)
tab_rules = pd.DataFrame({k: v.mean() for k, v in rows.items()}).T; tab_rules["mae"] = tab_rules.mae_log
display(tab_rules[["mae_log", "typical_pct_off", "r2", "within_25pct"]])
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.barh(list(rows), [rows[k].mae_log.mean() for k in rows], xerr=[rows[k].mae_log.std() for k in rows], color="#bbb", capsize=3)
ax.set_xlabel("average miss in log pay (smaller is better; whisker = spread across folds)"); ax.set_title("Napkin rules")
bl = tab_rules.mae_log.idxmin()
rep.fig(fig, "napkin_rules", f"The best simple rule is '{bl}' with a typical miss of {tab_rules.typical_pct_off[bl]:.0f}% of pay and {pct(tab_rules.within_25pct[bl])} of people within 25% of the rule. Going from the overall median to the best rule cuts the average log miss from {tab_rules.mae_log.iloc[0]:.2f} to {tab_rules.mae_log[bl]:.2f}. Any model must beat that.", SEC)
rep.result("best napkin rule", bl); rep.result("best napkin rule typical % off (dev CV)", float(tab_rules.typical_pct_off[bl]))

# %% [markdown]
# ## A2. The ladder: add one idea at a time
# **Why:** adding everything at once tells me nothing about what helped. Each rung adds one thing, with the same folds, and I compare the gain to the fold spread.
# * numbers only (experience, age, education, company size, counts) with a plain linear model (Ridge)
# * add work setup and industry
# * add the multi-select 0/1 columns (languages, databases, clouds, roles)
# * add the country in three ways: one column per country, plain country average, shrunk country average
# * switch to gradient-boosted trees (LightGBM), which can learn bends and interactions

# %%
Xnum = F.build(dev, vocab, with_multi=False, with_cats=False); Xcat = F.build(dev, vocab, with_multi=False)
LP = dict()
specs = {
    "1 numbers, linear": (Xnum, lambda: M.WithCountry(M.ridge(), "none")),
    "2 + work setup, industry": (Xcat, lambda: M.WithCountry(M.ridge(), "none")),
    "3 + languages, roles": (X, lambda: M.WithCountry(M.ridge(), "none")),
    "4 + country one-hot": (X, lambda: M.WithCountry(M.ridge(), "onehot")),
    "5 + country shrunk": (X, lambda: M.WithCountry(M.ridge(), "eb")),
    "6 trees, no country": (X, lambda: M.WithCountry(M.lgbm(), "none")),
    "7 trees + country plain mean": (X, lambda: M.WithCountry(M.lgbm(), "raw")),
    "8 trees + country one-hot": (X, lambda: M.WithCountry(M.lgbm(), "onehot")),
    "9 trees + country shrunk": (X, lambda: M.WithCountry(M.lgbm(), "eb")),
}
ladder, oofs = {}, {}
with stage("ladder", 900):
    for name, (Xs, mk) in specs.items():
        r, oof = M.cv_run(mk, Xs, y, ctry, folds); ladder[name] = r; oofs[name] = oof
L = pd.DataFrame({k: v.mean() for k, v in ladder.items()}).T; L["sd"] = [v.mae_log.std() for v in ladder.values()]; L["mae"] = L.mae_log
display(L[["mae_log", "sd", "typical_pct_off", "r2", "within_25pct"]].round(3))
fig, ax = plt.subplots(figsize=(8.5, 4.6)); ax.barh(L.index[::-1], L.mae_log[::-1], xerr=L.sd[::-1], color=["#55a868" if i >= 5 else "#4c72b0" for i in range(len(L))][::-1], capsize=3)
ax.axvline(tab_rules.mae_log.min(), color="k", ls="--", lw=1, label="best napkin rule"); ax.set_xlim(L.mae_log.min() * .85, L.mae_log.max() * 1.05); ax.legend(); ax.set_xlabel("average miss in log pay (smaller is better)"); ax.set_title("The model ladder (cross-validated)")
bn = L.mae_log.idxmin(); r0 = L.mae_log.iloc[0]
rep.fig(fig, "ladder", f"The best rung is '{bn}' at a typical miss of {L.typical_pct_off[bn]:.0f}% and R2 {L.r2[bn]:.2f} (R2 is the share of spread in log pay explained). It beats the best napkin rule by {tab_rules.mae_log.min() - L.mae_log[bn]:.3f} log points, against a fold spread of {L.sd[bn]:.3f}. Adding the shrunk country effect to the linear model (rung 2 to rung 5) changes the miss by {L.mae_log.iloc[1] - L.mae_log.iloc[4]:.3f}.", SEC)
rep.result("dev CV best rung", bn); rep.result("dev CV best typical % off", float(L.typical_pct_off[bn])); rep.result("dev CV best R2", float(L.r2[bn]))
SHR_RUNG, PLAIN_RUNG, OH_RUNG = "9 trees + country shrunk", "7 trees + country plain mean", "8 trees + country one-hot"

# %% [markdown]
# ## A3. Country: where shrinkage earns its keep
# **Why:** 145 countries, and many have a handful of people. A plain country average for a country with 3 people is mostly noise. I estimate from the data how much to pull each country toward the overall average, then check on held-out rows whether that helps the small countries.

# %%
sh = M.Shrunk("eb").fit(ctry, y); tb = pd.DataFrame({"raw": pd.Series(y).groupby(ctry).mean(), "n": sh.n}); tb["shrunk"] = sh.table
fig, ax = plt.subplots(figsize=(6.4, 5.4)); sc = ax.scatter(tb.raw, tb.shrunk, s=10 + 5 * np.sqrt(tb.n), c=np.log10(tb.n), cmap="viridis", alpha=.8)
lim = [tb.raw.min() - .1, tb.raw.max() + .1]; ax.plot(lim, lim, "k--", lw=1); ax.set_xlabel("plain country average log pay"); ax.set_ylabel("shrunk average"); plt.colorbar(sc, label="log10 of people in country"); ax.set_title("Shrinkage pulls small countries inward")
mv = (tb.raw - tb.shrunk).abs().sort_values().index[-1]
rep.fig(fig, "shrink_scatter", f"Estimated shrink constant k = {sh.k_:.2f}: a country keeps n / (n + k) of its own difference from the overall average. Countries differ a lot (between-country sd {np.sqrt(sh.tau2):.2f} against {np.sqrt(sh.s2):.2f} inside a country), so {'shrinkage is gentle' if sh.k_ < 3 else 'shrinkage is strong'} and mostly matters for the {int((tb.n <= 3).sum())} of {len(tb)} countries with 3 or fewer people. The biggest move is {mv}: {tb.raw[mv]:.2f} becomes {tb.shrunk[mv]:.2f} with {int(tb.n[mv])} respondent(s).", SEC)
rep.result("shrinkage constant k (people)", float(sh.k_)); rep.result("between-country sd of log pay", float(np.sqrt(sh.tau2))); rep.result("within-country sd of log pay", float(np.sqrt(sh.s2)))

# %%
nn = np.arange(1, 400); fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.plot(nn, nn / (nn + sh.k_), color="#4c72b0"); ax.set_xscale("log"); ax.set_xlabel("people in the country"); ax.set_ylabel("share of own difference kept")
for q in [.25, .5, .75]: ax.axvline(tb.n.quantile(q), color="#bbb", lw=1)
ax.set_title("How much a country keeps of its own average"); half = tb.n.median() / (tb.n.median() + sh.k_)
rep.fig(fig, "shrink_weight_curve", f"A country with 1 person keeps {pct(1 / (1 + sh.k_))} of its own signal, 3 people {pct(3 / (3 + sh.k_))}, 10 people {pct(10 / (10 + sh.k_))}, and the median country ({tb.n.median():.0f} people) {pct(half)}. Grey lines mark the quartiles of country size in the data.", SEC)

# %%
try:
    sub = dev.assign(ctry=dev.country).dropna(subset=["yrs", "edu"]); mm = smf.mixedlm("ly ~ yrs + edu", sub, groups=sub["ctry"]).fit(reml=True, method="lbfgs")
    re_ = pd.Series({k: v.iloc[0] for k, v in mm.random_effects.items()}); cmp_ = pd.concat([re_.rename("mixed"), (tb.shrunk - tb.shrunk.mean()).rename("eb")], axis=1).dropna()
    rr = cmp_.corr().iloc[0, 1]; fig, ax = plt.subplots(figsize=(5.8, 5.2)); ax.scatter(cmp_.eb, cmp_.mixed, s=12, alpha=.7, color="#8172b2"); ax.set_xlabel("my shrunk country effect"); ax.set_ylabel("random intercept from a mixed model"); ax.set_title("Two ways to pool countries")
    rep.fig(fig, "mixedlm_check", f"A standard mixed model (random country intercept, with years coding and education) gives country effects that correlate {rr:.2f} with my simple shrunk averages across {len(cmp_)} countries. The simple recipe is a fair stand-in for the heavier one, and its estimated between-country sd is {np.sqrt(float(mm.cov_re.iloc[0, 0])):.2f} against my {np.sqrt(sh.tau2):.2f}.", SEC)
    rep.result("mixed-model vs shrinkage corr", float(rr))
except Exception as e:
    print("mixed model skipped:", repr(e)); rep.result("mixed-model check", f"skipped: {type(e).__name__}")

# %%
rows = []
for nm in [PLAIN_RUNG, OH_RUNG, SHR_RUNG, "6 trees, no country"]:
    for b in bucket.categories:
        m = np.asarray(bucket == b)
        if m.sum() >= 20: rows.append((nm, b, float(np.mean(np.abs(y[m] - oofs[nm][m]))), int(m.sum())))
B = pd.DataFrame(rows, columns=["model", "size", "mae", "n"]); P = B.pivot(index="size", columns="model", values="mae").reindex(bucket.categories).dropna(how="all")
fig, ax = plt.subplots(figsize=(8.5, 3.8)); P.rename(columns=lambda c: c[2:]).plot.bar(ax=ax, rot=0); ax.set_xlabel("people in the person's country (dev)"); ax.set_ylabel("average miss, log pay"); ax.set_title("Country handling, by how big the country is")
sm_ = P.index[0]; gain = P.loc[sm_, PLAIN_RUNG] - P.loc[sm_, SHR_RUNG]
rep.fig(fig, "country_methods_by_size", f"For people from countries with {sm_} respondents the plain country average misses by {P.loc[sm_, PLAIN_RUNG]:.3f} and the shrunk average by {P.loc[sm_, SHR_RUNG]:.3f} ({'shrinkage wins' if gain > 0 else 'plain average wins'} by {abs(gain):.3f}). In the biggest countries the methods differ by {abs(P.iloc[-1][PLAIN_RUNG] - P.iloc[-1][SHR_RUNG]):.3f}, because with many people there is little to shrink.", SEC)
rep.result("small-country gain from shrinkage (log miss)", float(gain))

# %% [markdown]
# ## A4. Outliers and non-answers: do my cleaning choices matter?
# **Why:** I flagged 3% of rows as country outliers and I know pay answerers differ from non-answerers. Three training policies per outlier question: keep all rows, drop flagged rows, or keep all with a loss that forgives big misses (Huber). All are scored on ALL held-out rows, because the real world also contains slips.

# %%
def run_policy(kind, weights=None):
    out = []
    for tr, va in folds:
        trn = tr[~dev.outlier.values[tr]] if kind == "trim" else tr
        est = M.lgbm(objective="huber", alpha=0.6) if kind == "huber" else M.lgbm()
        w = None if weights is None else weights[trn]
        m = M.WithCountry(est, "eb").fit(X.iloc[trn], y[trn], ctry[trn], w)
        p = m.predict(X.iloc[va], ctry[va]); clean = ~dev.outlier.values[va]
        out.append({"all rows": M.scores(y[va], p)["mae_log"], "unflagged rows": M.scores(y[va][clean], p[clean])["mae_log"]})
    return pd.DataFrame(out)
pol = {k: run_policy(k) for k in ["keep all", "trim", "huber"]}
pol = {"keep all": pol["keep all"], "drop flagged": pol["trim"], "Huber loss": pol["huber"]}
Pm = pd.DataFrame({k: v.mean() for k, v in pol.items()}).T; display(Pm.round(4))
fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(len(Pm)); ax.bar(x - .2, Pm["all rows"], .4, label="scored on all rows", color="#4c72b0"); ax.bar(x + .2, Pm["unflagged rows"], .4, label="scored on unflagged rows", color="#55a868")
ax.set_xticks(x); ax.set_xticklabels(Pm.index); ax.set_ylim(Pm.values.min() * .9, Pm.values.max() * 1.05); ax.legend(); ax.set_ylabel("average miss, log pay"); ax.set_title("Outlier policy for training")
POLICY = Pm["all rows"].idxmin(); spread = np.mean([v["all rows"].std() for v in pol.values()])
rep.fig(fig, "outlier_policy", f"Scored on all rows, '{POLICY}' is best at {Pm['all rows'].min():.3f}, but the three policies span only {Pm['all rows'].max() - Pm['all rows'].min():.3f} against a fold spread of about {spread:.3f}. {'The differences are inside the noise, so the choice hardly matters; I keep the most honest option below.' if Pm['all rows'].max() - Pm['all rows'].min() < spread else 'The gap is larger than the noise.'}", SEC)
POLICY = POLICY if Pm["all rows"].max() - Pm["all rows"].min() >= spread else "keep all"
rep.result("outlier training policy chosen", POLICY)

# %%
emp = d[d.employed & ~D.is_exam(d.resp.values)]; p_, coef_, auc_, w_all = S.response_model(emp)
wv = w_all.reindex(dev["resp"].map(dict(zip(emp.resp, emp.index))).values).fillna(1.0).values
res = []
for tr, va in folds:
    for nm, w in {"unweighted": None, "weighted for who answers": wv}.items():
        m = M.WithCountry(M.lgbm(), "eb").fit(X.iloc[tr], y[tr], ctry[tr], None if w is None else w[tr]); p = m.predict(X.iloc[va], ctry[va]); e = np.abs(y[va] - p)
        res.append((nm, e.mean(), np.average(e, weights=wv[va])))
R = pd.DataFrame(res, columns=["train", "plain_score", "weighted_score"]).groupby("train").mean()
fig, ax = plt.subplots(figsize=(7.5, 3.4)); x = np.arange(2); ax.bar(x - .2, R.plain_score, .4, label="plain score", color="#4c72b0"); ax.bar(x + .2, R.weighted_score, .4, label="weighted score (how the model does on all employed people)", color="#dd8452")
ax.set_xticks(x); ax.set_xticklabels(R.index); ax.set_ylim(R.values.min() * .9, R.values.max() * 1.05); ax.legend(fontsize=7); ax.set_ylabel("average miss, log pay"); ax.set_title("Does training with answer-weights help?")
dw = R.loc["weighted for who answers", "weighted_score"] - R.loc["unweighted", "weighted_score"]
USE_W = bool(dw < -0.005)
rep.fig(fig, "weighted_training", f"On the weighted score (a stand-in for everyone employed, answering or not), training with the weights changes the miss by {dw:+.4f}; on the plain score by {R.loc['weighted for who answers', 'plain_score'] - R.loc['unweighted', 'plain_score']:+.4f}. {'That is a real gain, so the final model uses the weights.' if USE_W else 'That is too small to justify the extra step, so the final model trains without weights and reports the effect as a caveat.'}", SEC)
rep.result("train with answer-weights", USE_W)

# %% [markdown]
# ## A5. Tuning, ablation and learning curve
# **Why:** tuning on a 15% sample keeps the search cheap and avoids over-fitting to a big grid. The ablation removes one family of columns at a time and shows which families the model needs. The learning curve says whether more data would help.

# %%
rng = np.random.RandomState(SEED); samp = rng.choice(len(dev), max(600, int(.15 * len(dev))), replace=False); fs = M.folds_of(len(samp), 3)
grid = [(nl, lr, ne, mcs) for nl in (7, 15, 31) for (lr, ne) in ((0.05, 200), (0.03, 400)) for mcs in (20, 50)]
gr = []
with stage("tune", 600):
    for nl, lr, ne, mcs in grid:
        r, _ = M.cv_run(lambda: M.WithCountry(M.lgbm(num_leaves=nl, learning_rate=lr, n_estimators=ne, min_child_samples=mcs), "eb"), X.iloc[samp].reset_index(drop=True), y[samp], ctry[samp], fs)
        gr.append((nl, f"lr {lr}, {ne} trees, min {mcs}", r.mae_log.mean()))
G = pd.DataFrame(gr, columns=["leaves", "config", "mae"]); GP = G.pivot(index="leaves", columns="config", values="mae")
fig, ax = plt.subplots(figsize=(9, 3.2)); sns.heatmap(GP, annot=True, fmt=".3f", cmap="viridis_r", ax=ax, cbar=False); ax.set_title(f"Tuning grid on a {len(samp):,}-row sample (average miss, log pay)")
bi = G.mae.idxmin(); BEST = dict(zip(["num_leaves", "learning_rate", "n_estimators", "min_child_samples"], grid[bi]))
rep.fig(fig, "tuning_grid", f"Best setting: {BEST['num_leaves']} leaves, learning rate {BEST['learning_rate']}, {BEST['n_estimators']} trees, minimum {BEST['min_child_samples']} rows per leaf, with {G.mae.min():.3f}; the worst of {len(G)} settings is {G.mae.max():.3f}. The spread across the whole grid ({G.mae.max() - G.mae.min():.3f}) is small, so the model is not touchy about settings.", SEC)
rep.result("tuned LightGBM params", BEST)
tuned, oof_t = M.cv_run(lambda: M.WithCountry(M.lgbm(**BEST), "eb"), X, y, ctry, folds)
print("tuned vs default on full dev CV:", round(tuned.mae_log.mean(), 4), "vs", round(ladder[SHR_RUNG].mae_log.mean(), 4))
USE_TUNED = tuned.mae_log.mean() < ladder[SHR_RUNG].mae_log.mean(); FINAL = BEST if USE_TUNED else {}
rep.result("final salary params", FINAL); rep.result("dev CV miss (final salary model)", float(min(tuned.mae_log.mean(), ladder[SHR_RUNG].mae_log.mean())))
oof_final = oof_t if USE_TUNED else oofs[SHR_RUNG]
pd.DataFrame({"resp": dev.resp, "oof": oof_final}).to_csv(D.DATA / ("salary_oof_sample.csv" if D.SMOKE else "salary_oof.csv"), index=False)

# %%
fam = F.groups_of(X.columns); fams = sorted(set(fam.values())); abl = {}
mk = lambda cols, mode: (lambda: M.WithCountry(M.lgbm(**{**FINAL, "n_estimators": min(FINAL.get("n_estimators", 300), 250)}), mode))
base_r, _ = M.cv_run(mk(None, "eb"), X, y, ctry, folds); abl["(nothing removed)"] = base_r.mae_log.values
with stage("ablation", 900):
    for f in fams:
        keep = [c for c in X.columns if fam[c] != f]; r, _ = M.cv_run(mk(None, "eb"), X[keep], y, ctry, folds); abl[f"- {f}"] = r.mae_log.values
    r, _ = M.cv_run(mk(None, "none"), X, y, ctry, folds); abl["- country"] = r.mae_log.values
A = pd.DataFrame({k: v - abl["(nothing removed)"] for k, v in abl.items() if k != "(nothing removed)"}).T; A["mean"] = A.mean(axis=1); A["sd"] = A.drop(columns="mean").std(axis=1); A = A.sort_values("mean")
fig, ax = plt.subplots(figsize=(8, 4.4)); ax.barh(A.index, A["mean"], xerr=A.sd, color=["#c44e52" if v > 0 else "#55a868" for v in A["mean"]], capsize=3); ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("change in average miss when the family is removed (positive = the model got worse)"); ax.set_title("Ablation: what the model needs")
big = A.index[-1]; zero = [i for i in A.index if abs(A.loc[i, "mean"]) < A.loc[i, "sd"]]
rep.fig(fig, "ablation", f"Removing '{big[2:]}' hurts most (+{A['mean'].iloc[-1]:.3f}). {len(zero)} of {len(A)} families change the score by less than their fold spread{(' (' + ', '.join(z[2:] for z in zero) + '), so the model barely needs them') if zero else ', so every family leaves a mark larger than the noise'}.", SEC)
rep.result("most needed feature family", big[2:])

# %%
fr = [.2, .4, .6, .8, 1.0]; lc = []
for f_ in fr:
    for k, (tr, va) in enumerate(folds):
        sub = np.random.RandomState(k).choice(tr, int(len(tr) * f_), replace=False)
        m = M.WithCountry(M.lgbm(**FINAL), "eb").fit(X.iloc[sub], y[sub], ctry[sub]); lc.append((f_, len(sub), M.scores(y[va], m.predict(X.iloc[va], ctry[va]))["mae_log"]))
LC = pd.DataFrame(lc, columns=["frac", "n", "mae"]).groupby("frac").agg(n=("n", "mean"), mae=("mae", "mean"), sd=("mae", "std"))
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.errorbar(LC.n, LC.mae, yerr=LC.sd, fmt="o-", color="#4c72b0"); ax.set_xlabel("training rows"); ax.set_ylabel("average miss, log pay"); ax.set_title("Would more people help?")
last = LC.mae.iloc[-2] - LC.mae.iloc[-1]
rep.fig(fig, "learning_curve", f"Going from {int(LC.n.iloc[0]):,} to {int(LC.n.iloc[-1]):,} training rows lowers the miss from {LC.mae.iloc[0]:.3f} to {LC.mae.iloc[-1]:.3f}; the last step alone ({int(LC.n.iloc[-2]):,} to {int(LC.n.iloc[-1]):,}) lowers it by {last:.3f}. {'The curve is still dropping, so more responses would help.' if last > LC.sd.iloc[-1] else 'The curve has flattened, so more of the same data would not help much.'}", SEC)

# %% [markdown]
# ## A6. Quantile regression: honest ranges, not only a single number
# **Why:** "you will earn 85,000" is a false promise. A range should say where most people with this profile land. First a linear quantile model, whose slopes show whether experience matters more at the top than at the bottom. Then boosted-tree quantile models with conformal calibration, checked for whether the stated 80% range really holds 80%.

# %%
enc = M.Shrunk("eb"); Z = X[["yrs", "edu", "org_log"]].copy(); Z["country_enc"] = enc.fit_oof(ctry, y); Z = Z.fillna(Z.median()); Zc = sm.add_constant(Z)
qs = [.1, .25, .5, .75, .9]; qr = {q: sm.QuantReg(y, Zc).fit(q=q, max_iter=2000) for q in qs}
cf = pd.DataFrame({q: r.params for q, r in qr.items()}); ci = {q: r.conf_int() for q, r in qr.items()}
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, v in zip(axs, ["yrs", "edu", "org_log", "country_enc"]):
    ax.errorbar(qs, cf.loc[v], yerr=[[cf.loc[v, q] - ci[q].loc[v, 0] for q in qs], [ci[q].loc[v, 1] - cf.loc[v, q] for q in qs]], fmt="o-", color="#4c72b0"); ax.set_title(v); ax.set_xlabel("quantile")
axs[0].set_ylabel("effect on log pay")
sp = cf.loc["yrs", .9] - cf.loc["yrs", .1]
rep.fig(fig, "quantile_coefficients", f"The effect of one extra year of coding is {cf.loc['yrs', .1]:.3f} at the 10th percentile and {cf.loc['yrs', .9]:.3f} at the 90th ({'higher up' if sp > 0 else 'lower down'} by {abs(sp):.3f}); the country effect runs from {cf.loc['country_enc', .1]:.2f} to {cf.loc['country_enc', .9]:.2f}. {'The two ends differ by more than their combined error, so experience pays differently at the top and the bottom.' if abs(sp) > 1.96 * np.hypot(qr[.1].bse['yrs'], qr[.9].bse['yrs']) else 'The two ends differ by less than their combined error, so one slope describes experience at every level.'}", SEC)
rep.result("yrs slope p10 vs p90", f"{cf.loc['yrs', .1]:.4f} vs {cf.loc['yrs', .9]:.4f}")

# %%
gridy = np.arange(1, 36); base = Z.median(); fig, ax = plt.subplots(figsize=(8, 4))
for q, col in zip(qs, ["#c6dbef", "#6baed6", "#08519c", "#6baed6", "#c6dbef"]):
    G_ = pd.DataFrame([base] * len(gridy)); G_["yrs"] = gridy; ax.plot(gridy, np.exp(sm.add_constant(G_, has_constant="add") @ qr[q].params), color=col, label=f"{int(q * 100)}th percentile", lw=2 if q == .5 else 1)
ax.set_xlabel("years coding (everything else at the typical value)"); ax.set_ylabel("yearly pay, USD"); ax.legend(fontsize=7); ax.set_title("Pay fan for a typical profile")
G_ = pd.DataFrame([base, base]); G_["yrs"] = [3, 20]; Gc = sm.add_constant(G_, has_constant="add"); lo3, hi3, lo20, hi20 = np.exp(Gc.iloc[0] @ qr[.1].params), np.exp(Gc.iloc[0] @ qr[.9].params), np.exp(Gc.iloc[1] @ qr[.1].params), np.exp(Gc.iloc[1] @ qr[.9].params)
rep.fig(fig, "quantile_fan", f"For a typical profile, the 10th to 90th percentile range is {lo3:,.0f} to {hi3:,.0f} dollars at 3 years of coding (a factor of {hi3 / lo3:.1f}) and {lo20:,.0f} to {hi20:,.0f} at 20 years (a factor of {hi20 / lo20:.1f}). A single point forecast would hide a gap that wide.", SEC)

# %%
perm = np.random.RandomState(SEED).permutation(len(dev)); n = len(dev); itr, ical, ite = perm[: int(.6 * n)], perm[int(.6 * n): int(.8 * n)], perm[int(.8 * n):]
alphas = [.5, .4, .3, .2, .1]; cov = []
with stage("cqr", 900):
    for a in alphas:
        (l, h), (l2, h2), q = M.cqr(X.iloc[itr], y[itr], ctry[itr], X.iloc[ical], y[ical], ctry[ical], X.iloc[ite], ctry[ite], alpha=a)
        cov.append((1 - a, np.mean((y[ite] >= l) & (y[ite] <= h)), np.mean((y[ite] >= l2) & (y[ite] <= h2)), np.median(np.exp(h - l)), np.median(np.exp(h2 - l2)), q, (l2, h2) if a == .2 else None))
C = pd.DataFrame(cov, columns=["nominal", "raw", "conformal", "w_raw", "w_conf", "widen", "band"])
fig, ax = plt.subplots(figsize=(5.6, 5.2)); ax.plot([.4, 1], [.4, 1], "k--", lw=1, label="perfect"); ax.plot(C.nominal, C.raw, "o-", color="#c44e52", label="raw quantile models"); ax.plot(C.nominal, C.conformal, "o-", color="#4c72b0", label="after conformal widening")
ax.set_xlabel("range promised"); ax.set_ylabel("share of held-out people inside"); ax.legend(); ax.set_title("Do ranges keep their promise?")
r80 = C[np.isclose(C.nominal, .8)].iloc[0]
rep.fig(fig, "range_calibration", f"A promised 80% range actually contains {pct(r80.raw)} of held-out people with the raw quantile models and {pct(r80.conformal)} after widening (n={len(ite):,} held-out people). The widening adds {r80.widen:+.2f} log points on each side; the high end is typically {r80.w_raw:.1f} times the low end before widening and {r80.w_conf:.1f} times after.", SEC)
rep.result("80% range actual coverage, raw (dev)", float(r80.raw)); rep.result("80% range actual coverage, conformal (dev)", float(r80.conformal)); rep.result("80% range typical high/low factor (dev)", float(r80.w_conf))

# %%
l2, h2 = C[np.isclose(C.nominal, .8)].band.iloc[0]; inside = (y[ite] >= l2) & (y[ite] <= h2); bk = pd.Series(bucket[ite]).astype(str)
cb = pd.DataFrame({"b": bk.values, "in": inside}).groupby("b").agg(rate=("in", "mean"), n=("in", "size")); cb = cb.reindex([b for b in bucket.categories if b in cb.index])
cb["lo"] = [S.wilson(int(r * n_), n_)[0] for r, n_ in zip(cb.rate, cb.n)]; cb["hi"] = [S.wilson(int(r * n_), n_)[1] for r, n_ in zip(cb.rate, cb.n)]
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.bar(cb.index, cb.rate, yerr=[np.clip(cb.rate - cb.lo, 0, None), np.clip(cb.hi - cb.rate, 0, None)], color="#4c72b0", capsize=4); ax.axhline(.8, color="k", ls="--", lw=1)
ax.set_xlabel("people in the person's country (dev)"); ax.set_ylabel("share inside the 80% range"); ax.set_title("Range coverage by country size")
rep.fig(fig, "range_by_country_size", f"Coverage of the 80% range is {pct(cb.rate.min())} for '{cb.rate.idxmin()}' countries and {pct(cb.rate.max())} for '{cb.rate.idxmax()}' ones (95% ranges shown). {'The promise holds in every group within noise.' if (cb.lo <= .8).all() and (cb.hi >= .8).all() else 'At least one group misses the 80% line by more than noise, which a single overall coverage number would hide.'}", SEC)

# %% [markdown]
# ## B. What goes with job satisfaction?
# **Why:** job satisfaction is a 0-10 answer from people with a job. I hold the same discipline: a napkin baseline first, then models, then a look at which signals matter. Columns that describe the same job feeling (what made the job easier or harder) are NOT used as predictors, because they are answered in the same breath and would only restate the target. I show them separately as a description.

# %%
sat_all = d[d.jobsat.notna() & ~D.is_exam(d.resp.values)].reset_index(drop=True)
oof_pay = pd.read_csv(D.DATA / ("salary_oof_sample.csv" if D.SMOKE else "salary_oof.csv")).set_index("resp").oof
sat_all["ly"] = np.where((sat_all.usd >= 1000) & (sat_all.usd <= 1e6), np.log(sat_all.usd.clip(lower=1)), np.nan)
sat_all["rel_pay"] = sat_all.ly - sat_all.resp.map(oof_pay)         # pay minus what the salary model expects for that profile
vs = F.make_vocab(sat_all); Xs = F.build(sat_all, vs); Xs["ly"] = sat_all.ly; Xs["rel_pay"] = sat_all.rel_pay; Xs["ai_sent"] = sat_all.ai_sent; Xs["has_so"] = sat_all.has_so
Xs["gender_woman"] = (sat_all.gender == "woman").astype(float); ys = sat_all.jobsat.values; cs = sat_all.country.values; fs2 = M.folds_of(len(sat_all), 3)
print(f"satisfaction dev rows {len(sat_all):,}; with a pay match {int(sat_all.rel_pay.notna().sum()):,}; features {Xs.shape[1]}")
def sat_scores(y_, p_):
    return {"mae": float(np.mean(np.abs(y_ - p_))), "r2": float(1 - np.sum((y_ - p_) ** 2) / np.sum((y_ - y_.mean()) ** 2)), "rho": float(stats.spearmanr(y_, p_)[0]) if np.std(p_) > 0 else 0.0}
sres = {}
r = [sat_scores(ys[va], np.full(len(va), ys[tr].mean())) for tr, va in fs2]; sres["overall mean"] = pd.DataFrame(r)
r = []
for tr, va in fs2:
    tmp = sat_all.assign(ly=ys); g = tmp.iloc[tr].groupby("workset").ly.mean(); r.append(sat_scores(ys[va], sat_all.workset.iloc[va].map(g).fillna(ys[tr].mean()).values))
sres["mean by work setting"] = pd.DataFrame(r)
for nm, mk2 in {"ridge": lambda: M.WithCountry(M.ridge(), "eb"), "trees": lambda: M.WithCountry(M.lgbm(num_leaves=7, learning_rate=0.03, n_estimators=250, min_child_samples=40), "eb")}.items():
    r = []
    for tr, va in fs2:
        m = mk2().fit(Xs.iloc[tr], ys[tr], cs[tr]); r.append(sat_scores(ys[va], m.predict(Xs.iloc[va], cs[va])))
    sres[nm] = pd.DataFrame(r)
SR = pd.DataFrame({k: v.mean() for k, v in sres.items()}).T; SR["mae_sd"] = [v.mae.std() for v in sres.values()]; display(SR.round(3))
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4)); axs[0].barh(SR.index, SR.mae, xerr=SR.mae_sd, color="#bbb", capsize=3); axs[0].set_xlim(SR.mae.min() * .9, SR.mae.max() * 1.03); axs[0].set_xlabel("average miss in satisfaction points")
axs[1].barh(SR.index, SR.r2, color="#4c72b0"); axs[1].set_xlabel("R2 (share of spread explained)"); axs[1].axvline(0, color="k", lw=.8); fig.suptitle("Predicting job satisfaction (cross-validated)")
bs = SR.r2.idxmax()
rep.fig(fig, "satisfaction_models", f"The best model ('{bs}') explains {pct(max(SR.r2[bs], 0))} of the spread in satisfaction (R2 {SR.r2[bs]:.2f}, rank correlation {SR.rho[bs]:.2f}) and misses by {SR.mae[bs]:.2f} points against {SR.mae['overall mean']:.2f} for the overall mean. {'This is a modest gain: ' if SR.r2[bs] < .2 else ''}most of what makes a person happy at work is not in the survey.", SEC)
rep.result("satisfaction dev CV best model", bs); rep.result("satisfaction dev CV R2", float(SR.r2[bs])); rep.result("satisfaction dev CV rank corr", float(SR.rho[bs]))

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, key, title in zip(axs, ["workset", "icpm", pd.cut(sat_all.exp, [-1, 2, 5, 10, 20, 70], labels=["0-2", "3-5", "6-10", "11-20", "21+"])], ["Work setting", "Role level", "Work experience (years)"]):
    k = sat_all[key] if isinstance(key, str) else key; gm = sat_all.groupby(k, observed=True).jobsat.agg(["mean", "sem", "size"]); gm = gm[gm["size"] >= 30]
    ax.errorbar(range(len(gm)), gm["mean"], yerr=1.96 * gm["sem"], fmt="o", color="#4c72b0"); ax.set_xticks(range(len(gm))); ax.set_xticklabels([str(i) for i in gm.index], rotation=30); ax.set_title(title)
axs[0].set_ylabel("mean job satisfaction (0-10)")
gs = sat_all.groupby("workset").jobsat.agg(["mean", "size"]); gs = gs[gs["size"] >= 30]
rep.fig(fig, "satisfaction_by_group", f"Among work settings, '{gs['mean'].idxmax()}' is happiest ({gs['mean'].max():.2f}) and '{gs['mean'].idxmin()}' least ({gs['mean'].min():.2f}), a gap of {gs['mean'].max() - gs['mean'].min():.2f} points on a 0-10 scale. Ranges are 95% ranges; groups under 30 people are hidden.", SEC)

# %%
rp = sat_all.dropna(subset=["rel_pay"]).copy(); rp["bin"] = pd.qcut(rp.rel_pay, 8, duplicates="drop"); gm = rp.groupby("bin", observed=True).jobsat.agg(["mean", "sem"]); mid = rp.groupby("bin", observed=True).rel_pay.mean()
rho = stats.spearmanr(rp.rel_pay, rp.jobsat)[0]
fig, ax = plt.subplots(figsize=(7.6, 3.8)); ax.errorbar(mid, gm["mean"], yerr=1.96 * gm["sem"], fmt="o-", color="#c44e52"); ax.axvline(0, color="k", ls=":", lw=1)
ax.set_xlabel("pay relative to what people like them usually earn (log points; negative = underpaid)"); ax.set_ylabel("mean job satisfaction"); ax.set_title("Is feeling underpaid linked to being unhappy?")
rep.fig(fig, "relative_pay_satisfaction", f"People paid {abs(mid.iloc[0]):.2f} log points below the model's expectation score {gm['mean'].iloc[0]:.2f} and those {mid.iloc[-1]:.2f} above score {gm['mean'].iloc[-1]:.2f} (rank correlation {rho:.2f}, n={len(rp):,}). {'Relative pay matters more than raw pay for happiness.' if abs(rho) > abs(stats.spearmanr(rp.ly, rp.jobsat)[0]) else 'Raw pay is at least as strong a signal as relative pay.'}", SEC)
rep.result("rank corr relative pay vs satisfaction (dev)", float(rho))

# %%
dsc = sat_all.dropna(subset=["job_hard"]).copy(); dsc["short"] = dsc.job_hard.str.slice(0, 44); gm = dsc.groupby("short").jobsat.agg(["mean", "sem", "size"]); gm = gm[gm["size"] >= 40].sort_values("mean")
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.errorbar(gm["mean"], range(len(gm)), xerr=1.96 * gm["sem"], fmt="o", color="#8172b2"); ax.set_yticks(range(len(gm))); ax.set_yticklabels(gm.index, fontsize=7); ax.set_xlabel("mean job satisfaction"); ax.set_title("What made the job harder (described, NOT used as a predictor)")
rep.fig(fig, "difficulty_description", f"People who name '{gm.index[0]}' are the least satisfied ({gm['mean'].iloc[0]:.2f}) and those who name '{gm.index[-1]}' the most ({gm['mean'].iloc[-1]:.2f}), a gap of {gm['mean'].iloc[-1] - gm['mean'].iloc[0]:.1f} points. For comparison the largest work-setting gap is {gs['mean'].max() - gs['mean'].min():.2f} points. The question is asked in the same breath as satisfaction, so I use it only to describe and keep it out of the model.", SEC)
rep.result("satisfaction gap across 'what made job harder' answers", float(gm["mean"].iloc[-1] - gm["mean"].iloc[0]))
print(rep.count(), "figures so far")
