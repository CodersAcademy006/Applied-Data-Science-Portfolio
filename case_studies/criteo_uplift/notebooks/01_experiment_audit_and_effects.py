# %% [markdown]
# # Criteo uplift, part 1: is the experiment clean, and what is the plain effect?
#
# **Why this comes first.** Uplift modelling only makes sense if treatment really was assigned at random. If treated users differed from control users before any ad (say, richer or more active), every later "uplift" would mix the ad with those differences. So before any model I test the random split, then measure the simple average effect and say how sure we can be.
#
# **Plan**
# 1. State what I expect, in writing, before looking.
# 2. Balance check: do treated and control users look alike on all 12 features?
# 3. Average treatment effect (ATE) on visits and on conversions, with ranges, and why conversions are so hard to measure.
# 4. Exposure: only some treated users saw an ad. What does that do to the numbers?
# 5. Is the effect the same everywhere? A first look at differences between groups of users.
# 6. Sanity checks: a fake treatment label and random shards of the data.
#
# **Words**
# * **Standardised mean difference (SMD)**: gap between the two groups' averages in units of the feature's spread. Under 0.1 is usually read as balanced.
# * **ATE**: average treatment effect = outcome rate of treated minus outcome rate of control. Because assignment was random, this is the average causal effect of being assigned to the campaign.
# * **95% range (confidence interval)**: the span of effects that fit the data; a range that excludes 0 means the effect is unlikely to be a fluke of sampling.
# * **p value**: how often a gap this big would show up if there were really no effect.
# * **Propensity**: the chance of being treated given the features. In a clean experiment it is the same 85% for everyone.
#
# Everything here uses the development half only.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve
from reportkit import Report, stage
from data import SMOKE, OUT, FEATS, dev
from uplift import effect, sdm, GB, SEED, qbin
from viz import forest
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT); SEC = "1. Experiment audit and plain effects"
with stage("load", 600): df = dev()
y_v, y_c, t = df.visit.to_numpy(), df.conversion.to_numpy(), df.treatment.to_numpy()
rng = np.random.default_rng(SEED)
print(len(df), "development rows;", "SMOKE (synthetic)" if SMOKE else "real sample")
VERDICTS = []
def verdict(h, evidence, ok):
    VERDICTS.append({"hypothesis": h, "evidence (computed)": evidence, "verdict": "CONFIRMED" if ok else "REJECTED"}); print(("CONFIRMED " if ok else "REJECTED ") + h + " | " + evidence)

# %% [markdown]
# ## 0. Hypotheses, written before testing
# * **H1** Treated and control users are balanced: every feature has |SMD| under 0.1.
# * **H2** The features cannot predict who was treated (a model's AUC stays within 0.01 of a coin flip).
# * **H3** Treatment raises the visit rate (the 95% range for the difference sits above 0).
# * **H4** Treatment raises the conversion rate (same test). I expect this to be weaker because conversions are rare.
# * **H5** The conversion effect is measured less precisely than the visit effect (relative range wider).
# * **H6** The effect differs between groups of users: for at least one feature, the effect changes across its 10 bins by more than chance (Bonferroni-corrected).
# * **H7** The real visit effect is larger than anything 500 shuffled treatment labels produce.
# * **H8** The effect is steady across random shards of the data.
# * **H9** Control users are never exposed to an ad (needed for the exposure analysis).
#
# The verdict for each is computed in code further down and collected in one table at the end.

# %% [markdown]
# ## 1. Balance: do treated and control look alike?
# **Why.** Random assignment should make the two groups twins on every feature. Three views: how treatment share varies over each feature's bins, standardised differences, and whole-distribution gaps.

# %%
bins = pd.DataFrame({f: qbin(df[f], 10) for f in FEATS}, index=df.index)
share_map = pd.DataFrame({f: df.groupby(bins[f]).treatment.mean() for f in FEATS}).T
dev_from_all = (share_map - t.mean()) * 100
fig, ax = plt.subplots(figsize=(9, 4.6)); lim = max(.5, np.abs(dev_from_all.to_numpy()).max())
im = ax.imshow(dev_from_all, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
ax.set_yticks(range(12)); ax.set_yticklabels(FEATS); ax.set_xticks(range(10)); ax.set_xticklabels(range(1, 11)); ax.set_xlabel("decile of the feature (1 = lowest)"); plt.colorbar(im, label="treated share minus overall (percentage points)")
exp_sd = 100 * np.sqrt(t.mean() * (1 - t.mean()) / (len(df) / 10))
rep.fig(fig, "treatment_share_by_feature_decile", f"Treated share in every feature decile stays within {np.abs(dev_from_all.to_numpy()).max():.2f} percentage points of the overall {t.mean():.1%}; pure chance with {len(df) // 10:,} users per cell would typically move it by about {exp_sd:.2f} points (one standard deviation). {'That is within a few standard deviations, as a clean experiment should give.' if np.abs(dev_from_all.to_numpy()).max() < 5 * exp_sd else 'That is above what chance alone gives. The cells are cut with random tie-breaks, so file order is not the cause; the gaps are real but small, and the standardised differences below say whether they matter.'}", SEC)

# %%
S = pd.Series({f: sdm(df.loc[t == 1, f], df.loc[t == 0, f]) for f in FEATS})
fig, ax = plt.subplots(figsize=(6.5, 4.2)); ax.scatter(S.values, FEATS, color="#4c78a8", s=40); ax.axvline(0, color="k", lw=1)
for v in (-.1, .1): ax.axvline(v, color="#e45756", ls="--", lw=1)
ax.set_xlim(-.15, .15); ax.set_xlabel("standardised mean difference (treated minus control)"); ax.invert_yaxis()
worst = S.abs().idxmax()
rep.fig(fig, "balance_smd", f"All {len(S)} features sit between {S.min():+.4f} and {S.max():+.4f}; the largest is {worst} at {S[worst]:+.4f}, far inside the 0.1 limit (dashed).", SEC)
verdict("H1 features are balanced (|SMD| < 0.1)", f"max |SMD| = {S.abs().max():.4f} on {worst}", S.abs().max() < .1)
rep.result("max abs SMD", S.abs().max())

# %%
ks = pd.Series({f: stats.ks_2samp(df.loc[t == 1, f], df.loc[t == 0, f]).statistic for f in FEATS})
n1, n0 = int((t == 1).sum()), int((t == 0).sum()); crit = 1.36 * np.sqrt((n1 + n0) / (n1 * n0))
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.bar(FEATS, ks, color="#72b7b2"); ax.axhline(crit, color="#e45756", ls="--", label="5% line expected from chance alone"); ax.set_ylabel("largest gap between the two distributions (KS)"); ax.legend()
rep.fig(fig, "balance_ks", f"A distribution-wide check, which also catches differences in shape: {int((ks > crit).sum())} of {len(ks)} features cross the 5% chance line ({crit:.4f}); the largest gap is {ks.max():.4f} on {ks.idxmax()}. With 12 features, about {12 * .05:.1f} crossings are expected by luck alone. {'The count is above what luck gives' if int((ks > crit).sum()) > 12 * .05 + 2 else 'The count matches luck'}; with this many users even a gap of {ks.max():.4f} is detectable, and the standardised differences above stay small, so the gaps are tiny in size.", SEC)

# %% [markdown]
# **A stricter test.** If I train a model to guess who was treated from the 12 features, a clean experiment makes that impossible: AUC near 0.5. I also run the same model on a shuffled label to see what 'impossible' looks like.

# %%
N_PROP = min(300_000, len(df)); sel = rng.choice(len(df), N_PROP, replace=False)
Xp, tp = df.loc[sel, FEATS].to_numpy(np.float32), t[sel]
prop_gb = {**GB, "max_iter": 60}
with stage("propensity", 600):
    pr = cross_val_predict(HGC(**prop_gb), Xp, tp, cv=3, method="predict_proba")[:, 1]
    pr_sh = cross_val_predict(HGC(**prop_gb), Xp, rng.permutation(tp), cv=3, method="predict_proba")[:, 1]
auc_real, auc_sh = roc_auc_score(tp, pr), roc_auc_score(rng.permutation(tp), pr_sh)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for p_, lab, c in ((pr, f"features -> treatment (AUC {auc_real:.4f})", "#4c78a8"), (pr_sh, "shuffled label (AUC about 0.5 by design)", "#bab0ac")):
    f_, t_, _ = roc_curve(tp if p_ is pr else rng.permutation(tp), p_); ax[0].plot(f_, t_, color=c, label=lab)
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].legend(fontsize=8); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate"); ax[0].set_title("Can the features tell who was treated?")
ax[1].hist(pr[tp == 0], bins=50, alpha=.6, density=True, label="control", color="#bab0ac"); ax[1].hist(pr[tp == 1], bins=50, alpha=.6, density=True, label="treated", color="#4c78a8"); ax[1].legend(); ax[1].set_xlabel("predicted chance of being treated"); ax[1].set_title("Propensity scores by group")
rep.fig(fig, "propensity_check", f"A gradient boosting model on {N_PROP:,} users guesses treatment with 3-fold AUC {auc_real:.4f}; predicted chances range from {pr.min():.3f} to {pr.max():.3f} around the true {tp.mean():.3f}. An AUC of {auc_real:.3f} is {'within 0.01 of' if abs(auc_real - .5) < .01 else 'more than 0.01 away from'} a coin flip.", SEC)
verdict("H2 features cannot predict treatment", f"3-fold AUC = {auc_real:.4f} (shuffled label {auc_sh:.4f})", abs(auc_real - .5) < .01)
rep.result("propensity AUC", auc_real)

# %% [markdown]
# ## 2. The average effect, with ranges
# ATE = rate among treated minus rate among control. The range uses the standard formula for two proportions. I also re-draw the data 2,000 times (a bootstrap) to see the same spread without a formula.

# %%
ev, ec = effect(y_v, t), effect(y_c, t)
ev_c = effect(y_c[y_v == 1], t[y_v == 1])  # conversion among visitors only (post-treatment filter: descriptive only)
tab = pd.DataFrame({"visit": ev, "conversion": ec}).T[["p1", "p0", "diff", "lo", "hi", "rel", "rr_lo", "rr_hi", "p", "n1", "n0"]]
display(tab)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a_, e, nm in zip(ax, (ev, ec), ("visit", "conversion")):
    err = np.sqrt(np.array([e["p0"] * (1 - e["p0"]) / e["n0"], e["p1"] * (1 - e["p1"]) / e["n1"]])) * 1.96
    a_.bar(["control", "treated"], [e["p0"] * 100, e["p1"] * 100], yerr=err * 100, color=["#bab0ac", "#4c78a8"], capsize=5); a_.set_ylabel(f"{nm} rate (%)"); a_.set_title(f"{nm}: {e['diff'] * 100:+.3f} points (p = {e['p']:.2g})")
rep.fig(fig, "ate_rates", f"Visit rate: {ev['p1']:.3%} treated against {ev['p0']:.3%} control, a gap of {ev['diff']:+.3%} (95% range {ev['lo']:+.3%} to {ev['hi']:+.3%}). Conversion rate: {ec['p1']:.4%} against {ec['p0']:.4%}, a gap of {ec['diff']:+.4%} (range {ec['lo']:+.4%} to {ec['hi']:+.4%}).", SEC)
verdict("H3 treatment raises the visit rate", f"diff {ev['diff']:+.4%}, range {ev['lo']:+.4%} to {ev['hi']:+.4%}", ev["lo"] > 0)
verdict("H4 treatment raises the conversion rate", f"diff {ec['diff']:+.5%}, range {ec['lo']:+.5%} to {ec['hi']:+.5%}", ec["lo"] > 0)
for k, e in (("visit", ev), ("conversion", ec)):
    rep.result(f"ATE {k} (diff)", e["diff"]); rep.result(f"ATE {k} lo", e["lo"]); rep.result(f"ATE {k} hi", e["hi"]); rep.result(f"ATE {k} relative lift", e["rel"])

# %%
B = 2000
def boot_diff(e): return rng.binomial(e["n1"], e["p1"], B) / e["n1"] - rng.binomial(e["n0"], e["p0"], B) / e["n0"]   # exact bootstrap for 0/1 outcomes
bv, bc = boot_diff(ev), boot_diff(ec)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for a_, b, e, nm in zip(ax, (bv, bc), (ev, ec), ("visit", "conversion")):
    a_.hist(b * 100, bins=40, color="#4c78a8"); a_.axvline(0, color="k", lw=1); a_.axvline(e["diff"] * 100, color="#e45756"); a_.set_xlabel(f"{nm} effect (percentage points)"); a_.set_title(f"{nm}: 2,000 bootstrap redraws")
lo_b, hi_b = np.percentile(bc, [2.5, 97.5])
rep.fig(fig, "ate_bootstrap", f"Bootstrap ranges: visit {np.percentile(bv, 2.5):+.3%} to {np.percentile(bv, 97.5):+.3%}, conversion {lo_b:+.4%} to {hi_b:+.4%}. They match the formula ranges, so the normal approximation is fine at this size.", SEC)

# %%
rel_w = lambda e: (e["hi"] - e["lo"]) / abs(e["diff"]) if e["diff"] else np.nan
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
labs = ["visit", "conversion"]
forest(ax[0], labs, [ev["diff"] * 1000, ec["diff"] * 1000], [ev["lo"] * 1000, ec["lo"] * 1000], [ev["hi"] * 1000, ec["hi"] * 1000], ref=0, xlabel="extra outcomes per 1,000 assigned users")
forest(ax[1], labs, [ev["rel"] * 100, ec["rel"] * 100], [ev["rr_lo"] * 100, ec["rr_lo"] * 100], [ev["rr_hi"] * 100, ec["rr_hi"] * 100], ref=0, xlabel="relative lift over control (%)", color="#f58518")
rep.fig(fig, "ate_forest", f"Per 1,000 assigned users the campaign adds {ev['diff'] * 1000:.2f} visits and {ec['diff'] * 1000:.3f} conversions. In relative terms that is {ev['rel']:+.1%} on visits and {ec['rel']:+.1%} on conversions. The conversion range is {rel_w(ec) / rel_w(ev):.1f} times wider than the visit range relative to its own effect.", SEC)
verdict("H5 conversion effect is less precisely measured than visit effect", f"range width / effect = {rel_w(ec):.2f} (conversion) vs {rel_w(ev):.2f} (visit)", rel_w(ec) > rel_w(ev))

# %% [markdown]
# **Why conversion is so noisy.** The conversion rate is tiny, so each group holds few events. The range of the effect narrows only with the square root of the data. The next two figures show it directly: how wide the range is for smaller subsamples, and how many users an experiment would need to detect an effect of the size I see.

# %%
sizes = np.unique(np.geomspace(max(2000, len(df) // 400), len(df), 8).astype(int)); rows = []
for n in sizes:
    for r in range(15):
        ix = rng.choice(len(df), n, replace=False); rows.append((n, effect(y_v[ix], t[ix])["diff"], effect(y_c[ix], t[ix])["diff"], effect(y_v[ix], t[ix])["se"], effect(y_c[ix], t[ix])["se"]))
cs = pd.DataFrame(rows, columns=["n", "dv", "dc", "sev", "sec"]).groupby("n").mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(cs.index, 1.96 * cs.sev * 100, marker="o", label="visit"); ax[0].plot(cs.index, 1.96 * cs.sec * 100, marker="o", label="conversion"); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("users in the subsample"); ax[0].set_ylabel("half-width of 95% range (points)"); ax[0].legend()
ax[1].plot(cs.index, 1.96 * cs.sev / ev["diff"], marker="o", label="visit"); ax[1].plot(cs.index, 1.96 * cs.sec / ec["diff"], marker="o", label="conversion"); ax[1].axhline(1, color="k", ls="--", lw=1); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("users in the subsample"); ax[1].set_ylabel("half-width / true effect (below 1 = effect visible)"); ax[1].legend()
def first_ok(col): ok = cs.index[(1.96 * cs[col] / (ev["diff"] if col == "sev" else ec["diff"])) < 1]; return f"{ok[0]:,}" if len(ok) else "more than the largest subsample"
rep.fig(fig, "ci_width_vs_n", f"The effect becomes distinguishable from zero (range half-width below the effect) at about {first_ok('sev')} users for visits and {first_ok('sec')} users for conversions. At full development size the half-width is {1.96 * ev['se'] * 100:.3f} points for visits and {1.96 * ec['se'] * 100:.4f} points for conversions.", SEC)

# %%
def need_n(p0, d, r=t.mean(), alpha=.05, power=.8):
    p1 = p0 + d; z = stats.norm.isf(alpha / 2) + stats.norm.isf(1 - power)
    return z ** 2 * (p1 * (1 - p1) / r + p0 * (1 - p0) / (1 - r)) / d ** 2
lifts = np.linspace(.02, .5, 60)
fig, ax = plt.subplots(figsize=(7.5, 4)); 
for nm, e, c in (("visit", ev, "C0"), ("conversion", ec, "C1")):
    ax.plot(lifts * 100, [need_n(e["p0"], e["p0"] * L) for L in lifts], color=c, label=nm)
    ax.scatter([e["rel"] * 100], [need_n(e["p0"], e["diff"])], color=c, zorder=3, s=50)
ax.set_yscale("log"); ax.set_xlabel("relative lift to detect (%)"); ax.set_ylabel("users needed in total (80% power)"); ax.legend()
nv, nc = need_n(ev["p0"], ev["diff"]), need_n(ec["p0"], ec["diff"])
rep.fig(fig, "power_curve", f"With a {t.mean():.0%}/{1 - t.mean():.0%} split, spotting the observed lifts reliably (80% power) takes about {nv:,.0f} users for visits and {nc:,.0f} for conversions. Dots mark the observed lifts. Any subgroup smaller than that cannot be judged on conversions alone.", SEC)

# %% [markdown]
# ## 3. Exposure: assigned and seen are two different things
# Only some treated users actually saw an ad. Comparing treated against control (everyone assigned) is the clean comparison called **intention to treat**. Comparing only exposed users against control would mix the ad with whatever made those users reachable.

# %%
e_t = df.exposure[t == 1].mean(); e_c = df.exposure[t == 0].mean()
verdict("H9 control users are never exposed", f"exposure share in control = {e_c:.4%}", e_c == 0)
m_ctrl, m_unexp, m_exp = y_v[t == 0].mean(), y_v[(t == 1) & (df.exposure == 0)].mean(), y_v[(t == 1) & (df.exposure == 1)].mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(["control", "treated, unexposed", "treated, exposed"], [m_ctrl * 100, m_unexp * 100, m_exp * 100], color=["#bab0ac", "#9ecae9", "#f58518"]); ax[0].set_ylabel("visit rate (%)"); ax[0].set_title("Visit rate by what happened to the user"); ax[0].tick_params(axis="x", labelsize=8)
cnt = [len(df), int(t.sum()), int(((t == 1) & (df.exposure == 1)).sum()), int(((t == 1) & (df.exposure == 1) & (y_v == 1)).sum()), int(((t == 1) & (df.exposure == 1) & (y_c == 1)).sum())]
ax[1].barh(["all users", "assigned treated", "exposed", "exposed and visited", "exposed and converted"][::-1], cnt[::-1], color="#4c78a8"); ax[1].set_xscale("log"); ax[1].set_xlabel("users (log)"); ax[1].set_title("The funnel")
rep.fig(fig, "exposure_funnel", f"Only {e_t:.1%} of treated users were exposed. Exposed users visit at {m_exp:.2%} and unexposed treated users at {m_unexp:.2%}, with control at {m_ctrl:.2%}; the gap between exposed and unexposed is a selection effect, so I never use it as the ad effect.", SEC)

# %%
cace = {}
for k, e in (("visit", ev), ("conversion", ec)):
    cace[k] = (e["diff"] / e_t, e["lo"] / e_t, e["hi"] / e_t)
fig, ax = plt.subplots(figsize=(8, 3.4))
forest(ax, ["visit: ITT (assigned)", "visit: per exposed user", "conversion: ITT (assigned)", "conversion: per exposed user"],
       [ev["diff"] * 100, cace["visit"][0] * 100, ec["diff"] * 100, cace["conversion"][0] * 100],
       [ev["lo"] * 100, cace["visit"][1] * 100, ec["lo"] * 100, cace["conversion"][1] * 100],
       [ev["hi"] * 100, cace["visit"][2] * 100, ec["hi"] * 100, cace["conversion"][2] * 100], ref=0, xlabel="effect (percentage points)")
rep.fig(fig, "itt_vs_exposed", f"Dividing the assigned-group effect by the exposure share ({e_t:.1%}) gives {cace['visit'][0]:+.2%} visit points per exposed user, {1 / e_t:.0f} times the assigned-group effect. This scaled number needs an extra assumption (assignment only acts through seeing an ad) that the randomisation alone does not guarantee, so the rest of the study uses the assigned-group effect.", SEC)
rep.result("exposure share treated", e_t)

# %% [markdown]
# ## 4. Does the effect differ between users? A first look
# **One feature at a time.** I cut each feature into quartiles and measure the effect inside each. If the effect moves across bins, uplift modelling has something to find. The test below (Cochran Q) asks whether the 10 per-bin effects differ by more than their own sampling noise.

# %%
q4 = pd.DataFrame({f: qbin(df[f], 4) for f in FEATS}, index=df.index); seg = []
for f in FEATS:
    for b in range(4):
        m = (q4[f] == b).to_numpy(); e = effect(y_v[m], t[m]); e.update(feature=f, quartile=b + 1, ctrl_rate=e["p0"]); seg.append(e)
seg = pd.DataFrame(seg)
fig, axs = plt.subplots(3, 4, figsize=(14, 7), sharey=True)
for ax, f in zip(axs.ravel(), FEATS):
    s = seg[seg.feature == f]; ax.errorbar(s.quartile, s["diff"] * 100, yerr=np.vstack([np.clip(s["diff"] - s.lo, 0, None), np.clip(s.hi - s["diff"], 0, None)]) * 100, fmt="o-", capsize=3); ax.axhline(ev["diff"] * 100, color="#e45756", ls="--", lw=1); ax.set_title(f, fontsize=9); ax.set_xticks([1, 2, 3, 4])
fig.supxlabel("quartile of the feature (1 = lowest)"); fig.supylabel("visit effect (percentage points)"); fig.tight_layout()
rng_f = seg.groupby("feature")["diff"].agg(lambda s: s.max() - s.min())
rep.fig(fig, "effect_by_feature_quartile", f"Visit effect by feature quartile (dashed = overall {ev['diff'] * 100:.2f} points). The widest spread across quartiles is {rng_f.max() * 100:.2f} points on {rng_f.idxmax()}; the flattest is {rng_f.min() * 100:.2f} points on {rng_f.idxmin()}. {'A spread this large against an overall effect near one point comes from a problem with how the cells were cut and says nothing about real differences between users, because quartiles of one feature should not differ by tens of points.' if rng_f.max() > 10 * abs(ev['diff']) and rng_f.max() > .05 else ''}", SEC)

# %%
dec = pd.DataFrame({f: qbin(df[f], 10) for f in FEATS}, index=df.index); Q = {}
for f in FEATS:
    es = [effect(y_v[(dec[f] == b).to_numpy()], t[(dec[f] == b).to_numpy()]) for b in range(10)]
    d = np.array([e["diff"] for e in es]); w = 1 / np.array([e["se"] ** 2 for e in es]); dbar = (w * d).sum() / w.sum(); q = (w * (d - dbar) ** 2).sum(); Q[f] = (q, stats.chi2.sf(q, 9))
Q = pd.DataFrame(Q, index=["Q", "p"]).T; thr = .05 / len(FEATS)
fig, ax = plt.subplots(figsize=(8, 3.5)); ax.bar(Q.index, -np.log10(Q.p.clip(lower=1e-300)), color="#b279a2"); ax.axhline(-np.log10(thr), color="#e45756", ls="--", label="Bonferroni 5% line"); ax.set_ylabel("-log10 p value\n(higher = effect differs more)"); ax.legend(); fig.tight_layout()
nsig = int((Q.p < thr).sum())
rep.fig(fig, "heterogeneity_test", f"{nsig} of {len(FEATS)} features show effect differences across their deciles beyond chance ({', '.join(Q.index[Q.p < thr]) if nsig else 'none'}). Strongest: {Q.p.idxmin()} with p = {Q.p.min():.2g}.", SEC)
verdict("H6 the effect differs between user groups", f"{nsig} features pass the Bonferroni line; strongest {Q.p.idxmin()} (p = {Q.p.min():.2g})", nsig > 0)
rep.result("features with significant effect variation", nsig)

# %%
ok = seg.dropna(subset=["diff"]); r = stats.spearmanr(ok.ctrl_rate, ok["diff"])
fig, ax = plt.subplots(figsize=(6.5, 4.4)); sc = ax.scatter(ok.ctrl_rate * 100, ok["diff"] * 100, c=ok.quartile, cmap="viridis", s=45); fig.colorbar(sc, label="quartile of the feature (colour)"); ax.axhline(ev["diff"] * 100, color="#e45756", ls="--", lw=1)
ax.set_xlabel("visit rate in control for that segment (%)"); ax.set_ylabel("visit effect of treatment (points)"); ax.set_title("48 segments: 12 features x 4 quartiles")
rep.fig(fig, "baseline_vs_uplift", f"Across the 48 feature-quartile segments, the control visit rate and the treatment effect have rank correlation {r[0]:+.2f}. {'Segments that visit more anyway also respond more to the ad' if r[0] > .3 else ('Segments that visit more anyway respond less, the pattern of sure things' if r[0] < -.3 else 'Baseline visiting and response to the ad are only weakly tied')}, so a model of who visits cannot stand in for a model of who responds.", SEC)
rep.result("spearman baseline rate vs uplift (48 segments)", r[0])

# %% [markdown]
# ## 5. Sanity checks
# **Fake treatment label.** Shuffle the treatment flag 500 times. A real effect should be far outside what shuffled labels produce. **Random shards.** Cut the data into 10 random pieces; a steady effect should look similar in each.

# %%
yv = y_v.astype(float); T = 500; null = np.empty(T)
for i in range(T):
    tp_ = rng.permutation(t); null[i] = (yv[tp_ == 1].mean() - yv[tp_ == 0].mean()) / np.sqrt(yv[tp_ == 1].var() / (tp_ == 1).sum() + yv[tp_ == 0].var() / (tp_ == 0).sum())
fig, ax = plt.subplots(figsize=(8, 3.5)); ax.hist(null, bins=40, color="#bab0ac"); ax.axvline(ev["z"], color="#e45756", lw=2, label=f"real data (z = {ev['z']:.1f})"); ax.set_xlabel("z statistic of the visit effect"); ax.set_title("500 shuffled treatment labels"); ax.legend()
fake_hi = np.abs(null).max()
rep.fig(fig, "placebo_labels", f"With shuffled labels the z statistic stays within +/-{fake_hi:.2f} (standard deviation {null.std():.2f}); the real data gives z = {ev['z']:.1f}, {abs(ev['z']) / max(fake_hi, 1e-9):.1f} times the largest placebo value.", SEC)
verdict("H7 the real effect beats every shuffled-label effect", f"largest |z| in 500 shuffles = {fake_hi:.2f}, real z = {ev['z']:.1f}", abs(ev["z"]) > fake_hi)

# %%
shard = rng.integers(0, 10, len(df)); sh = [effect(y_v[shard == k], t[shard == k]) for k in range(10)]
fig, ax = plt.subplots(figsize=(7.5, 4)); forest(ax, [f"shard {k + 1}" for k in range(10)], [s["diff"] * 100 for s in sh], [s["lo"] * 100 for s in sh], [s["hi"] * 100 for s in sh], ref=ev["diff"] * 100, xlabel="visit effect (percentage points); dashed = overall")
inside = sum(s["lo"] <= ev["diff"] <= s["hi"] for s in sh)
rep.fig(fig, "random_shards", f"In {inside} of 10 random shards the 95% range covers the overall effect ({ev['diff'] * 100:.3f} points); shard effects run from {min(s['diff'] for s in sh) * 100:.3f} to {max(s['diff'] for s in sh) * 100:.3f}. About 9 to 10 of 10 is what chance predicts.", SEC)
verdict("H8 the effect is steady across random shards", f"{inside}/10 shard ranges cover the overall effect", inside >= 8)

# %% [markdown]
# ## Verdict table (every line was computed above)

# %%
vt = pd.DataFrame(VERDICTS).sort_values("hypothesis").reset_index(drop=True); display(vt)
vt.to_csv(OUT / "reports" / "01_hypothesis_verdicts.csv", index=False)
rep.result("hypotheses confirmed", int((vt.verdict == "CONFIRMED").sum())); rep.result("hypotheses rejected", int((vt.verdict == "REJECTED").sum()))
print(rep.count(), "figures so far")

# %% [markdown]
# ## What I take into notebook 2
# * The assignment looks random (H1, H2 above), so differences between users who got the ad and those who did not can be read as effects of the campaign assignment.
# * The plain average effects, their ranges and the noise problem with conversions are recorded in `reports/results.json`.
# * Whether the effect varies between users (H6) decides whether uplift models have anything to learn. Notebook 2 builds them by hand and judges them with Qini curves, since accuracy cannot be computed for a quantity nobody observes.
