# %% [markdown]
# # Stack Overflow Developer Survey, part 1: clean the pay data, measure who answers, explore
#
# Part 0 listed what looked odd. Here each oddity becomes a counted rule, and then I ask the question a survey analyst must ask before trusting any average: **who answered, and do they look like everyone?**
#
# **Plan**
# 1. **Cleaning rules**, each logged with the rows it removes.
# 2. **Currency and outliers**: is the dollar column trustworthy, and which pay figures are slips?
# 3. **Response bias**: only some people give a pay figure. I model who, build weights that give the quiet people a louder voice, and see how much the answers move.
# 4. **Multi-select questions**: which languages, databases and roles people tick, which go together, and why a raw "Rust developers earn more" is risky.
# 5. **Hypotheses written first, verdicts computed after.**
#
# **Words I use**
# * **Response bias**: the people who answer a question differ from those who do not, so the average of answers is not the average of everyone.
# * **Inverse-probability weight**: if a kind of person answers only 25% of the time, each answering person of that kind counts as 4 people. The weight is 1 divided by the chance of answering.
# * **Effective sample size (Kish)**: weights make the sample "smaller" in terms of information. This number says how many equally weighted people the weighted sample is worth.
# * **Robust z-score**: how far a value is from the middle of its group, measured with the median and the median absolute deviation, so a few giant values do not hide themselves.
# * **Lift**: how much more often two things happen together than chance would give. 1 means no link.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, survey as S
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 80)
sns.set_palette("deep")
rep = Report("/tmp/so_smoke" if D.SMOKE else PROJ); SEED = 42
SEC = "01 Cleaning, response bias and EDA"
pct = lambda x: f"{100 * x:.0f}%"
def verdict(tag, ok, text): display(Markdown(f"**{tag}: {'confirmed' if ok else 'not confirmed'}.** {text}"))
with stage("load", 600): raw, d = D.load_prepared()
dev_all, _exam_unused = D.split(d)           # all exploring below uses dev rows only; the exam rows stay sealed until notebook 03
print(len(d), "rows;", len(dev_all), "in dev")

# %% [markdown]
# ## 1. Cleaning rules, each with a row count
# **Why:** pay answers are typed by hand. Every rule below has a stated reason, and every rule logs how many people it removes, so nothing disappears silently. I clean on all rows here for counting; every later modelling step then uses only the dev rows.

# %%
t_all, log = D.pay_table(d)
display(log)
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.barh(log.step[::-1], log.rows_left[::-1], color="#4c72b0")
for i, v in enumerate(log.rows_left[::-1]): ax.text(v, i, f" {v:,}", va="center")
ax.set_xlabel("rows left"); ax.set_title("Rows left after each cleaning rule")
n0, n1 = log.rows_left.iloc[0], log.rows_left.iloc[-1]; big = log.assign(drop=-log.rows_left.diff()).iloc[1:].sort_values("drop").iloc[-1]
rep.fig(fig, "cleaning_log", f"Of {n0:,} responses, {n1:,} ({pct(n1 / n0)}) end up with a usable job pay figure. The biggest single loss is the rule '{big.step}', which removes {int(big['drop']):,} rows. The rules after it remove only {int(log.rows_left.iloc[2] - n1):,} more.", SEC)
rep.result("usable pay rows (all, before split)", int(n1)); rep.result("usable pay rows share of responses %", round(100 * n1 / n0, 1))

# %% [markdown]
# ## 2. Currency: can I trust the dollar column?
# **Why:** Stack Overflow converts every typed amount into dollars. If the conversion is one fixed rate per currency, I can use it. If not, the dollar column carries errors I must find. Part 0 found a few rows off the fixed-rate line, so the question now is whether any survive my pay-floor rule.

# %%
xr, g = D.fx_audit(t_all)
left_off = int(xr.off.sum())
display(g.head(8))
fig, ax = plt.subplots(figsize=(8.5, 3.6)); gg = g.head(12)
ax.bar(gg.index, gg.off_share * 100, color="#c44e52"); ax.set_ylabel("% of rows off the currency's rate"); ax.set_title("After cleaning: rows off the fixed conversion rate")
rep.fig(fig, "fx_after_cleaning", f"After the pay-floor rule, {left_off} of {len(xr):,} rows ({100 * left_off / max(len(xr), 1):.2f}%) still sit more than 2% away from their currency's rate. That is small enough that I keep the dollar column as the target and report this count instead of re-converting.", SEC)
rep.result("rows off fixed rate after cleaning", left_off)

# %% [markdown]
# ## 3. Outliers inside each country
# **Why:** 90,000 dollars is normal in one country and a slip in another. So I compare each person to their own country, using the robust z-score, and only in countries with at least 15 people. I flag but do not delete: notebook 02 tests whether removing them helps a model.

# %%
t_all["outlier"] = D.country_outlier_flag(t_all)
t = t_all[~D.is_exam(t_all.resp.values)].copy()     # dev rows only from here on
print(f"dev pay rows: {len(t):,}; flagged as country outliers: {int(t.outlier.sum())} ({100 * t.outlier.mean():.1f}%)")
top = t.country.value_counts().head(12).index
fig, ax = plt.subplots(figsize=(10, 4.4)); sub = t[t.country.isin(top)]
sns.stripplot(data=sub[~sub.outlier], x="country", y="ly", order=top, size=1.8, alpha=.35, ax=ax, color="#4c72b0")
ax.scatter([list(top).index(c) for c in sub[sub.outlier].country], sub[sub.outlier].ly, s=14, color="#c44e52", label="flagged", zorder=3)
ax.tick_params(axis="x", rotation=45); ax.set_ylabel("log of yearly pay in USD"); ax.legend(); ax.set_title("Pay inside each country, with flagged outliers")
rep.fig(fig, "country_outliers", f"{int(t.outlier.sum())} dev rows ({100 * t.outlier.mean():.1f}%) are flagged as more than 3.5 robust z-scores away from their country's middle. The flagged rows sit at both ends, so they look like slips in both directions (extra zeros and missing zeros).", SEC)
rep.result("outlier share % (dev)", round(100 * t.outlier.mean(), 2))

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
axs[0].hist(t.usd.clip(upper=400000), bins=60, color="#dd8452"); axs[0].set_xlabel("yearly pay in USD (capped at 400,000 for display)"); axs[0].set_title("Dollars"); axs[0].set_ylabel("people"); axs[0].xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
axs[1].hist(t.ly, bins=60, color="#4c72b0"); axs[1].set_xlabel("log of yearly pay"); axs[1].set_title("Log of dollars")
sk0, sk1 = stats.skew(t.usd), stats.skew(t.ly)
rep.fig(fig, "pay_log_scale", f"Skew (0 means symmetric) is {sk0:.1f} for pay in dollars and {sk1:.1f} on the log scale, so the log scale is {'closer to symmetric' if abs(sk1) < abs(sk0) else 'no more symmetric'}. I model log pay, so a 10% raise counts the same for a 40k and a 160k earner. Errors then read as percentages.", SEC)

# %%
r5 = lambda s, m: float((s.round() % m == 0).mean())
raw_comp = t.comp
fig, ax = plt.subplots(figsize=(8, 3.6)); bars = {"multiple of 1,000": r5(raw_comp, 1000), "multiple of 5,000": r5(raw_comp, 5000), "multiple of 10,000": r5(raw_comp, 10000)}
exp_ = {"multiple of 1,000": 1 / 1000, "multiple of 5,000": 1 / 5000, "multiple of 10,000": 1 / 10000}
x = np.arange(3); ax.bar(x - .2, list(bars.values()), .4, label="in the data", color="#4c72b0"); ax.bar(x + .2, list(exp_.values()), .4, label="if digits were random", color="#bbb")
ax.set_xticks(x); ax.set_xticklabels(bars.keys()); ax.set_ylabel("share of typed pay figures"); ax.legend(); ax.set_title("Round-number pay")
rep.fig(fig, "pay_heaping", f"{pct(bars['multiple of 1,000'])} of typed pay figures are whole thousands and {pct(bars['multiple of 10,000'])} are multiples of 10,000, against {100/1000:.1f}% and {100/10000:.2f}% if the last digits were random. People round their pay, so pay is known only to about the nearest thousand, and a model should not chase exact values.", SEC)

# %% [markdown]
# ## 4. Response bias: who gives a pay figure?
# **Why:** only part of the employed respondents give pay. If that part is mostly senior, American, male people, then "the average developer's pay" is really "the average pay of those who tell". I check by modelling who answers from facts known for everybody.

# %%
emp = dev_all[dev_all.employed].copy()
p, coef, auc, w = S.response_model(emp)
emp["answered"] = S.answered_pay(emp).values; emp["p"] = p
print(f"employed in dev: {len(emp):,}; gave usable pay: {int(emp.answered.sum()):,} ({pct(emp.answered.mean())}); out-of-fold AUC {auc:.2f}")
rep.result("employed who gave pay %", round(100 * emp.answered.mean(), 1)); rep.result("response model AUC", round(auc, 3))
cn = emp.country.value_counts().head(15).index
rows = []
for c in cn:
    k, n = int(emp[emp.country == c].answered.sum()), int((emp.country == c).sum()); lo, hi = S.wilson(k, n); rows.append((c, k / n, lo, hi, n))
R = pd.DataFrame(rows, columns=["country", "rate", "lo", "hi", "n"]).sort_values("rate")
fig, ax = plt.subplots(figsize=(8.5, 4.6)); ax.errorbar(R.rate, range(len(R)), xerr=[np.clip(R.rate - R.lo, 0, None), np.clip(R.hi - R.rate, 0, None)], fmt="o", color="#4c72b0")
ax.set_yticks(range(len(R))); ax.set_yticklabels(R.country); ax.axvline(emp.answered.mean(), color="k", ls="--", lw=1); ax.set_xlabel("share of employed people who gave pay (95% range)"); ax.set_title("Pay response rate by country")
rep.fig(fig, "response_by_country", f"The pay response rate runs from {pct(R.rate.min())} in {R.country.iloc[0]} to {pct(R.rate.max())} in {R.country.iloc[-1]} (overall {pct(emp.answered.mean())}, dashed line). Ranges are wide for small countries, but the top and bottom differ by more than their ranges.", SEC)

# %%
emp["age_band"] = pd.cut(emp.age_mid, [0, 24, 34, 44, 54, 100], labels=["under 25", "25-34", "35-44", "45-54", "55+"])
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, col, title in zip(axs, ["age_band", "workset", "gender"], ["Age", "Work setting", "Gender"]):
    gm = emp.groupby(col, observed=True).answered.agg(["mean", "size"]); gm = gm[gm["size"] >= 30]
    ax.bar(gm.index.astype(str), gm["mean"], color="#55a868"); ax.set_title(title); ax.tick_params(axis="x", rotation=40); ax.axhline(emp.answered.mean(), color="k", ls="--", lw=1)
axs[0].set_ylabel("share giving pay")
gsz = emp.groupby("gender").answered.agg(["mean", "size"]); gm = gsz[gsz["size"] >= 30]["mean"]
rep.fig(fig, "response_by_group", f"Response rates by group: {pct(emp.groupby('age_band', observed=True).answered.mean().min())} to {pct(emp.groupby('age_band', observed=True).answered.mean().max())} across age bands, and {pct(gm.min())} ({gm.idxmin()}) to {pct(gm.max())} ({gm.idxmax()}) across gender answers (groups under 30 people left out). Gaps like these decide who is over- or under-represented in any pay average.", SEC)

# %%
cf = coef[~coef.index.str.endswith("_missing")].sort_values(); sel = pd.concat([cf.head(7), cf.tail(7)])
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.barh(sel.index, sel.values, color=["#c44e52" if v < 0 else "#4c72b0" for v in sel.values])
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("effect on the log-odds of giving pay (inputs standardised)"); ax.set_title("What predicts giving a pay figure?")
mis = coef[coef.index.str.endswith("_missing")]
rep.fig(fig, "response_model_coefs", f"Held-out AUC is {auc:.2f} (0.5 would be a coin flip), so who answers is quite predictable. The strongest push up is '{cf.index[-1]}' and the strongest push down is '{cf.index[0]}'. Skipping other questions (the '_missing' flags, strongest {mis.abs().max():.2f}) also signals skipping pay: a quiet respondent is quiet everywhere.", SEC)

# %%
got = emp.answered == 1; wg = w[got]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6)); axs[0].hist(wg, bins=40, color="#8172b2"); axs[0].set_xlabel("weight (1 = an average respondent)"); axs[0].set_ylabel("people with pay"); axs[0].set_title("Inverse-probability weights")
ne = S.kish_n(wg); axs[1].bar(["people with pay", "effective sample size"], [len(wg), ne], color=["#4c72b0", "#dd8452"]); axs[1].set_title("What the weights cost")
rep.fig(fig, "weights", f"Weights run from {wg.min():.2f} to {wg.max():.2f} (capped at the 99th percentile). They keep {len(wg):,} people but make the sample worth {ne:,.0f} equally weighted people ({pct(ne / len(wg))}), the price of correcting for who answers.", SEC)
rep.result("effective sample size share of pay rows %", round(100 * ne / len(wg), 1))

# %% [markdown]
# ## 5. How much do the weights move the answers?
# **Why:** if weighting changes nothing, response bias on these variables is harmless and I can skip it. If it moves the medians a lot, it matters. I also try a second kind of weight, giving every top country the same weight, to show how much the "global median" is simply the mix of countries.

# %%
t = t.join(pd.Series(w, name="w_ipw"), how="left"); t["w_ipw"] = t.w_ipw.fillna(1.0)
top15 = t.country.value_counts().head(12).index; rows = []
for c in top15:
    s = t[t.country == c]; m0 = float(s.usd.median()); m1 = S.wmedian(s.usd, s.w_ipw); lo, hi = S.wmedian_ci(s.usd.values, s.w_ipw.values, 200)
    rows.append((c, m0, m1, lo, hi, len(s)))
W = pd.DataFrame(rows, columns=["country", "plain", "weighted", "lo", "hi", "n"]).sort_values("plain")
fig, ax = plt.subplots(figsize=(9, 4.6)); yy = np.arange(len(W))
ax.barh(yy + .2, W.plain, .4, label="plain median", color="#bbb"); ax.barh(yy - .2, W.weighted, .4, label="weighted median", color="#4c72b0", xerr=[np.clip(W.weighted - W.lo, 0, None), np.clip(W.hi - W.weighted, 0, None)])
ax.set_yticks(yy); ax.set_yticklabels(W.country); ax.set_xlabel("median yearly pay (USD)"); ax.legend(); ax.set_title("Median pay by country, plain and weighted")
inside = int(((W.plain >= W.lo) & (W.plain <= W.hi)).sum()); mx = (W.weighted / W.plain - 1).abs().max()
rep.fig(fig, "country_medians_weighted", f"Weighting moves country medians by at most {100 * mx:.0f}%, and the plain median lies inside the weighted 95% range in {inside} of {len(W)} countries. Inside a country the answering people are close enough to everyone that weights barely change the answer; what matters is the country mix (next chart).", SEC)
rep.result("max weighting shift of a country median %", round(100 * mx, 1))

# %%
bal = t[t.country.isin(top15)].copy(); cw = 1 / bal.groupby("country").usd.transform("size"); bal["w_bal"] = cw / cw.mean()
opts = {"plain": (t.usd, np.ones(len(t))), "weighted for who answers": (t.usd, t.w_ipw.values), "every top-12 country equal": (bal.usd, bal.w_bal.values)}
vals = {k: S.wmedian(a, b) for k, (a, b) in opts.items()}; cis = {k: S.wmedian_ci(a.values, np.asarray(b), 200) for k, (a, b) in opts.items()}
fig, ax = plt.subplots(figsize=(8, 3.6)); ks = list(vals); ax.bar(ks, [vals[k] for k in ks], yerr=[[max(vals[k] - cis[k][0], 0) for k in ks], [max(cis[k][1] - vals[k], 0) for k in ks]], color=["#bbb", "#4c72b0", "#55a868"], capsize=4)
ax.set_ylabel("median yearly pay (USD)"); ax.set_title("One 'global median', three weightings")
a, b, c3 = vals.values()
rep.fig(fig, "global_median_three_ways", f"The pooled median is {a:,.0f} dollars plain, {b:,.0f} weighted for who answers, and {c3:,.0f} when every top country counts equally. Weighting for answering moves it {100 * abs(b / a - 1):.1f}%, while equal country weight moves it {100 * abs(c3 / a - 1):.0f}%. The sample's country mix, not the answering pattern, drives the headline number.", SEC)
rep.result("global median plain", a); rep.result("global median country-equal", c3)

# %% [markdown]
# ## 6. Multi-select questions
# **Why:** languages, databases, clouds and roles are lists. I look at how common each option is, which go together, and whether an option's pay premium survives once I compare people within the same country.

# %%
lang_cols = [c for c in d.columns if c.startswith("lang_")]
ans = dev_all[lang_cols].notna().all(axis=1) if lang_cols else None
L = dev_all.loc[dev_all[lang_cols[0]].notna(), lang_cols]
prev = L.mean().sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh([D.LABELS[c] for c in prev.index][::-1], prev.values[::-1], color="#4c72b0")
ax.set_xlabel(f"share of the {len(L):,} people who answered the question"); ax.set_title("Languages used in the last year")
rep.fig(fig, "language_prevalence", f"{D.LABELS[prev.index[0]]} leads at {pct(prev.iloc[0])}, then {D.LABELS[prev.index[1]]} ({pct(prev.iloc[1])}) and {D.LABELS[prev.index[2]]} ({pct(prev.iloc[2])}). Shares are among people who answered; {pct(dev_all[lang_cols[0]].isna().mean())} of rows skipped the question and are not counted as 'uses nothing'.", SEC)

# %%
top12 = prev.head(12).index; Lt = L[top12]; pa = Lt.mean(); co = (Lt.T @ Lt) / len(Lt); lift = co / np.outer(pa, pa); np.fill_diagonal(lift.values, np.nan)
lift.index = lift.columns = [D.LABELS[c].split(" (")[0] for c in top12]
fig, ax = plt.subplots(figsize=(8, 6.4)); sns.heatmap(lift, annot=True, fmt=".1f", cmap="RdBu_r", center=1, ax=ax, cbar=False, annot_kws={"size": 7}); ax.set_title("Lift: do two languages go together more than chance?")
pos = lift.stack().sort_values(); hi, lo = pos.index[-1], pos.index[0]
rep.fig(fig, "language_lift", f"The most over-paired languages are {hi[0]} and {hi[1]} (lift {pos.iloc[-1]:.1f}); the most avoided pair is {lo[0]} and {lo[1]} (lift {pos.iloc[0]:.1f}). Lift above 1 means ticked together more than chance. These links are why a single language cannot be read alone in a model.", SEC)

# %%
t2 = t[t.n_lang.notna()].copy()
rho_raw = stats.spearmanr(t2.n_lang, t2.ly)[0]
t2["ly_c"] = t2.ly - t2.groupby("country").ly.transform("mean"); t2["nl_c"] = t2.n_lang - t2.groupby("country").n_lang.transform("mean")
rho_in = stats.spearmanr(t2.nl_c, t2.ly_c)[0]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
t2["nl_bin"] = pd.cut(t2.n_lang, [0, 2, 4, 6, 8, 11, 100]); gm = t2.groupby("nl_bin", observed=True).ly.agg(["mean", "sem", "size"])
axs[0].errorbar(range(len(gm)), gm["mean"], yerr=1.96 * gm["sem"], fmt="o-"); axs[0].set_xticks(range(len(gm))); axs[0].set_xticklabels([str(i) for i in gm.index], rotation=30); axs[0].set_xlabel("languages ticked"); axs[0].set_ylabel("mean log pay"); axs[0].set_title("All people")
gm2 = t2.groupby("nl_bin", observed=True).ly_c.agg(["mean", "sem"]); axs[1].errorbar(range(len(gm2)), gm2["mean"], yerr=1.96 * gm2["sem"], fmt="o-", color="#c44e52"); axs[1].set_xticks(range(len(gm2))); axs[1].set_xticklabels([str(i) for i in gm2.index], rotation=30); axs[1].set_xlabel("languages ticked"); axs[1].set_title("Compared inside own country")
rep.fig(fig, "language_count_pay", f"Rank correlation between languages ticked and pay is {rho_raw:.2f} overall and {rho_in:.2f} inside the same country ({'a clear positive link' if rho_raw > .1 else 'close to no link' if abs(rho_raw) < .1 else 'a clear negative link'} overall). {'It shrinks when country is held fixed, so part of it was about where people live.' if abs(rho_in) < abs(rho_raw) - 0.02 else 'It does not shrink inside countries.'}", SEC)
rep.result("rank corr pay vs languages ticked (raw)", float(rho_raw)); rep.result("rank corr pay vs languages ticked (inside country)", float(rho_in))

# %%
rows = []
for c in prev.index[:20]:
    u = t2[t2[c] == 1]; nu = t2[t2[c] == 0]
    if len(u) < 40 or len(nu) < 40: continue
    raw_p = u.ly.mean() - nu.ly.mean(); adj = u.ly_c.mean() - nu.ly_c.mean()
    se = np.sqrt(u.ly_c.var() / len(u) + nu.ly_c.var() / len(nu)); rows.append((D.LABELS[c].split(" (")[0], raw_p, adj, se, len(u)))
P = pd.DataFrame(rows, columns=["lang", "raw", "adj", "se", "n"]).sort_values("raw")
fig, ax = plt.subplots(figsize=(8.5, 5.4)); yy = np.arange(len(P)); ax.barh(yy + .2, P.raw, .4, color="#bbb", label="raw gap")
ax.barh(yy - .2, P.adj, .4, color="#4c72b0", label="inside own country", xerr=1.96 * P.se); ax.axvline(0, color="k", lw=.8)
ax.set_yticks(yy); ax.set_yticklabels(P.lang); ax.legend(); ax.set_xlabel("difference in mean log pay, users minus non-users"); ax.set_title("Language pay gaps: raw and inside country")
flip = int((np.sign(P.raw) != np.sign(P.adj)).sum()); shr = float(np.median(np.abs(P.adj) / np.abs(P.raw).clip(lower=1e-3)))
rep.fig(fig, "language_premium_raw_vs_adj", f"For {len(P)} languages with 40+ users and 40+ non-users the typical gap keeps {pct(min(shr, 9.99))} of its raw size after comparing inside countries, and {flip} languages change sign. A language that looks well paid may just be popular in rich countries.", SEC)

# %%
role_cols = [c for c in d.columns if c.startswith("role_")]
Rr = dev_all.loc[dev_all[role_cols[0]].notna(), role_cols].mean().sort_values(ascending=False).head(14)
fig, ax = plt.subplots(figsize=(8, 4.4)); ax.barh([D.LABELS[c] for c in Rr.index][::-1], Rr.values[::-1], color="#8172b2"); ax.set_xlabel("share of people who answered"); ax.set_title("Job roles ticked")
rep.fig(fig, "role_prevalence", f"'{D.LABELS[Rr.index[0]]}' is the most ticked role at {pct(Rr.iloc[0])}. Roles overlap (people tick about {dev_all[role_cols].sum(axis=1, min_count=1).mean():.1f} each), so each role is its own yes/no column and none is a mutually exclusive group.", SEC)

# %% [markdown]
# ## 7. Pay patterns
# **Why:** the basic shape of pay against experience, country, work setup and company size. Each chart shows ranges as well as averages.

# %%
t["exp_band"] = pd.cut(t.exp, [-1, 1, 3, 5, 8, 12, 17, 25, 60], labels=["0-1", "2-3", "4-5", "6-8", "9-12", "13-17", "18-25", "26+"])
gm = t.groupby("exp_band", observed=True).usd.agg(["median", "size", lambda s: s.quantile(.25), lambda s: s.quantile(.75)]); gm.columns = ["med", "n", "q1", "q3"]
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.plot(gm.index.astype(str), gm.med, "o-", color="#4c72b0"); ax.fill_between(range(len(gm)), gm.q1, gm.q3, alpha=.2, color="#4c72b0")
ax.set_xlabel("years of work experience"); ax.set_ylabel("yearly pay, USD (median, middle half shaded)"); ax.set_title("Pay by experience")
slope_early = (gm.med.iloc[3] - gm.med.iloc[0]) / gm.med.iloc[0]; slope_late = (gm.med.iloc[-1] - gm.med.iloc[-3]) / gm.med.iloc[-3]
rep.fig(fig, "pay_by_experience", f"The median grows {100 * slope_early:.0f}% from the 0-1 year band to the 6-8 band, but only {100 * slope_late:.0f}% from the 13-17 band to 26+. The shaded middle half is wide at every stage (at 9-12 years it spans {gm.q1.iloc[4]:,.0f} to {gm.q3.iloc[4]:,.0f}), so experience alone is a weak predictor.", SEC)

# %%
cm = t.groupby("country").usd.agg(["median", "size"]); cm = cm[cm["size"] >= 25].sort_values("median").tail(25)
fig, ax = plt.subplots(figsize=(8, 6.2)); ax.barh(cm.index, cm["median"], color="#4c72b0"); ax.set_xlabel("median yearly pay (USD), countries with 25+ people"); ax.set_title("Median pay by country")
tot_r2 = float(1 - ((t.ly - t.groupby("country").ly.transform("mean")) ** 2).sum() / ((t.ly - t.ly.mean()) ** 2).sum())
rep.fig(fig, "pay_by_country", f"The highest country median ({cm.index[-1]}, {cm['median'].iloc[-1]:,.0f}) is {cm['median'].iloc[-1] / cm['median'].iloc[0]:.1f} times the lowest shown ({cm.index[0]}). Country alone explains {pct(tot_r2)} of the spread in log pay, more than any other single column.", SEC)
rep.result("share of log-pay variance explained by country (dev, in-sample)", tot_r2)

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
t["cd"] = t.ly - t.groupby("country").ly.transform("mean")        # pay relative to own country
for ax, col, title in zip(axs, ["workset", "icpm", pd.cut(t.org, [0, 1.5, 20, 100, 1000, 10000, 1e9], labels=["solo", "<20", "20-99", "100-999", "1k-9.9k", "10k+"])], ["Work setting", "Role level", "Company size"]):
    key = col if not isinstance(col, str) else t[col]
    gm = t.groupby(key, observed=True).cd.agg(["mean", "sem", "size"]); gm = gm[gm["size"] >= 30]
    ax.errorbar(range(len(gm)), gm["mean"], yerr=1.96 * gm["sem"], fmt="o", color="#4c72b0"); ax.set_xticks(range(len(gm))); ax.set_xticklabels([str(i) for i in gm.index], rotation=30); ax.set_title(title); ax.axhline(0, color="k", lw=.7)
axs[0].set_ylabel("log pay relative to own country")
w_ = t.groupby("workset").cd.mean()
rep.fig(fig, "pay_by_setup", f"Compared inside country, {w_.idxmax()} workers earn the most ({100 * (np.exp(w_.max()) - 1):+.0f}% vs the country average) and {w_.idxmin()} the least ({100 * (np.exp(w_.min()) - 1):+.0f}%). Ranges show where gaps are bigger than noise; groups under 30 people are hidden.", SEC)

# %%
sub = t[t.gender.isin(["man", "woman"])]; gap = sub[sub.gender == "woman"].cd.mean() - sub[sub.gender == "man"].cd.mean()
import statsmodels.formula.api as smf
sub = sub.assign(g=(sub.gender == "woman").astype(int), cty=sub.country.where(sub.country.map(sub.country.value_counts()) >= 15, "other_small"))
m0 = smf.ols("ly ~ g", sub).fit(); m1 = smf.ols("ly ~ g + C(cty)", sub).fit(); m2 = smf.ols("ly ~ g + C(cty) + exp + I(exp**2) + edu + org_log + C(icpm)", sub.dropna(subset=["exp", "edu", "org_log", "icpm"])).fit()
est = [m0.params["g"], m1.params["g"], m2.params["g"]]; ci = [m.conf_int().loc["g"].values for m in (m0, m1, m2)]
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.errorbar(est, range(3), xerr=[[e - c[0] for e, c in zip(est, ci)], [c[1] - e for e, c in zip(est, ci)]], fmt="o", color="#4c72b0")
ax.set_yticks(range(3)); ax.set_yticklabels(["raw", "same country", "+ experience, education,\ncompany size, role level"]); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("woman minus man, difference in log pay (95% range)"); ax.set_title("The reported pay gap, step by step")
rep.fig(fig, "gender_gap_steps", f"The raw gap is {100 * (np.exp(est[0]) - 1):+.0f}% ({int((sub.g == 1).sum())} women, {int((sub.g == 0).sum())} men); inside country it is {100 * (np.exp(est[1]) - 1):+.0f}%; with experience, education, company size and role level it is {100 * (np.exp(est[2]) - 1):+.0f}% (range {100 * (np.exp(ci[2][0]) - 1):+.0f}% to {100 * (np.exp(ci[2][1]) - 1):+.0f}%). This is a gap among survey answerers, with the women count small, and it does not show cause.", SEC)
rep.result("gender gap raw %", round(100 * (np.exp(est[0]) - 1), 1)); rep.result("gender gap adjusted %", round(100 * (np.exp(est[2]) - 1), 1))

# %% [markdown]
# ## 8. Hypotheses, written before the tests
# I write each guess with its expected direction, then test it in the next cell. The verdict text is built from the computed numbers.
#
# * **H1.** Pay rises with experience but with diminishing returns: the gain per year between 0 and 8 years is larger than between 15 and 30 years.
# * **H2.** Country explains more than half of the variation in log pay.
# * **H3.** People who work remotely earn more than in-person workers, even inside the same country.
# * **H4.** People managers earn more than individual contributors inside the same country.
# * **H5.** Larger companies pay more inside the same country.
# * **H6.** Ticking more languages goes with higher pay, but the link is weaker inside countries.
# * **H7.** Job satisfaction and pay are only weakly related (rank correlation under 0.2).
# * **H8.** People with a favourable view of AI tools are more satisfied at work.
# * **H9.** Freelancers have a wider pay spread than employees.

# %%
res = []
# H1
bands = t.groupby(t.exp.round()).ly.mean(); g1 = np.polyfit(bands.loc[0:8].index, bands.loc[0:8].values, 1)[0]; g2 = np.polyfit(bands.loc[15:30].index, bands.loc[15:30].values, 1)[0]
verdict("H1 diminishing returns", g1 > g2, f"Log-pay gain per year is {g1:.3f} between 0 and 8 years and {g2:.3f} between 15 and 30 years."); res.append(("H1", g1 > g2))
# H2
verdict("H2 country over half", tot_r2 > 0.5, f"Country explains {pct(tot_r2)} of log-pay variance (in-sample, so slightly flattering)."); res.append(("H2", tot_r2 > 0.5))
# H3
a = t[t.workset == "remote"].cd; b = t[t.workset == "in_person"].cd; tt = stats.ttest_ind(a, b, equal_var=False)
verdict("H3 remote pays more", (a.mean() > b.mean()) and tt.pvalue < .05, f"Remote is {100 * (np.exp(a.mean() - b.mean()) - 1):+.1f}% against in-person inside country (n={len(a)} vs {len(b)}, p={tt.pvalue:.3g})."); res.append(("H3", (a.mean() > b.mean()) and tt.pvalue < .05))
# H4
a = t[t.icpm == "manager"].cd; b = t[t.icpm.isin(["ic", "senior_ic"])].cd; tt = stats.ttest_ind(a, b, equal_var=False) if len(a) > 5 else None
ok = len(a) > 5 and a.mean() > b.mean() and tt.pvalue < .05
verdict("H4 managers earn more", ok, f"Managers are {100 * (np.exp(a.mean() - b.mean()) - 1):+.1f}% against individual contributors inside country (n={len(a)} managers)." if len(a) > 5 else f"Only {len(a)} managers, too few to test."); res.append(("H4", ok))
# H5
rho5 = stats.spearmanr(t.dropna(subset=["org_log"]).org_log, t.dropna(subset=["org_log"]).cd)[0]; verdict("H5 big company pays more", rho5 > 0.05, f"Rank correlation of company size with country-relative pay is {rho5:.2f}."); res.append(("H5", rho5 > .05))
# H6
verdict("H6 languages link weaker inside country", rho_raw > 0 and abs(rho_in) < abs(rho_raw), f"Rank correlation is {rho_raw:.2f} raw and {rho_in:.2f} inside country."); res.append(("H6", rho_raw > 0 and abs(rho_in) < abs(rho_raw)))
# H7 and H8 use all dev people with satisfaction
sat = dev_all.dropna(subset=["jobsat"]); both = sat[sat.usd.gt(1000) & sat.usd.lt(1e6)].copy(); both["cd"] = np.log(both.usd) - both.groupby("country").usd.transform(lambda s: np.log(s).mean())
rho7 = stats.spearmanr(both.cd, both.jobsat)[0]; rho7r = stats.spearmanr(np.log(both.usd), both.jobsat)[0]
verdict("H7 satisfaction and pay weakly related", abs(rho7) < .2 and abs(rho7r) < .2, f"Rank correlation with satisfaction is {rho7r:.2f} for raw pay and {rho7:.2f} for pay relative to own country (n={len(both):,})."); res.append(("H7", abs(rho7) < .2 and abs(rho7r) < .2))
s8 = sat.dropna(subset=["ai_sent"]); rho8 = stats.spearmanr(s8.ai_sent, s8.jobsat)[0]
verdict("H8 AI-favourable are more satisfied", rho8 > .05, f"Rank correlation between AI sentiment and satisfaction is {rho8:.2f} (n={len(s8):,})."); res.append(("H8", rho8 > .05))
# H9
iq = lambda s: s.quantile(.75) - s.quantile(.25); fr, em = t[t.freelance == 1].cd, t[t.freelance == 0].cd
verdict("H9 freelancers wider spread", iq(fr) > iq(em), f"Middle-half width of country-relative log pay is {iq(fr):.2f} for freelancers (n={len(fr)}) and {iq(em):.2f} for employees."); res.append(("H9", iq(fr) > iq(em)))

# %%
H = pd.DataFrame(res, columns=["h", "ok"])
fig, ax = plt.subplots(figsize=(6.4, 3.2)); ax.barh(H.h[::-1], np.where(H.ok[::-1], 1, -1), color=["#55a868" if o else "#c44e52" for o in H.ok[::-1]]); ax.set_xticks([-1, 1]); ax.set_xticklabels(["not confirmed", "confirmed"]); ax.set_title("Hypotheses scoreboard")
rep.fig(fig, "hypotheses", f"{int(H.ok.sum())} of {len(H)} guesses were confirmed by the data; {', '.join(H.h[~H.ok]) if (~H.ok).any() else 'none'} failed. The text above each verdict says by how much.", SEC)
rep.result("hypotheses confirmed", f"{int(H.ok.sum())} of {len(H)}")
print(rep.count(), "figures so far")
