# %% [markdown]
# # Company filings, part 1: audit, clean and look for patterns
#
# **The job.** Find which accounting ratios carry signal about next-filing profit, and which data faults could fool a model. I write each **guess down before testing it**, then print a verdict computed from the data, so a wrong guess shows as wrong.
#
# **Rule for this notebook.** The sealed exam (filings dated 2019-01-01 or later) is cut off first. Everything below uses only the **development** rows: filings whose next filing also came before 2019. Rows whose label only becomes known after the exam starts are **purged** (left out of both parts), so no development label depends on exam-period information.
#
# Plain-word glossary: **ROA** (return on assets) = net income divided by total assets. **Leverage** = liabilities divided by total assets. **AUC** = chance that a randomly chosen profitable-next row is scored higher than a randomly chosen loss-next row (0.5 coin flip, 1 perfect). **Range** = 95% confidence band for a share, from the usual square-root rule.
#
# This is a data science exercise. It gives no investment advice.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score
from reportkit import Report
from nbutil import SMOKE, paths, say, verdict, Results
from data import load, split, FEATS, RATIOS, HISTORY
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a"
d_all, counts = load()
dev, exam, purged = split(d_all)
R["development rows"] = len(dev); R["exam rows (sealed)"] = len(exam); R["purged rows"] = len(purged)
BASE = dev.y.mean(); R["development share profitable next"] = BASE
print("smoke run" if SMOKE else "full run", "| dev", len(dev), "| exam", len(exam), "| purged", len(purged), "| base", round(BASE, 3))

def rate_ci(y):
    y = np.asarray(y, float); n = len(y); p = y.mean() if n else np.nan
    h = 1.96 * np.sqrt(max(p * (1 - p), 1e-9) / max(n, 1)); return p, max(p - h, 0), min(p + h, 1), n

def by(key, ax=None, labels=None, color=BLUE, rot=0, xlabel=""):
    """Share of rows followed by a profit inside each group, with 95% range."""
    rows = []
    for k, g in dev.groupby(key, observed=True):
        p, lo, hi, n = rate_ci(g.y); rows.append((k, p, lo, hi, n))
    t = pd.DataFrame(rows, columns=["k", "p", "lo", "hi", "n"])
    if labels is not None and len(labels) != len(t) and hasattr(key, "cat"):   # empty bins are dropped, so drop their labels too
        labels = [l for l, c in zip(labels, key.cat.categories) if c in set(t.k)]
    if ax is not None:
        x = np.arange(len(t)); ax.errorbar(x, t.p, yerr=[t.p - t.lo, t.hi - t.p], fmt="o-", color=color, capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(labels if labels is not None else [str(k) for k in t.k], rotation=rot, fontsize=7)
        ax.axhline(BASE, color=GREY, ls="--", lw=1); ax.set_ylabel("share followed by a profit"); ax.set_xlabel(xlabel)
    return t

def qbins(col, q=10):
    return pd.qcut(dev[col], q, duplicates="drop")

def lab(b):
    return [f"{i.left:.3g}..{i.right:.3g}" for i in b.cat.categories] if hasattr(b, "cat") else None

# %% [markdown]
# ## 1. My guesses, written before any test
# | # | Guess |
# |---|---|
# | H1 | Profit persists: when a filing shows a profit, the next one shows a profit at least 90% of the time. |
# | H2 | Losses are less sticky: when a filing shows a loss, the next one is a profit at most 40% of the time. |
# | H3 | Bigger companies are more often profitable: the biggest tenth by total assets beats the smallest tenth by at least 20 points. |
# | H4 | The calendar month of the filing matters: the best and worst month (with 1,000+ rows) differ by at least 5 points. |
# | H5 | The stale share (repeated numbers) is noise: its AUC on its own sits between 0.45 and 0.55. |
# | H6 | Many empty cells hint at trouble: the AUC of the count of empty cells is below 0.5 (more empty, fewer profits). |
# | H7 | High leverage means more losses: the AUC of leverage is below 0.5. |
# | H8 | The profit share drifts over time: filings of 2017-2018 are at least 5 points less profitable than filings of 2011-2012. |
# | H9 | ROA is stable: the rank correlation of ROA with the next filing's ROA is at least 0.6. |
# | H10 | A four-filing history says more than the latest filing alone: AUC of `pos_last4` beats AUC of `ni_pos`. |

# %% [markdown]
# ## 2. Does profit persist? (H1, H2)

# %%
tm = dev[dev.ni_pos.notna()].groupby("ni_pos").y.agg(["mean", "size"])
p_pp, p_lp = tm.loc[1.0, "mean"], tm.loc[0.0, "mean"]
R["P(next profit | profit now)"] = p_pp; R["P(next profit | loss now)"] = p_lp
fig, ax = plt.subplots(figsize=(5, 4)); M = np.array([[1 - p_lp, p_lp], [1 - p_pp, p_pp]])
ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2): ax.text(j, i, f"{M[i,j]:.1%}", ha="center", va="center", color="white" if M[i, j] > .5 else "k")
ax.set_xticks([0, 1]); ax.set_xticklabels(["next: loss", "next: profit"]); ax.set_yticks([0, 1]); ax.set_yticklabels([f"now: loss (n={int(tm.loc[0.0,'size']):,})", f"now: profit (n={int(tm.loc[1.0,'size']):,})"])
rep.fig(fig, "switch_matrix", f"A profit is followed by a profit {p_pp:.1%} of the time; a loss is followed by a profit {p_lp:.1%} of the time. Just repeating the current sign is right {(tm['mean'].loc[1.0]*tm['size'].loc[1.0] + (1-tm['mean'].loc[0.0])*tm['size'].loc[0.0])/tm['size'].sum():.1%} of the time on development rows.", "1. Patterns, one column at a time")
verdict("A profit is followed by a profit at least 90% of the time.", p_pp >= .9, f"The observed share is {p_pp:.1%}.")
verdict("A loss is followed by a profit at most 40% of the time.", p_lp <= .4, f"The observed share is {p_lp:.1%}.")

by_year = dev.assign(yr=dev.fd.dt.year)[lambda x: x.yr >= 2010].groupby(["yr", "ni_pos"]).y.mean().unstack()
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.plot(by_year.index, by_year[1.0], "o-", color=GREEN, label="after a profit"); ax.plot(by_year.index, by_year[0.0], "o-", color=RED, label="after a loss")
ax.set_ylabel("share followed by a profit"); ax.legend(); ax.set_xlabel("filing year")
rep.fig(fig, "switch_by_year", f"After a profit the next-profit share ranges from {by_year[1.0].min():.1%} to {by_year[1.0].max():.1%} across years 2010-2018; after a loss it ranges from {by_year[0.0].min():.1%} to {by_year[0.0].max():.1%}. The rule is steady over time.", "1. Patterns, one column at a time")

# %% [markdown]
# ## 3. Size (H3) and filing month (H4)

# %%
b = qbins("log_assets"); t = by(b, labels=None)
fig, ax = plt.subplots(figsize=(9, 4)); by(b, ax, labels=[f"{i.left:.1f}" for i in b.cat.categories], xlabel="log10 total assets, decile lower edge")
rep.fig(fig, "profit_by_size", f"The smallest tenth of filings (assets up to 10^{b.cat.categories[0].right:.1f}) is followed by a profit {t.p.iloc[0]:.1%} of the time; the biggest tenth {t.p.iloc[-1]:.1%}. Spread: {(t.p.iloc[-1]-t.p.iloc[0])*100:.1f} points.", "1. Patterns, one column at a time")
verdict("The biggest tenth beats the smallest tenth by 20 points or more.", (t.p.iloc[-1] - t.p.iloc[0]) >= .2, f"Observed gap {(t.p.iloc[-1]-t.p.iloc[0])*100:.1f} points.")
mt = by("month"); big = mt[mt.n >= 1000]
fig, ax = plt.subplots(figsize=(8, 4)); by("month", ax, xlabel="filing month")
rep.fig(fig, "profit_by_month", f"Among months with 1,000+ rows the next-profit share runs from {big.p.min():.1%} (month {int(big.k[big.p.idxmin()])}) to {big.p.max():.1%} (month {int(big.k[big.p.idxmax()])}). Yearly reports (February, March) are pooled into these months.", "1. Patterns, one column at a time")
verdict("Best and worst month differ by 5 points or more.", (big.p.max() - big.p.min()) >= .05, f"Observed range {(big.p.max()-big.p.min())*100:.1f} points.")

# %% [markdown]
# ## 4. Time drift (H8) and company identity

# %%
yy = by(dev.fd.dt.year.clip(lower=2010)); 
fig, ax = plt.subplots(figsize=(8, 4)); by(dev.fd.dt.year.clip(lower=2010), ax, xlabel="filing year (2010 includes earlier)")
r1112 = dev[dev.fd.dt.year.isin([2011, 2012])].y.mean(); r1718 = dev[dev.fd.dt.year.isin([2017, 2018])].y.mean()
R["profit share 2011-2012"] = r1112; R["profit share 2017-2018"] = r1718
rep.fig(fig, "profit_by_year", f"The share followed by a profit falls from {r1112:.1%} (2011-2012) to {r1718:.1%} (2017-2018), a drop of {(r1112-r1718)*100:.1f} points. A model trained on old years meets a different base rate in new years.", "2. Drift and identity")
verdict("2017-2018 is at least 5 points less profitable than 2011-2012.", (r1112 - r1718) >= .05, f"Observed drop {(r1112-r1718)*100:.1f} points.")

cs = dev.groupby("stock").y.agg(["mean", "size"]); cs = cs[cs["size"] >= 12]
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(cs["mean"], bins=25, color=BLUE); ax.set_xlabel("a company's own share of profit-next filings (companies with 12+ filings)"); ax.set_ylabel("companies")
R["share of companies (12+ filings) always profitable or always loss"] = float(((cs["mean"] == 0) | (cs["mean"] == 1)).mean())
rep.fig(fig, "company_profit_share", f"Company histories are lopsided: {(cs['mean']>=.9).mean():.0%} of companies with 12+ filings are followed by a profit at least 90% of the time and {(cs['mean']<=.1).mean():.0%} at most 10% of the time. Company identity alone carries a lot of signal, which is why company-level averages are a leak risk when they are built on all years.", "2. Drift and identity")
sizeq = pd.qcut(dev.log_assets, 3, labels=["small", "middle", "large"])
sy = dev.assign(sz=sizeq, yr=dev.fd.dt.year)[lambda x: x.yr >= 2010].groupby(["yr", "sz"], observed=True).y.mean().unstack()
fig, ax = plt.subplots(figsize=(8, 3.8))
for c, col in zip(sy.columns, [RED, GREY, GREEN]): ax.plot(sy.index, sy[c], "o-", color=col, label=str(c))
ax.legend(title="size third"); ax.set_ylabel("share followed by a profit"); ax.set_xlabel("filing year")
rep.fig(fig, "profit_by_year_and_size", f"In 2018 the three size groups sit at {sy.loc[2018].min():.1%} (lowest) to {sy.loc[2018].max():.1%} (highest); the gap between large and small is {(sy['large'].mean()-sy['small'].mean())*100:.1f} points on average over the years, so the size effect stays through the drift.", "2. Drift and identity")

# %% [markdown]
# ## 5. The ratios themselves (H9)

# %%
s = dev[["roa", "log_assets", "lev", "eq_ratio", "next_roa"]].dropna().sample(min(6000, len(dev)), random_state=1) if len(dev) else dev
lo, hi = -.3, .3
fig, ax = plt.subplots(figsize=(5.5, 5)); ax.scatter(s.roa.clip(lo, hi), s.next_roa.clip(lo, hi), s=3, alpha=.25, color=BLUE); ax.plot([lo, hi], [lo, hi], color=RED, lw=1)
ax.set_xlabel("ROA now (clipped to +-0.3 for display)"); ax.set_ylabel("ROA at next filing")
rho = stats.spearmanr(dev.roa, dev.next_roa, nan_policy="omit")[0]; R["spearman roa vs next roa"] = float(rho)
rep.fig(fig, "roa_vs_next", f"ROA now against ROA at the next filing: rank correlation {rho:.2f}. Points on the red diagonal are unchanged; the cloud around it is the quarter-to-quarter noise.", "3. The ratios")
verdict("Rank correlation of ROA with next ROA is at least 0.6.", rho >= .6, f"Observed {rho:.2f}.")
fig, ax = plt.subplots(figsize=(8, 3.8))
for v, c, nm in [(1, GREEN, "followed by profit"), (0, RED, "followed by loss")]:
    ax.hist(dev[dev.y == v].roa.clip(-.15, .15).dropna(), bins=60, alpha=.55, color=c, label=nm, density=True)
ax.set_xlabel("ROA now (clipped to +-0.15 for display)"); ax.legend(); ax.set_ylabel("density")
rep.fig(fig, "roa_by_label", f"Median ROA is {dev[dev.y==1].roa.median():.3f} before a profit and {dev[dev.y==0].roa.median():.3f} before a loss; the two curves overlap mostly around zero, so many rows are hard.", "3. The ratios")
for col, nm, q in [("lev", "leverage", 10), ("eq_ratio", "equity share of assets", 10)]:
    b = qbins(col, q); t = by(b)
    fig, ax = plt.subplots(figsize=(9, 4)); by(b, ax, labels=lab(b), rot=40, xlabel=nm + " (decile)")
    rep.fig(fig, f"profit_by_{col}", f"Across {nm} tenths the next-profit share ranges from {t.p.min():.1%} to {t.p.max():.1%} (spread {(t.p.max()-t.p.min())*100:.1f} points).", "3. The ratios")
b = qbins("roa", 10); t = by(b)
fig, ax = plt.subplots(figsize=(9, 4)); by(b, ax, labels=lab(b), rot=40, xlabel="ROA now (decile)")
rep.fig(fig, "profit_by_roa", f"The lowest ROA tenth is followed by a profit {t.p.iloc[0]:.1%} of the time, the highest {t.p.iloc[-1]:.1%}; the curve climbs steeply near zero ROA.", "3. The ratios")
b = qbins("net_margin", 10); t = by(b)
fig, ax = plt.subplots(figsize=(9, 4)); by(b, ax, labels=lab(b), rot=40, xlabel="net margin = net income / revenue (decile)")
rep.fig(fig, "profit_by_margin", f"Net margin tenths give next-profit shares from {t.p.min():.1%} to {t.p.max():.1%}; only rows with revenue are in this chart ({dev.net_margin.notna().mean():.0%} of rows).", "3. The ratios")

# %% [markdown]
# ## 6. History columns (H10) and the shape of the past

# %%
for col, nm in [("loss_streak", "consecutive loss filings so far"), ("pos_last4", "share of profits in the last 4 filings")]:
    k = dev[col].clip(upper=8) if col == "loss_streak" else dev[col].round(2)
    t = by(k); fig, ax = plt.subplots(figsize=(8, 4)); by(k, ax, xlabel=nm)
    rep.fig(fig, f"profit_by_{col}", f"By {nm}: next-profit share runs from {t.p.min():.1%} to {t.p.max():.1%}. " + (f"After 8 or more losses in a row it is {t.p.iloc[-1]:.1%}." if col == "loss_streak" else f"With 0 profits in the last 4 filings it is {t.p.iloc[0]:.1%}, with 4 of 4 it is {t.p.iloc[-1]:.1%}."), "4. History")
t = by(pd.cut(dev.days_since_prev, [0, 60, 80, 100, 120, 150, 400]))
fig, ax = plt.subplots(figsize=(8, 4)); by(pd.cut(dev.days_since_prev, [0, 60, 80, 100, 120, 150, 400]), ax, xlabel="days since the company's previous filing")
rep.fig(fig, "profit_by_days_since_prev", f"Rows that came right after a short gap are followed by a profit {t.p.iloc[0]:.1%} of the time; after gaps over 150 days {t.p.iloc[-1]:.1%}. A long gap can mean a skipped filing or a yearly report.", "4. History")

# %% [markdown]
# ## 7. The data faults: empty cells and repeated numbers (H5, H6)

# %%
nm_ = pd.cut(dev.n_missing, [12, 20, 25, 28, 31, 34, 37, 42])
t = by(nm_); fig, ax = plt.subplots(figsize=(8, 4)); by(nm_, ax, xlabel="empty cells in the filing (of 41)", labels=[f"{int(i.left)+1}-{int(i.right)}" for i in nm_.cat.categories])
rep.fig(fig, "profit_by_missing", f"Filings with 13-20 empty cells are followed by a profit {t.p.iloc[0]:.1%} of the time, those with 38 or more empty cells {t.p.iloc[-1]:.1%}. The file does not say why; one guess is that larger companies report fewer separate line items.", "5. Data faults")
sb = pd.cut(dev.stale_share, [-.01, 0, .2, .4, .6, .8, 1.0]); t = by(sb)
fig, ax = plt.subplots(figsize=(8, 4)); by(sb, ax, xlabel="stale share (repeated values)", labels=["0", "0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"])
rep.fig(fig, "profit_by_stale", f"Filings with no repeated fields are followed by a profit {t.p.iloc[0]:.1%} of the time, those with 80%+ repeated {t.p.iloc[-1]:.1%}. Repeated numbers go with a lower profit share here, which may just reflect small companies.", "5. Data faults")
def auc1(c):
    m = dev[c].notna(); return roc_auc_score(dev.y[m], dev[c][m]), int(m.sum())
aucs = pd.Series({c: auc1(c)[0] for c in FEATS}); aucs.to_frame("auc").to_csv(OUT / "reports" / "single_feature_auc.csv") if not SMOKE else None
verdict("Stale share is noise (AUC between 0.45 and 0.55).", .45 <= aucs.stale_share <= .55, f"AUC of stale_share alone is {aucs.stale_share:.3f}.")
verdict("The count of empty cells has an AUC below 0.5.", aucs.n_missing < .5, f"AUC of n_missing alone is {aucs.n_missing:.3f}.")
verdict("Leverage has an AUC below 0.5.", aucs.lev < .5, f"AUC of lev alone is {aucs.lev:.3f}.")
verdict("pos_last4 beats ni_pos in AUC.", aucs.pos_last4 > aucs.ni_pos, f"pos_last4 {aucs.pos_last4:.3f}, ni_pos {aucs.ni_pos:.3f}.")
R["single AUC stale_share"] = float(aucs.stale_share); R["single AUC n_missing"] = float(aucs.n_missing); R["single AUC lev"] = float(aucs.lev); R["single AUC pos_last4"] = float(aucs.pos_last4); R["single AUC ni_pos"] = float(aucs.ni_pos)

# %% [markdown]
# ## 8. One column at a time: who ranks best on its own?
# **Why:** a column with a strong single-column AUC is a likely top feature, and a column near 0.5 adds little alone. Distance from 0.5 counts, in either direction.

# %%
o = (aucs - .5).abs().sort_values()
fig, ax = plt.subplots(figsize=(7, 7)); ax.barh(o.index, o.values, color=[GREEN if aucs[k] > .5 else RED for k in o.index]); ax.set_xlabel("distance of single-column AUC from 0.5 (green: higher value, more profit; red: lower)"); ax.tick_params(axis="y", labelsize=8)
rep.fig(fig, "single_feature_auc", f"The best single column is `{o.index[-1]}` (AUC {aucs[o.index[-1]]:.3f}), then `{o.index[-2]}` ({aucs[o.index[-2]]:.3f}) and `{o.index[-3]}` ({aucs[o.index[-3]]:.3f}). The weakest, `{o.index[0]}`, is at {aucs[o.index[0]]:.3f}. Values below 0.5 mean a higher value goes with a loss.", "6. Ranking power")
cc = dev[RATIOS + ["ni_pos"]].sample(min(15000, len(dev)), random_state=2).corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(cc.values, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(len(cc))); ax.set_xticklabels(cc.columns, rotation=90, fontsize=7); ax.set_yticks(range(len(cc))); ax.set_yticklabels(cc.columns, fontsize=7); fig.colorbar(im, fraction=.04)
iu = np.triu_indices(len(cc), 1); k = np.argmax(np.abs(cc.values[iu]))
rep.fig(fig, "corr_heatmap", f"Rank correlations between ratios: the strongest pair is `{cc.index[iu[0][k]]}` and `{cc.columns[iu[1][k]]}` ({cc.values[iu][k]:.2f}). {int((np.abs(cc.values[iu]) > .7).sum())} pairs exceed 0.7 in absolute value.", "6. Ranking power")
import nbutil
R["hypotheses tested"] = len(nbutil.VERDICTS); R["hypotheses right"] = int(sum(nbutil.VERDICTS))
say(f"**Scoreboard.** {sum(nbutil.VERDICTS)} of {len(nbutil.VERDICTS)} written guesses were right.")
