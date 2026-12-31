# %% [markdown]
# # Phishing, part 1: clones and leaks. Can I trust a score on this table?
#
# Phishing pages are made in bulk. One attacker rents a name, builds a page kit, and spins up hundreds of near-identical addresses. Safe sites also repeat: a big site such as Wikipedia has hundreds of pages. If the same website sits on both sides of a train/test split, a model can score well by remembering the website, and that score says nothing about new sites.
#
# So this part hunts, in this order:
# 1. **Repeats and near-copies** of addresses, and how much of a random test set the training set has already seen.
# 2. **Columns that give the label away** or reflect how the data was collected.
# 3. **Odd codes** (placeholders) that need a decision.
# 4. A look at each **feature family**: address text, host name, page content, outside lookups.
#
# Every guess is written before the check, and the verdict line is computed from the data.
#
# Glossary: **AUC** = chance that a random phishing page gets a higher score than a random safe page (0.5 is a coin flip, 1.0 is perfect). **Grouped split** = all pages of one registered domain go to the same side. **Mutual information** = how much knowing a column reduces the uncertainty about the label, with no straight-line assumption.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, wilson, Results
from data import load, FEATS, FAMILIES, FAMILY_OF, SEED
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
LEG, PHI, FAMC = "#5c7c8a", "#c0504d", {"URL text": "#5c7c8a", "Host name": "#7fa6a0", "Page content": "#c9a45c", "Outside lookups": "#c0504d"}
d = load()
n = len(d)
print("smoke run" if SMOKE else "full run", "| rows", n)

# %% [markdown]
# ## 1. Repeats and near-copies
# **Guess 1:** a few addresses appear more than once, and more copies show up once I ignore `http` vs `https`, `www.` and a trailing slash.
# **Guess 2:** many rows belong to registered domains that appear many times, and those repeats are mostly phishing kits.

# %%
dup_exact = int(d.url.duplicated().sum()); dup_norm = int(d.norm.duplicated().sum())
dup_feat = int(d[FEATS].duplicated().sum())
conf = d.groupby(d[FEATS].astype(str).agg("|".join, axis=1)).y.nunique(); n_conf = int((conf > 1).sum())
dup_host = int(d.host.duplicated().sum()); dup_dom = int(d.domain.duplicated().sum())
verdict("exact repeats are rare and the looser match finds more", dup_norm > dup_exact, f"{dup_exact} exact repeats; {dup_norm} once scheme, www and trailing slash are ignored; {dup_feat} rows have an identical 87-number profile to an earlier row, and {n_conf} such profiles carry both labels.")
fig, ax = plt.subplots(figsize=(7, 3.2))
vals = pd.Series({"same exact URL": dup_exact, "same URL after tidying": dup_norm, "same 87-number profile": dup_feat, "same host": dup_host, "same registered domain": dup_dom})
ax.barh(vals.index, vals.values, color=LEG); ax.invert_yaxis(); ax.set_xlabel(f"rows that repeat an earlier row (out of {n:,})")
for i, v in enumerate(vals.values): ax.text(v, i, f" {v:,} ({v/n:.0%})", va="center", fontsize=8)
rep.fig(fig, "repeat_ladder", f"The looser the match, the more repeats: {dup_exact} exact, {dup_norm} after tidying, {dup_host:,} by host and {dup_dom:,} by registered domain ({dup_dom/n:.0%} of rows). Rows are far from independent.", "1. Clones and leaks")
for k, v in {"exact repeats": dup_exact, "repeats after tidying": dup_norm, "rows repeating a registered domain": dup_dom, "identical-profile rows": dup_feat}.items(): R[k] = v
rep.result("registered domains", int(d.domain.nunique()))

# %%
per = d.groupby("domain").agg(rows=("y", "size"), phish=("y", "mean")).sort_values("rows", ascending=False)
big = per[per.rows >= 10]
share_big = per.rows[per.rows >= 10].sum() / n
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(per.rows, bins=np.logspace(0, np.log10(per.rows.max() + 1), 30), color=LEG); ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("rows per registered domain (log scale)"); ax.set_ylabel("domains (log scale)")
single = (per.rows == 1).mean()
rep.fig(fig, "rows_per_domain", f"{single:.0%} of the {len(per):,} domains appear once, and the {len(big)} domains with 10 or more rows hold {share_big:.0%} of all rows. A few websites carry a big share of the data.", "1. Clones and leaks")

# %%
top = per.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.barh(top.index, top.rows * (1 - top.phish), color=LEG, label="legitimate"); ax.barh(top.index, top.rows * top.phish, left=top.rows * (1 - top.phish), color=PHI, label="phishing")
ax.set_xlabel("rows"); ax.legend(loc="lower right")
t1 = per.index[0]; pure = (big.phish.isin([0, 1])).mean()
verdict("repeated domains are mostly phishing kits", (big.phish > .5).mean() > .5, f"of the {len(big)} domains with 10+ rows, {(big.phish > .5).mean():.0%} are mostly phishing and {(big.phish < .5).mean():.0%} mostly legitimate; {pure:.0%} are pure one-label domains. The largest is {t1} with {per.rows.iloc[0]} rows.")
rep.fig(fig, "top_domains", f"The 15 biggest registered domains hold {per.rows.head(15).sum():,} rows ({per.rows.head(15).sum()/n:.0%}). The bar colours show the label mix: both kinds repeat, so grouping by domain protects the test set from both.", "1. Clones and leaks")

# %%
mixed = per[(per.phish > 0) & (per.phish < 1)].sort_values("rows", ascending=False)
fig, ax = plt.subplots(figsize=(7, 4))
m = mixed.head(15).iloc[::-1]
ax.barh(m.index, 100 * m.phish, color=PHI); ax.set_xlabel("share of the domain's rows that are phishing (%)")
for i, (r_, p_) in enumerate(zip(m.rows, m.phish)): ax.text(100 * p_, i, f" n={r_}", va="center", fontsize=8)
rep.fig(fig, "mixed_domains", f"Only {len(mixed)} of {len(per):,} domains carry both labels. The largest of them are {', '.join(mixed.index[:3])}. A registered domain can hold unrelated owners on shared hosting, so the domain key is a rough grouping for such sites.", "1. Clones and leaks")
R["domains with both labels"] = len(mixed)

# %% [markdown]
# ## 2. How much does a random split let the model peek?
# **Guess 3:** with an ordinary random 80/20 split, most test rows share a registered domain with a training row; a grouped split brings that to zero.
# **Guess 4:** a model that only looks up "what label did this domain have in training" already scores high on the rows it can look up, which shows how much memory alone buys.

# %%
rows = []
for s in range(5):
    tr, te = train_test_split(np.arange(n), test_size=.2, random_state=s, stratify=d.y)
    seen = set(d.domain.iloc[tr]); cov = d.domain.iloc[te].isin(seen)
    lab = d.iloc[tr].groupby("domain").y.mean()
    pred = d.domain.iloc[te].map(lab)
    acc = ((pred[cov] > .5).astype(int) == d.y.iloc[te][cov]).mean()
    g_tr, g_te = next(GroupShuffleSplit(1, test_size=.2, random_state=s).split(d, d.y, d.domain))
    cov_g = d.domain.iloc[g_te].isin(set(d.domain.iloc[g_tr]))
    rows.append({"seed": s, "random: test rows with a known domain": cov.mean(), "random: lookup accuracy on those": acc, "grouped: test rows with a known domain": cov_g.mean()})
lk = pd.DataFrame(rows)
cm, am, gm = lk.iloc[:, 1].mean(), lk.iloc[:, 2].mean(), lk.iloc[:, 3].mean()
verdict("random splits leak domains and grouped splits do not", cm > .3 and gm == 0, f"on a random 80/20 split {cm:.0%} of test rows have their domain in the training set; a plain lookup of the domain's training label is right {am:.0%} of the time on them. Grouped split: {gm:.0%}.")
fig, ax = plt.subplots(figsize=(6, 3.3))
ax.bar(["random split", "grouped split"], [100 * cm, 100 * gm], color=[PHI, LEG]); ax.set_ylabel("test rows whose domain is in training (%)")
for i, v in enumerate([cm, gm]): ax.text(i, 100 * v, f"{v:.0%}", ha="center", va="bottom")
rep.fig(fig, "domain_overlap", f"A random split leaves {cm:.0%} of test rows with a domain the model has already seen; a grouped split leaves {gm:.0%}. Every score from here on uses grouped splits.", "1. Clones and leaks")
R["random split: test rows with seen domain"] = float(cm); R["domain lookup accuracy on seen rows"] = float(am)

# %%
fig, ax = plt.subplots(figsize=(6, 3.3))
ax.bar(range(5), 100 * lk.iloc[:, 2], color=PHI); ax.set_xlabel("random split seed"); ax.set_ylabel("lookup accuracy on seen-domain rows (%)"); ax.axhline(50, ls="--", c="k", lw=1)
rep.fig(fig, "lookup_baseline", f"Looking up the training label of the same domain gets {am:.0%} accuracy on the rows it can cover, with a spread of {100*lk.iloc[:,2].std():.1f} points over five random splits. The dashed line is a coin flip. Any model score near this level on a random split may be memory.", "1. Clones and leaks")

# %% [markdown]
# **Near-copies in feature space.** Even with different domains, two pages can have nearly the same 87 numbers (same page kit). For each test row I find the closest training row (after standardising every column) and compare the distance under a random split and under a grouped split.

# %%
Z = StandardScaler().fit_transform(np.log1p(np.abs(d[FEATS].fillna(0))) * np.sign(d[FEATS].fillna(0)))
tr, te = train_test_split(np.arange(n), test_size=.2, random_state=0, stratify=d.y)
g_tr, g_te = next(GroupShuffleSplit(1, test_size=.2, random_state=0).split(d, d.y, d.domain))
def nn_stats(a, b):
    nn = NearestNeighbors(n_neighbors=1).fit(Z[a]); dist, ix = nn.kneighbors(Z[b])
    pred = d.y.values[a][ix[:, 0]]
    return dist[:, 0], (pred == d.y.values[b]).mean(), pred
dr, accr, pr = nn_stats(tr, te); dg, accg, pg = nn_stats(g_tr, g_te)
fig, ax = plt.subplots(figsize=(7, 3.3))
ax.hist(dr, bins=50, alpha=.6, color=PHI, label="random split", density=True); ax.hist(dg, bins=50, alpha=.6, color=LEG, label="grouped split", density=True)
ax.set_xlabel("distance to the closest training row"); ax.set_ylabel("density"); ax.legend()
verdict("random-split test rows sit closer to a training row than grouped-split rows", np.median(dr) < np.median(dg), f"median distance to the closest training row is {np.median(dr):.2f} (random) against {np.median(dg):.2f} (grouped); {(dr < .5).mean():.0%} of random-split test rows have a training row within 0.5, grouped {(dg < .5).mean():.0%}.")
rep.fig(fig, "nearest_copy_distance", f"Random-split test rows have a median nearest-copy distance of {np.median(dr):.2f}, and grouped-split rows {np.median(dg):.2f}. ", "1. Clones and leaks")
fig, ax = plt.subplots(figsize=(5, 3.3))
ax.bar(["random split", "grouped split"], [100 * accr, 100 * accg], color=[PHI, LEG]); ax.set_ylim(50, 100); ax.set_ylabel("accuracy of copying the closest row's label (%)")
for i, v in enumerate([accr, accg]): ax.text(i, 100 * v, f"{v:.1%}", ha="center", va="bottom")
rep.fig(fig, "one_nn_accuracy", f"Copying the label of the single closest training row is right {accr:.1%} of the time on a random split and {accg:.1%} on a grouped split. The {100*(accr-accg):.1f}-point gap is the share of the score that memory of related pages provides.", "1. Clones and leaks")
R["1-NN accuracy random"] = float(accr); R["1-NN accuracy grouped"] = float(accg)

# %% [markdown]
# ## 3. Columns that give the label away, or reflect how the data was collected
# **Guess 5:** the strongest single columns are the outside lookups (domain age, traffic, search-engine index, page rank), because phishing pages are young and unknown while safe pages in a curated list are old and popular.
# **Guess 6:** if that is so, the lookups also reflect how the safe pages were picked (probably from a popularity list), so a model leaning on them would call every small, new, honest site phishing.

# %%
y = d.y.values
auc1 = pd.Series({c: roc_auc_score(y, d[c].fillna(d[c].median())) for c in FEATS})
sep = (auc1 - .5).abs().sort_values(ascending=False)
top = sep.head(25).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.barh(top.index, top.values + .5, color=[FAMC[FAMILY_OF[c]] for c in top.index]); ax.set_xlim(.5, 1); ax.axvline(.5, c="k", lw=1)
ax.set_xlabel("single-column separation (AUC, folded so 1.0 is perfect either way)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=v, label=k) for k, v in FAMC.items()], loc="lower right", fontsize=8)
top5 = list(sep.index[:5]); nlook = sum(FAMILY_OF[c] == "Outside lookups" for c in sep.index[:10])
verdict("the strongest single columns are outside lookups", nlook >= 4, f"{nlook} of the top 10 single columns are lookups. Top five: {', '.join(f'{c} ({sep[c]+.5:.3f})' for c in top5)}.")
rep.fig(fig, "single_column_auc", f"The best single column is {top5[0]} with a folded AUC of {sep.iloc[0]+.5:.3f}; {nlook} of the top 10 come from outside lookups. One column alone already separates the labels this well.", "1. Clones and leaks")
R["best single column"] = top5[0]; R["best single column AUC"] = float(sep.iloc[0] + .5)

# %%
fam_best = pd.DataFrame({"best": [sep[FAMILIES[f]].max() + .5 for f in FAMILIES], "median": [sep[FAMILIES[f]].median() + .5 for f in FAMILIES]}, index=list(FAMILIES))
fig, ax = plt.subplots(figsize=(7, 3.2))
x = np.arange(4); ax.bar(x - .2, fam_best.best, .4, color=[FAMC[f] for f in fam_best.index], label="best column")
ax.bar(x + .2, fam_best["median"], .4, color=[FAMC[f] for f in fam_best.index], alpha=.45, label="median column")
ax.set_xticks(x, fam_best.index); ax.set_ylim(.5, 1); ax.set_ylabel("single-column AUC"); ax.legend(fontsize=8)
rep.fig(fig, "family_strength", f"Best column per family: {', '.join(f'{k} {v:.3f}' for k, v in fam_best.best.items())}. The family with the highest best column is {fam_best.best.idxmax()}; the median column of each family sits between {fam_best['median'].min():.2f} and {fam_best['median'].max():.2f}.", "1. Clones and leaks")

# %%
look = ["page_rank", "web_traffic", "domain_age", "google_index"]
fig, axs = plt.subplots(1, 4, figsize=(13, 3))
for ax, c in zip(axs, look):
    v = d[c].clip(upper=d[c].quantile(.99)) if c in ("web_traffic", "domain_age") else d[c]
    for lab, col in ((0, LEG), (1, PHI)):
        ax.hist(v[d.y == lab], bins=min(30, int(v.nunique())), alpha=.6, color=col, density=True, label="phishing" if lab else "legitimate")
    ax.set_title(c)
axs[0].legend(fontsize=8)
zt = (d.web_traffic == 0).groupby(d.y).mean()
rep.fig(fig, "lookup_distributions", f"The four lookups by label (top 1% clipped). web_traffic is 0 for {zt[1]:.0%} of phishing pages and {zt[0]:.0%} of legitimate ones; page_rank medians are {d.groupby('y').page_rank.median()[1]:.0f} (phishing) and {d.groupby('y').page_rank.median()[0]:.0f} (legitimate).", "1. Clones and leaks")

# %%
leg = d[d.y == 0]
obscure = ((leg.web_traffic == 0) & (leg.page_rank <= 1)).mean(); popular = (leg.page_rank >= 4).mean()
gi = pd.crosstab(d.google_index, d.status, normalize="columns") * 100
verdict("the legitimate pages look like a popularity list, with almost no small, new, honest sites", obscure < .1, f"{popular:.0%} of legitimate pages have page rank 4 or more and only {obscure:.1%} have both zero traffic and page rank 1 or less. Phishing pages in the same obscure corner: {((d[d.y==1].web_traffic==0)&(d[d.y==1].page_rank<=1)).mean():.0%}. So 'unknown to the web' is almost a synonym for phishing in this file.")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
pr_ = pd.crosstab(d.page_rank, d.y, normalize="index") * 100
axs[0].bar(pr_.index, pr_[1], color=PHI); axs[0].set_xlabel("page_rank"); axs[0].set_ylabel("phishing share of rows (%)")
age = pd.cut(d.domain_age, [-100, -1, 0, 365, 1095, 3650, 1e6], labels=["negative", "0", "under 1y", "1-3y", "3-10y", "10y+"])
ar = d.groupby(age, observed=True).y.agg(["mean", "size"]); lo, hi = wilson(ar["mean"] * ar["size"], ar["size"])
axs[1].bar(ar.index.astype(str), 100 * ar["mean"], yerr=np.clip([100 * (ar["mean"] - lo), 100 * (hi - ar["mean"])], 0, None), color=PHI, capsize=2); axs[1].set_xlabel("domain age"); axs[1].tick_params(axis="x", labelsize=8)
rep.fig(fig, "selection_bias", f"Phishing share by page_rank (left) and domain-age bucket (right). Only {obscure:.1%} of legitimate rows are obscure, so the safe pages look like a popularity list. A filter trained on this will tend to flag any small, new, honest site.", "1. Clones and leaks")
R["legit rows with zero traffic and low rank"] = float(obscure)

# %% [markdown]
# ## 4. Odd codes, and what I decide
# **Guess 7:** `domain_age` and `domain_registration_length` use negative numbers as "unknown", and a negative value says something about the label.

# %%
neg_age = (d.domain_age < 0); neg_reg = (d.domain_registration_length < 0)
rate_neg = d.y[neg_age].mean() if neg_age.any() else np.nan
verdict("negative codes carry label information", abs(rate_neg - d.y.mean()) > .1 if neg_age.any() else False, f"{neg_age.sum()} rows have a negative domain_age ({neg_age.mean():.1%}), and {rate_neg:.0%} of them are phishing against {d.y.mean():.0%} overall; {neg_reg.sum()} rows have a negative registration length.")
fig, ax = plt.subplots(figsize=(6.5, 3.3))
vals_ = d.domain_age.clip(-50, 200)
ax.hist(vals_[d.y == 0], bins=60, alpha=.6, color=LEG, label="legitimate"); ax.hist(vals_[d.y == 1], bins=60, alpha=.6, color=PHI, label="phishing"); ax.set_yscale("log")
ax.set_xlabel("domain_age, zoomed to -50 .. 200 days"); ax.legend()
rep.fig(fig, "domain_age_codes", f"Below zero there are {neg_age.sum()} rows with an impossible negative age ({rate_neg:.0%} phishing). I keep them: tree models read the negative region as its own group, and the logistic model sees them through a signed log. No row is dropped for this.", "1. Clones and leaks")
rep.result("decision: negative codes", "kept as they are")
rep.result("decision: exact duplicate URL rows", f"{dup_exact} dropped from training only")

# %% [markdown]
# ## 5. A tour of the four families
# ### 5a. Address text

# %%
cols = ["length_url", "nb_dots", "nb_hyphens", "ratio_digits_url", "nb_slash", "nb_www"]
fig, axs = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
for ax, c in zip(axs.ravel(), cols):
    s = d[[c, "status"]].copy(); s[c] = s[c].clip(upper=s[c].quantile(.99))
    sns.violinplot(data=s, x="status", y=c, ax=ax, palette={"legitimate": LEG, "phishing": PHI}, cut=0, inner="quartile")
    ax.set_xlabel(""); ax.set_title(f"{c}  (AUC {auc1[c]:.2f})", fontsize=10)
rep.fig(fig, "url_text_violins", f"Six address-text columns by label. The widest gap is in {max(cols, key=lambda c: abs(auc1[c]-.5))} (AUC {auc1[max(cols, key=lambda c: abs(auc1[c]-.5))]:.2f}); nb_www is {d.groupby('y').nb_www.mean()[1]:.2f} per phishing URL against {d.groupby('y').nb_www.mean()[0]:.2f} per legitimate one.", "1. Clones and leaks")

# %%
w = d.groupby("y").phish_hints.mean()
hint = d.groupby(d.phish_hints.clip(upper=4)).y.agg(["mean", "size"]); lo, hi = wilson(hint["mean"] * hint["size"], hint["size"])
fig, ax = plt.subplots(figsize=(5.5, 3.3))
ax.bar(hint.index.astype(str), 100 * hint["mean"], yerr=np.clip([100 * (hint["mean"] - lo), 100 * (hi - hint["mean"])], 0, None), color=PHI, capsize=2)
ax.set_xlabel("number of scam words in the address (4 = 4 or more)"); ax.set_ylabel("phishing share (%)")
rep.fig(fig, "phish_hints", f"Addresses with no scam word (login, secure, update ...) are {100*hint['mean'].iloc[0]:.0f}% phishing and addresses with 4 or more are {100*hint['mean'].iloc[-1]:.0f}% ({int(hint['size'].iloc[-1])} rows). Hints are rare: {(d.phish_hints > 0).mean():.0%} of rows have any hint.", "1. Clones and leaks")

# %% [markdown]
# ### 5b. Host name

# %%
hflags = ["ip", "prefix_suffix", "random_domain", "shortening_service", "suspecious_tld", "tld_in_subdomain", "abnormal_subdomain", "punycode", "port", "brand_in_subdomain", "brand_in_path", "domain_in_brand"]
rate = pd.DataFrame({c: [d.loc[d[c] > 0, "y"].mean(), (d[c] > 0).mean()] for c in hflags}, index=["phish share when flag on", "rows with flag on"]).T
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.barh(rate.index, 100 * rate.iloc[:, 0], color=PHI); ax.axvline(100 * d.y.mean(), ls="--", c="k", lw=1); ax.invert_yaxis(); ax.set_xlabel("phishing share among rows where the flag is on (%)")
for i, (a, b) in enumerate(zip(rate.iloc[:, 0], rate.iloc[:, 1])): ax.text(100 * a if a == a else 0, i, f" {b:.0%} of rows", va="center", fontsize=8)
rep.fig(fig, "host_flags", f"Host-name flags and how often each is on. The dashed line is the overall share ({d.y.mean():.0%}). The strongest flag is {rate.iloc[:,0].idxmax()} at {rate.iloc[:,0].max():.0%} phishing, and it is on for {rate.loc[rate.iloc[:,0].idxmax()].iloc[1]:.1%} of rows.", "1. Clones and leaks")

# %%
sub = d.groupby(d.nb_subdomains.clip(upper=5)).y.agg(["mean", "size"]); lo, hi = wilson(sub["mean"] * sub["size"], sub["size"])
fig, ax = plt.subplots(figsize=(5.5, 3.3))
ax.bar(sub.index.astype(str), 100 * sub["mean"], yerr=np.clip([100 * (sub["mean"] - lo), 100 * (hi - sub["mean"])], 0, None), color=PHI, capsize=2)
ax.set_xlabel("sub-domain count (5 = 5 or more)"); ax.set_ylabel("phishing share (%)"); ax.axhline(100 * d.y.mean(), ls="--", c="k", lw=1)
rep.fig(fig, "subdomain_rate", f"Phishing share by sub-domain count runs from {100*sub['mean'].min():.0f}% to {100*sub['mean'].max():.0f}%. The largest step is between {sub['mean'].diff().abs().idxmax()-1} and {sub['mean'].diff().abs().idxmax()} sub-domains.", "1. Clones and leaks")

# %%
tl = d.groupby("tld").y.agg(["mean", "size"]); tl = tl[tl["size"] >= (10 if SMOKE else 40)].sort_values("mean", ascending=False)
lo, hi = wilson(tl["mean"] * tl["size"], tl["size"])
sel = tl.iloc[np.r_[0:8, -7:0]] if len(tl) > 16 else tl
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh([f"{i} (n={int(s)})" for i, s in zip(sel.index, sel["size"])], 100 * sel["mean"], color=PHI); ax.invert_yaxis(); ax.axvline(100 * d.y.mean(), ls="--", c="k", lw=1); ax.set_xlabel("phishing share (%)")
rep.fig(fig, "tld_rates", f"Phishing share by top-level domain (those with at least {(10 if SMOKE else 40)} rows). The highest is .{tl.index[0]} at {100*tl['mean'].iloc[0]:.0f}% and the lowest is .{tl.index[-1]} at {100*tl['mean'].iloc[-1]:.0f}%; .com ({100*tl.loc['com','mean']:.0f}%) carries {tl.loc['com','size']/n:.0%} of the rows.", "1. Clones and leaks")

# %% [markdown]
# ### 5c. Page content

# %%
pflags = ["login_form", "iframe", "popup_window", "right_clic", "onmouseover", "empty_title", "domain_in_title", "domain_with_copyright", "submit_email", "external_favicon", "sfh", "safe_anchor"]
pr_ = pd.DataFrame({c: [d.loc[d[c] > 0, "y"].mean(), (d[c] > 0).mean()] for c in pflags}, index=["p", "share"]).T
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.barh(pr_.index, 100 * pr_.p, color=FAMC["Page content"]); ax.invert_yaxis(); ax.axvline(100 * d.y.mean(), ls="--", c="k", lw=1); ax.set_xlabel("phishing share among rows where the column is above zero (%)")
for i, (a, b) in enumerate(zip(pr_.p, pr_.share)): ax.text(100 * a if a == a else 0, i, f" {b:.0%} of rows", va="center", fontsize=8)
rep.fig(fig, "page_flags", f"Page-content flags. {pr_.p.idxmax()} is the most phishing-heavy at {pr_.p.max():.0%}, and {pr_.share.idxmax()} is the most common ({pr_.share.max():.0%} of rows). The median flag is on for {pr_.share.median():.0%} of rows, so each adds only a little.", "1. Clones and leaks")

# %%
rcols = ["ratio_intHyperlinks", "ratio_extHyperlinks", "ratio_nullHyperlinks", "ratio_intMedia", "ratio_extMedia", "ratio_extRedirection"]
fig, axs = plt.subplots(1, 6, figsize=(14, 3))
for ax, c in zip(axs, rcols):
    sns.boxplot(data=d, x="status", y=d[c].clip(upper=1.5), ax=ax, palette={"legitimate": LEG, "phishing": PHI}, fliersize=1); ax.set_title(c, fontsize=8); ax.set_xlabel(""); ax.set_ylabel(""); ax.tick_params(labelsize=7)
gap = {c: abs(auc1[c] - .5) for c in rcols}
rep.fig(fig, "link_ratios", f"Link and media ratios by label (clipped at 1.5). {max(gap, key=gap.get)} separates best (AUC {auc1[max(gap, key=gap.get)]:.2f}).", "1. Clones and leaks")

# %% [markdown]
# ## 6. How the columns relate to each other
# **Guess 8:** many columns say the same thing (counts of the same characters, lengths that move together), so a small model should do nearly as well as a large one. Part 2 tests this.

# %%
top30 = list(sep.head(30).index)
cg = sns.clustermap(d[top30].corr(method="spearman"), cmap="RdBu_r", vmin=-1, vmax=1, figsize=(9, 9), dendrogram_ratio=.12)
C = d[FEATS].corr(method="spearman").abs().values; iu = np.triu_indices(len(FEATS), 1)
n95 = int((C[iu] > .95).sum()); n80 = int((C[iu] > .8).sum())
verdict("many columns are near-copies of each other", n95 >= 5, f"{n95} column pairs have rank correlation above 0.95 and {n80} above 0.80, out of {len(iu[0]):,} pairs.")
rep.fig(cg.fig, "corr_clustermap", f"Rank correlation of the 30 strongest columns, grouped by similarity. {n95} of all column pairs correlate above 0.95 and {n80} above 0.80, so the table holds a lot of repeated information.", "1. Clones and leaks")
R["column pairs above 0.95 correlation"] = n95

# %%
mi = pd.Series(mutual_info_classif(d[FEATS].fillna(0), y, random_state=SEED, n_neighbors=5), index=FEATS)
fig, ax = plt.subplots(figsize=(6, 4.6))
for f, c in FAMC.items():
    m_ = [FAMILY_OF[k] == f for k in FEATS]; ax.scatter(2 * (auc1[m_] - .5).abs() , mi[m_], color=c, s=22, label=f, alpha=.8)
ax.set_xlabel("single-column separation, rescaled 0 to 1"); ax.set_ylabel("mutual information with the label"); ax.legend(fontsize=8)
hi_mi = mi.sort_values(ascending=False).head(3).index.tolist()
rep.fig(fig, "mi_vs_auc", f"Rank correlation between the two ways of ranking columns (mutual information and single-column AUC) is {spearmanr(mi, sep)[0]:+.2f}. Highest mutual information: {', '.join(hi_mi)}. A column far above the cloud has a link to the label that rises and falls, which AUC cannot see.", "1. Clones and leaks")

# %%
pv = pd.Series({c: mannwhitneyu(d.loc[d.y == 1, c], d.loc[d.y == 0, c]).pvalue for c in FEATS}).clip(lower=1e-300)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for f, c in FAMC.items():
    m_ = [FAMILY_OF[k] == f for k in FEATS]; ax.scatter(auc1[m_], -np.log10(pv[m_]), color=c, s=22, label=f, alpha=.8)
ax.axvline(.5, c="k", lw=1); ax.set_xlabel("single-column AUC (above .5: higher in phishing)"); ax.set_ylabel("-log10 p-value (rank test)"); ax.legend(fontsize=8)
nsig = int((pv < .05 / len(FEATS)).sum())
rep.fig(fig, "effect_volcano", f"{nsig} of 87 columns differ between the labels at the 5% level after a Bonferroni correction (dividing 0.05 by 87 tests). With {n:,} rows a p-value is cheap, so the AUC on the horizontal axis says how big the difference is.", "1. Clones and leaks")

# %% [markdown]
# ## What this part decided for the rest
# * **Grouped splits everywhere.** Random splits let in a share of memory worth a measured number of points (see `1-NN accuracy random` against `grouped` in the results table).
# * **Four feature families get ablated** in part 2, plus a model that sees the address only.
# * **Outside lookups are strong and reflect how the data was gathered.** Part 2 asks what happens without them, and part 3 asks what an attacker can change.
# * Negative codes are kept as they are. The one exact duplicate URL row stays in the file and is dropped only from training.
rep.result("nb01 figures cumulative", rep.count())
