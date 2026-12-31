# %% [markdown]
# # Phishing, part 0: the inbox. What is actually in this file?
#
# **The job.** A mail filter or browser sees a web address (URL) and has to decide: let it through, or flag it for a human to check. Two mistakes are possible and they cost different amounts. **Letting a phishing page through** (a missed phish) can cost a person their bank login. **Flagging a safe page** (a false alarm) costs a few seconds of a reviewer's time. This whole study is built around that difference, so it starts from the cost, not from the accuracy score.
#
# **The data.** 11,430 web pages from Kaggle (CC BY 4.0): the address itself, 87 numbers worked out from the address and the page, and a label, `phishing` or `legitimate`. Nothing is modelled in this notebook. I only look, count, and write down what looks odd.
#
# Plain-word glossary: **URL** = the web address. **Host** = the part between `https://` and the first `/`. **Registered domain** = the host without its sub-domains (`login.example.com` becomes `example.com`). **Sentinel** = a placeholder number such as -1 that stands for "unknown".

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict
from data import load_raw, prepare, load, FEATS, FAMILIES
PROJ, OUT = paths(HERE)
rep = Report(OUT)
LEG, PHI = "#5c7c8a", "#c0504d"
raw = load_raw()
d = load()
print("smoke run" if SMOKE else "full run", "| raw rows", len(raw), "| rows used here", len(d))

# %% [markdown]
# ## 1. First look: five rows of each kind, as they sit in the file
# **Why:** before any chart I want to see real rows, because charts hide strange values.

# %%
pd.set_option("display.max_colwidth", 80, "display.width", 200)
show = raw.groupby("status").sample(5, random_state=1)[["url", "length_url", "nb_dots", "nb_hyphens", "domain_age", "web_traffic", "google_index", "page_rank", "status"]]
show

# %%
n_rows, n_cols = raw.shape
rep.result("raw rows", n_rows); rep.result("raw columns", n_cols)
fig, ax = plt.subplots(figsize=(11, 3.2)); ax.axis("off")
t = ax.table(cellText=show.assign(url=show.url.str.slice(0, 48)).values, colLabels=list(show.columns), loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1, 1.25); t.auto_set_column_width(list(range(show.shape[1])))
rep.fig(fig, "raw_rows", f"Ten raw rows, five per label. The file has {n_rows:,} rows and {n_cols} columns; the first column is the web address itself, which later lets me group rows by website.", "0. What we have")

# %% [markdown]
# ## 2. How many of each kind, and is that a realistic mix?
# **Guess written before looking:** the file is close to half phishing, half safe.

# %%
vc = raw.status.value_counts()
share = vc["phishing"] / len(raw)
verdict("close to a 50/50 mix", abs(share - .5) < .02, f"phishing share is {share:.1%} ({vc['phishing']:,} phishing, {vc['legitimate']:,} legitimate).")
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(vc.index, vc.values, color=[LEG if i == "legitimate" else PHI for i in vc.index])
for i, v in enumerate(vc.values): ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set_ylabel("pages")
rep.fig(fig, "class_balance", f"The file is {share:.1%} phishing. Real traffic has far fewer phishing pages than safe ones, so precision numbers from this file look kinder than they would in the wild. A later figure re-weights to realistic shares.", "0. What we have")
rep.result("phishing share in file", float(share))

# %% [markdown]
# ## 3. Types and ranges of the 87 columns
# **Why:** impossible values (negative ages, ratios above 1) tell me where to be careful before I trust a column.

# %%
num = raw[FEATS]
rng_tab = pd.DataFrame({"min": num.min(), "max": num.max(), "distinct": num.nunique(), "zeros %": 100 * (num == 0).mean(), "negative %": 100 * (num < 0).mean()})
rng_tab["family"] = [next(k for k, v in FAMILIES.items() if c in v) for c in rng_tab.index]
fig, ax = plt.subplots(figsize=(8, 4))
rng_tab.distinct.sort_values(ascending=False).plot(kind="bar", ax=ax, color=LEG, width=.9); ax.set_yscale("log"); ax.set_xticks([]); ax.set_ylabel("distinct values (log scale)"); ax.set_xlabel("the 87 columns, most varied on the left")
n_bin = int((rng_tab.distinct <= 2).sum()); n_few = int((rng_tab.distinct <= 10).sum())
rep.fig(fig, "distinct_values", f"{n_bin} of the 87 columns are yes/no flags and {n_few} have 10 or fewer distinct values; the most varied column has {int(rng_tab.distinct.max()):,}. Counts and flags dominate, so tree models and rank-based checks suit this table.", "0. What we have")
rng_tab.sort_values("distinct").head(8)

# %%
fig, ax = plt.subplots(figsize=(8, 5))
top = rng_tab.sort_values("zeros %", ascending=False).head(25)
ax.barh(top.index, top["zeros %"], color=LEG); ax.invert_yaxis(); ax.set_xlabel("share of rows equal to zero (%)")
allzero = int((rng_tab["zeros %"] > 99).sum())
rep.fig(fig, "zero_shares", f"Most columns are zero for most pages: {int((rng_tab['zeros %'] > 90).sum())} columns are zero in over 90% of rows and {allzero} are zero in over 99%. A zero here often means 'the check found nothing', which is a real signal and also a thin one.", "0. What we have")

# %%
neg = rng_tab[rng_tab["negative %"] > 0]
over1 = [c for c in FEATS if c.startswith("ratio") and raw[c].max() > 1]
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.barh(neg.index, neg["negative %"], color=PHI); ax.set_xlabel("share of rows below zero (%)")
rep.fig(fig, "negative_values", f"Only {len(neg)} columns hold negative numbers ({', '.join(neg.index)}), up to {neg['negative %'].max():.1f}% of rows. A negative age or length is impossible, so these are placeholder codes. Separately, {len(over1)} 'ratio' columns go above 1 ({', '.join(over1)}).", "0. What we have")
rep.result("columns with negative values", len(neg)); rep.result("ratio columns above 1", len(over1))
print(raw[["domain_age", "domain_registration_length"]].describe().round(1))

# %% [markdown]
# ## 4. Where does each number come from? (four families)
# **Why this matters for the whole study:** a URL filter that has to answer before a page loads can only use numbers from the address text. Page content needs a download. Outside lookups (domain age, search-engine index, traffic rank) need a network call to a third party. Each step costs time and can be gamed differently, so I group the columns by source and test the groups separately later.

# %%
fam = pd.Series({k: len(v) for k, v in FAMILIES.items()})
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(fam.index, fam.values, color=["#5c7c8a", "#7c9aa8", "#9db4c0", "#c0504d"]); ax.invert_yaxis()
for i, v in enumerate(fam.values): ax.text(v, i, f" {v}", va="center")
ax.set_xlabel("columns")
rep.fig(fig, "family_sizes", f"The 87 columns split into four families: {', '.join(f'{k} {v}' for k, v in fam.items())}. Only the first two can be computed from the address alone, which is {fam.iloc[:2].sum()} columns.", "0. What we have")

# %% [markdown]
# ## 5. A first look at the address itself

# %%
L = d.length_url.clip(upper=d.length_url.quantile(.99))
fig, ax = plt.subplots(figsize=(7, 3.4))
for lab, c in (("legitimate", LEG), ("phishing", PHI)):
    ax.hist(L[d.status == lab], bins=50, alpha=.6, color=c, label=lab, density=True)
ax.set_xlabel("URL length (characters, top 1% clipped)"); ax.set_ylabel("share of pages"); ax.legend()
med = d.groupby("status").length_url.median()
rep.fig(fig, "url_length_first_look", f"Median URL length is {med['phishing']:.0f} characters for phishing and {med['legitimate']:.0f} for legitimate pages. The two shapes overlap a lot, so length alone will not settle it.", "0. What we have")

# %%
sc = pd.crosstab(d.scheme, d.status, normalize="columns") * 100
fig, ax = plt.subplots(figsize=(5, 3))
sc.T.plot(kind="bar", ax=ax, color=["#9db4c0", "#5c7c8a"], rot=0); ax.set_ylabel("share of pages (%)"); ax.legend(title="scheme")
rep.fig(fig, "scheme_share", f"https appears on {sc.loc['https', 'phishing']:.0f}% of phishing pages and {sc.loc['https', 'legitimate']:.0f}% of legitimate ones. The gap is {abs(sc.loc['https', 'phishing'] - sc.loc['https', 'legitimate']):.0f} points, so the padlock alone is a weak clue.", "0. What we have")

# %% [markdown]
# ## What I wrote down for part 1
# * The label is 50/50 in the file; real traffic is nowhere near that. Re-weighting comes in part 2.
# * Negative values in a few columns are placeholder codes. They get handled in part 1.
# * Several columns come from outside lookups. They may be the strongest clues and also the easiest to over-trust. Part 1 checks them.
# * The first column is the web address. That allows two checks the label alone cannot: repeated websites, and near-copies of the same address.
rep.result("nb00 figures", rep.count())
