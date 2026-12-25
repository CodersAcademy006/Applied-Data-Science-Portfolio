# %% [markdown]
# # Company filings, part 0: what is in the file
#
# **The job.** Guess, from the numbers in one company filing, whether the company's **next** filing will show a profit. This study is a **look-ahead audit**: it measures how much common shortcuts (random splits, careless lags, company averages built on all years) inflate the score, and then reports an honest score on a final exam made only of the newest filings.
#
# **This is a data science exercise. It gives no investment advice.** A model that guesses next quarter's profit sign says nothing about whether a share price will go up or down.
#
# **This notebook only describes the file.** No model, no labels. It also fixes two vocabulary words: a **filing** is one report a company sent to the US regulator (the SEC); **net income** is profit after all costs (negative means a loss).
#
# Source: OpenML data id 43834, "Historical Financials Data for 3000 stocks", licence CC0 (public domain), values parsed from SEC XBRL files.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from nbutil import SMOKE, paths, say, Results
from data import load_raw, clean, build, EXAM_START, FEATS
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a"
raw = load_raw()
d0, counts = clean(raw)
d = build(d0)
S = "0. What we have"
print("smoke run" if SMOKE else "full run", "|", len(raw), "raw rows |", raw.stock.nunique(), "companies")

# %% [markdown]
# ## 1. Size and shape

# %%
R["raw rows"] = len(raw); R["raw columns"] = raw.shape[1] - 1   # the loader adds one parsed-date column
R["companies"] = int(raw.stock.nunique())
R["first filing date"] = str(raw.fd.min().date()); R["last filing date"] = str(raw.fd.max().date())
say(f"**{len(raw):,} rows, {raw.shape[1]-1} columns, {raw.stock.nunique():,} companies, filings from {raw.fd.min().date()} to {raw.fd.max().date()}.** Each row is one filing. Of the 45 columns, 42 are numbers, one is the filing date, one is the ticker (`stock`), and one (`operatingcycle`) is text that is almost always empty.")
yr = raw.fd.dt.year.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.bar(yr.index, yr.values, color=BLUE); ax.set_xlabel("filing year"); ax.set_ylabel("filings")
rep.fig(fig, "filings_per_year", f"Filings per year rise from {yr.get(2009, 0):,} in 2009 to a peak of {yr.max():,} in {yr.idxmax()}; {yr[yr.index <= 2008].sum()} filings are older than 2009 and the file stops in {raw.fd.max().strftime('%B %Y')} ({yr.get(2020, 0):,} filings in 2020).", S)

per = raw.groupby("stock").size()
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(per.clip(upper=60), bins=40, color=BLUE); ax.set_xlabel("filings per company (capped at 60)"); ax.set_ylabel("companies")
R["median filings per company"] = float(per.median())
rep.fig(fig, "filings_per_company", f"The typical company has {per.median():.0f} filings (about {per.median()/4:.1f} years of quarters); {(per < 8).sum()} companies have fewer than 8 and the busiest has {per.max()}.", S)

mon = raw.fd.dt.month.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(mon.index, mon.values, color=[RED if m in (2, 3) else BLUE for m in mon.index]); ax.set_xticks(range(1, 13)); ax.set_xlabel("calendar month of filing"); ax.set_ylabel("filings")
top3 = mon.sort_values(ascending=False).head(3).index.tolist()
rep.fig(fig, "filings_per_month", f"Filings pile up in months {sorted(top3)} (the three busiest hold {mon.loc[top3].sum()/mon.sum():.0%} of all rows), the usual deadlines after a quarter ends. February and March (red) hold {mon.loc[[2,3]].sum():,} rows and are mostly yearly reports, which can carry yearly totals.", S)

# %% [markdown]
# ## 2. Gaps: what is empty
# The source says about half the cells are empty because the parser missed the field or the filing never contained it. **Empty here does not mean zero.** The model code later keeps empty as empty.

# %%
num = raw.drop(columns=["Unnamed:_0", "stock", "filing_date", "fd", "operatingcycle"])
fill = num.notna().mean().sort_values()
fig, ax = plt.subplots(figsize=(7, 9)); ax.barh(fill.index, fill.values, color=BLUE); ax.set_xlabel("share of rows with a value"); ax.tick_params(axis="y", labelsize=7)
R["share of cells filled"] = float(num.notna().mean().mean())
rep.fig(fig, "fill_by_column", f"On average {num.notna().mean().mean():.0%} of cells are filled. Total assets (`liabilitiesandstockholdersequity`) is filled in {fill['liabilitiesandstockholdersequity']:.0%} of rows, net income in {fill['netincomeloss']:.0%}, revenues in {fill['revenues']:.0%}, and {int((fill < 0.1).sum())} columns are filled in under 10% of rows.", S)
nf = num.notna().sum(axis=1)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(nf, bins=range(0, 44), color=BLUE); ax.set_xlabel("columns filled in one row (of 41 numbers)"); ax.set_ylabel("filings")
rep.fig(fig, "filled_per_row", f"A typical filing has {nf.median():.0f} of its 41 numbers filled (middle value); the fullest has {nf.max()} and {(nf <= 10).sum():,} rows have 10 or fewer.", S)

# %% [markdown]
# ## 3. Cleaning audit
# Two problems in the rows themselves: **exact repeats** (same row twice) and **conflicting same-day rows** (same company, same day, different numbers). For the second kind the code keeps the row with the most filled cells.

# %%
for k, v in counts.items(): R[k] = v
fig, ax = plt.subplots(figsize=(7, 3)); ks = list(counts)[1:]; ax.barh(ks, [counts[k] for k in ks], color=RED); ax.set_xlabel("rows")
rep.fig(fig, "cleaning_counts", f"Cleaning removes {counts['exact repeated rows dropped']} exact repeats and {counts['same-day conflicting rows dropped']} conflicting same-day rows out of {counts['raw rows']:,}, so {len(d0):,} filings remain ({(1-len(d0)/counts['raw rows']):.2%} dropped).", S)

# %% [markdown]
# ## 4. The file is stored newest first
# Inside each company the rows run from the newest filing to the oldest. Anyone who builds a "previous quarter" column with a plain `shift(1)` on the file as it comes then gets the **next** quarter, a look-ahead bug. Notebook 2 measures what that bug is worth. Here we only check how common the newest-first order is.

# %%
rawc = raw.copy()
down = rawc.groupby("stock", sort=False).fd.apply(lambda x: (x.diff().dt.days.dropna() < 0).mean()).dropna()
R["share of companies stored mostly newest-first"] = float((down > .5).mean())
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(down, bins=30, color=BLUE); ax.set_xlabel("share of a company's row-to-row steps that go back in time"); ax.set_ylabel("companies")
rep.fig(fig, "file_order_descending", f"In {(down > .5).mean():.1%} of companies most steps from one row to the next go back in time (median {down.median():.0%} of steps). A plain `shift(1)` in file order therefore returns a later filing.", S)

# %% [markdown]
# ## 5. Repeated numbers: are the figures fresh?
# Many balance-sheet values equal the value in the company's previous filing. A company's assets rarely stay exactly equal, so this points to the parser carrying an old number forward. The ratio `stale_share` (share of six balance-sheet fields equal to last filing's value) is kept as a feature and audited later.

# %%
from data import STALE_COLS
g = d.groupby("stock", sort=False)
st = pd.Series({c: float(((d[c] == g[c].shift(1)) & d[c].notna()).sum() / d[c].notna().sum()) for c in STALE_COLS}).sort_values()
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(st.index, st.values, color=RED); ax.set_xlabel("share of filled values identical to the previous filing")
R["stale share mean"] = float(d.stale_share.mean())
rep.fig(fig, "stale_by_column", f"Between {st.min():.0%} ({st.idxmin()}) and {st.max():.0%} ({st.idxmax()}) of filled balance-sheet values equal the previous filing's value to the last digit. Averaged over the six fields the share is {d.stale_share.mean():.0%}.", S)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(d.stale_share.dropna(), bins=20, color=BLUE); ax.set_xlabel("stale share of a filing (0 = all fresh, 1 = all repeated)"); ax.set_ylabel("filings")
rep.fig(fig, "stale_share_hist", f"{(d.stale_share == 0).mean():.0%} of filings have no repeated field and {(d.stale_share >= .5).mean():.0%} repeat at least half of their six fields.", S)

# %% [markdown]
# ## 6. Scale and sign of total assets
# Ratios need a denominator. Total assets should be positive. A negative or zero value is a parsing fault, and those rows get no ratios and no label.

# %%
A = d.liabilitiesandstockholdersequity
R["rows with non-positive total assets"] = int((A <= 0).sum()); R["rows with missing total assets"] = int(A.isna().sum())
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(np.log10(A[A > 0]), bins=60, color=BLUE); ax.set_xlabel("log10 of total assets (6 = one million, 9 = one billion)"); ax.set_ylabel("filings")
rep.fig(fig, "assets_scale", f"Total assets span from 10^{np.log10(A[A>0]).min():.0f} to 10^{np.log10(A[A>0]).max():.0f}; the middle filing has {A.median()/1e6:,.0f} million. {(A <= 0).sum():,} rows have zero or negative total assets and {A.isna().sum()} have none.", S)

# %% [markdown]
# ## 7. How the label is built (one company)
# For each filing the label is whether the **next filing of the same company** shows net income above zero. A label is only accepted when the next filing came 20 to 200 days later (a normal quarterly step). The day the label becomes known is the next filing's date, which is what the exam purge uses later.

# %%
cnt = d[d.y.notna()].groupby("stock").size()
tk = cnt[(cnt >= 28)].index[3]
e = d[d.stock == tk].tail(24)
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.bar(e.fd, e.netincomeloss / 1e6, width=60, color=[GREEN if v > 0 else RED for v in e.netincomeloss.fillna(0)]); ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("net income (million)"); ax.set_title(f"company {tk}: green = profit, red = loss", fontsize=9)
ex_row = e.dropna(subset=["y"]).iloc[-2]
rep.fig(fig, "label_example", f"Example company {tk}: the filing dated {ex_row.fd.date()} shows net income of {ex_row.netincomeloss/1e6:,.1f} million; its label is {'profit' if ex_row.y == 1 else 'loss'} because the next filing ({ex_row.next_fd.date()}, {int(ex_row.gap_next)} days later) shows {ex_row.next_ni/1e6:,.1f} million.", S)
L = d[d.y.notna()]
gp = d.gap_next.dropna()
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(gp.clip(upper=250), bins=60, color=BLUE); ax.axvline(20, color=RED); ax.axvline(200, color=RED); ax.set_xlabel("days to the company's next filing (capped at 250)"); ax.set_ylabel("filings")
R["labelled rows"] = len(L); R["share profitable next filing (all labelled)"] = float(L.y.mean())
rep.fig(fig, "gap_to_next", f"The median gap to the next filing is {gp.median():.0f} days; {gp.between(20,200).mean():.1%} of gaps fall between 20 and 200 days (red lines). {len(L):,} filings get a label; {L.y.mean():.1%} of them are followed by a profit.", S)
say(f"**Result of notebook 0.** {len(L):,} labelled filings out of {len(d):,}. {L.y.mean():.1%} are followed by a profitable filing, so a coin-flip rule 'always say profit' is right about that often. Next: audit and patterns, using only the older part of the data.")
