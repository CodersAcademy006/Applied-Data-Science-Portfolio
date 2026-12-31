# %% [markdown]
# # 00. What is in the file
# TED is where EU public buyers publish contract notices. This file holds the award notices of 2015.
# I look at the raw rows first: what one row means, what is filled, and what looks odd.

# %%
from common import *
a = pd.read_parquet(D.AWARDS); n = D.notices(a)
a.head(10)

# %%
fig, ax = new(); miss = a.isna().mean().sort_values(); ax.barh(miss.index, miss.values * 100); ax.set_xlabel("% empty")
rep.fig(fig, "empty_cells", f"{miss.index[-1]} is empty most often ({miss.iloc[-1]:.0%}); notice value is empty in {a.value_euro.isna().mean():.0%} of award rows.", "1. The raw file")

# %%
rep.result("award rows", len(a)); rep.result("notices", len(n))
fig, ax = new(); c = n.lots.clip(upper=15).value_counts().sort_index(); ax.bar(c.index, c.values); ax.set_yscale("log"); ax.set_xlabel("award rows per notice (15 means 15 or more)")
rep.fig(fig, "rows_per_notice", f"{len(a):,} award rows collapse to {len(n):,} notices; {(n.lots == 1).mean():.0%} of notices have a single row. The thresholds apply to a whole purchase, so I count notices.", "1. The raw file")

# %%
for col, name, label in [("iso_country_code", "countries", "countries"), ("cae_type", "buyer_codes", "buyer type codes"), ("type_of_contract", "contract_types", "contract types (U supplies, S services, W works)"), ("top_type", "procedures", "procedure codes")]:
    src = {"iso_country_code": n.country, "cae_type": n.cae, "type_of_contract": n.contract, "top_type": n.procedure}[col]
    c = src.value_counts().head(20); fig, ax = new(); ax.bar(c.index.astype(str), c.values); ax.set_ylabel("notices"); ax.set_title(label)
    rep.fig(fig, name, f"Most common of the {label}: {c.index[0]} with {c.iloc[0] / len(n):.0%} of notices.", "1. The raw file")

# %%
v = n.value.dropna(); v = v[v > 0]
fig, ax = new(); ax.hist(np.log10(v), 160); ax.set_xlabel("notice value, log10 euro")
rep.fig(fig, "all_values", f"Values run from {euro(v.min())} to {euro(v.max())}; the middle one is {euro(v.median())}. The extremes look like typing mistakes, so I keep EUR 1,000 to 1 billion.", "1. The raw file")

# %%
u = D.usable(n); rep.result("usable notices", len(u))
steps = {"notices": len(n), "with a value": n.value.notna().sum(), "value in range": len(u)}
fig, ax = new(7, 3); ax.bar(steps.keys(), steps.values())
rep.fig(fig, "filter_steps", f"{len(u):,} of {len(n):,} notices ({len(u) / len(n):.0%}) have a usable value.", "1. The raw file")

# %%
same = n[(n.lot_sum > 0) & n.value.gt(0)]; r = np.log10(same.lot_sum / same.value)
fig, ax = new(); ax.hist(r.clip(-3, 3), 120); ax.set_yscale("log"); ax.set_xlabel("log10(sum of award values / notice value)")
rep.fig(fig, "value_columns_agree", f"The two value columns agree within 1% for {(abs(r) < np.log10(1.01)).mean():.0%} of notices, so neither can be taken on trust. I use the notice value.", "1. The raw file")
