# %% [markdown]
# # 01. Look hard before testing
# Half of the notices are sealed for notebook 03. Everything here uses the other half.
# Guesses, written down before any test:
# * H1: people type tidy numbers, and that alone makes spikes.
# * H2: the quick test (below the line busier than above) fires at many made-up lines too.
# * H3: at least one real threshold shows more notices just below it than a smooth curve expects.

# %%
from common import *
u = D.usable(D.notices(pd.read_parquet(D.AWARDS))); d = u[~u.exam]
rd = D.is_round(d.value)

# %%
top = d.value.value_counts().head(15)
fig, ax = new(); ax.barh([euro(x) for x in top.index][::-1], top.values[::-1]); ax.set_xlabel("notices with exactly this value")
rep.fig(fig, "favourite_values", f"The most typed value is {euro(top.index[0])} ({top.iloc[0]} notices). {rd.mean():.1%} of values are exact multiples of 5,000.", "2. Tidy numbers")
rep.result("share of values that are multiples of 5,000", float(rd.mean()))

# %%
for lo, hi, name in [(100_000, 170_000, "zoom_central"), (170_000, 250_000, "zoom_other"), (370_000, 460_000, "zoom_utilities")]:
    s = d.value[(d.value >= lo) & (d.value < hi)]; fig, ax = new(); ax.hist(s, np.arange(lo, hi + 1, 1_000)); ax.set_xlabel("euro, bins of 1,000")
    rep.fig(fig, name, f"Between {euro(lo)} and {euro(hi)}, {D.is_round(s).mean():.0%} of notices are exact multiples of 5,000.", "2. Tidy numbers")

# %%
g = d.groupby("country").value.apply(lambda s: D.is_round(s).mean()); g = g[d.country.value_counts() >= 1000].sort_values()
fig, ax = new(); ax.bar(g.index, g.values * 100); ax.set_ylabel("% multiples of 5,000")
rep.fig(fig, "rounding_by_country", f"Tidy euro values range from {g.iloc[0]:.0%} ({g.index[0]}) to {g.iloc[-1]:.0%} ({g.index[-1]}). Countries with their own currency look untidy partly because values were converted to euro.", "2. Tidy numbers")

# %%
for grp, T in D.THRESHOLDS.items():
    s = d.value[d.group == grp]
    fig, ax = new(); ax.hist(np.log10(s), 140); ax.axvline(np.log10(T), color="k"); ax.set_xlabel("log10 euro, line at the threshold"); ax.set_title(grp)
    rep.fig(fig, f"values_{slug(grp)}", f"{grp}: {len(s):,} notices, {(s < T).mean():.0%} of them below {euro(T)}. Publishing below the line is voluntary, so the left side is only what buyers chose to send.", "3. Each group and its line")
    near = s[(s > T * 0.7) & (s < T * 1.3)]
    fig, ax = new(); ax.hist(near, 60); ax.axvline(T, color="k"); ax.set_title(f"{grp}: within 30% of the line")
    below, above = ((s >= T * .95) & (s < T)).sum(), ((s >= T) & (s < T * 1.05)).sum()
    rep.fig(fig, f"near_{slug(grp)}", f"Within 5% of {euro(T)}: {below} notices just below and {above} just above.", "3. Each group and its line")

# %%
z = {g: B.naive_z(d.value[d.group == g], T) for g, T in D.THRESHOLDS.items()}
fig, ax = new(); ax.barh(list(z), list(z.values())); ax.axvline(1.96, color="k", ls="--"); ax.set_xlabel("quick test score (above 1.96 usually gets called suspicious)")
rep.fig(fig, "quick_test_real", f"The quick test passes 1.96 for {sum(v > 1.96 for v in z.values())} of 4 groups. Notebook 02 asks how much that means.", "4. The quick test")

# %%
rng = np.random.default_rng(0); lines = np.exp(rng.uniform(np.log(30_000), np.log(2e6), 400))
zz = np.array([B.naive_z(d.value, L) for L in lines]); share = float((zz > 1.96).mean())
fig, ax = new(); ax.hist(zz, 50); ax.axvline(1.96, color="k", ls="--"); ax.set_xlabel("quick test score at made-up lines")
rep.fig(fig, "quick_test_fake_lines", f"At 400 made-up lines the quick test still fires {share:.0%} of the time, against 2.5% for a test that works. H2 {'holds' if share > 0.1 else 'fails'}.", "4. The quick test")
rep.result("quick test fire rate at made-up lines", share)

# %%
fig, ax = new(); ax.scatter(lines, zz, s=8); ax.set_xscale("log"); ax.axhline(1.96, color="k", ls="--"); ax.set_xlabel("made-up line, euro"); ax.set_ylabel("score")
top_line = lines[np.argmax(zz)]
rep.fig(fig, "quick_test_by_line", f"The strongest false alarm is at {euro(top_line)} (score {zz.max():.1f}), a place with no rule I know of.", "4. The quick test")
