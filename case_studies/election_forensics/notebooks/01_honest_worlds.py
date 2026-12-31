# %% [markdown]
# # Part 1: clean, look, guess, then test against honest elections
#
# Two words used all the way through:
# * **turnout** = ballots found in the boxes divided by the voters on the roll,
# * **share** = leader's votes divided by ballots found in the boxes.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from lib import *
rep = Report(PROJ)
S = "1. Cleaning and looking"
_, log = clean()
d = load()
print(log)

# %%
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(list(log), list(log.values()), color="#c9a45c"); ax.invert_yaxis(); ax.set_xlabel("stations removed")
for i, v in enumerate(log.values()): ax.text(v, i, f" {v:,}", va="center", fontsize=8)
ax.margins(x=.15)
rep.fig(fig, "cleaning_rules", f"The cleaning rules remove {sum(log.values()):,} of {len(d) + sum(log.values()):,} stations, leaving {len(d):,}. A rule removes a row only when a ratio cannot be computed or the protocol contradicts itself.", S)
rep.result("stations after cleaning", int(len(d)))

# %% [markdown]
# ## Looking closely
# A histogram with very thin bins (0.1 of a percentage point) shows the famous spikes at whole numbers.

# %%
for col, name, lab in [("turnout", "turnout_fine", "turnout, %"), ("share", "share_fine", "leader share, %")]:
    x = d[col] * 100
    h, e = np.histogram(x, bins=np.arange(49.95, 100.1, .1))
    c = (e[:-1] + e[1:]) / 2
    whole = np.abs(c - np.round(c)) < .01
    five = whole & (np.round(c) % 5 == 0)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(c, h, lw=.7, color="#4a6f8a"); ax.scatter(c[five], h[five], color="#c0504d", s=18, zorder=3); ax.set_xlabel(lab + " (0.1 point bins, red dots at multiples of 5)"); ax.set_ylabel("stations")
    near = np.array([(h[max(i - 4, 0):i].sum() + h[i + 1:i + 5].sum()) / max(len(h[max(i - 4, 0):i]) + len(h[i + 1:i + 5]), 1) for i in range(len(h))])
    rat = h[five].sum() / near[five].sum()
    rep.fig(fig, name, f"Bins sitting exactly on a multiple of 5 hold {rat:.1f} times as many stations as their neighbours ({lab.split(',')[0]}, between 50% and 100%). Whether that is surprising depends on what an honest election would show, tested below.", S)
    rep.result(f"multiple-of-5 bin ratio, {col}", float(rat))

# %%
fig, ax = plt.subplots(figsize=(7, 5.6))
hb = ax.hexbin(d.turnout * 100, d.share * 100, gridsize=90, bins="log", cmap="viridis")
ax.set_xlabel("turnout, %"); ax.set_ylabel("leader share, %"); fig.colorbar(hb, ax=ax, label="stations (log scale)")
corner = ((d.turnout > .8) & (d.share > .8)).mean()
r = np.corrcoef(d.turnout, d.share)[0, 1]
rep.fig(fig, "fingerprint", f"The turnout against share picture (the usual 'fingerprint') has a tail towards the top right: {corner:.1%} of stations are above 80% on both, and the two ratios correlate at {r:.2f}.", S)
rep.result("station correlation turnout vs share", float(r)); rep.result("share of stations above 80/80", float(corner))

# %%
q = pd.qcut(d.registered_voters, 4, labels=["smallest quarter", "second", "third", "largest quarter"])
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, lab in zip(axs, q.cat.categories):
    ax.hexbin(d.turnout[q == lab] * 100, d.share[q == lab] * 100, gridsize=45, bins="log", extent=(0, 100, 0, 100)); ax.set_title(lab, fontsize=9); ax.set_xlabel("turnout, %")
axs[0].set_ylabel("leader share, %")
corners = [((d.turnout[q == l] > .8) & (d.share[q == l] > .8)).mean() for l in q.cat.categories]
rep.fig(fig, "fingerprint_by_size", "The top right corner depends on station size: stations above 80/80 are " + ", ".join(f"{v:.0%}" for v in corners) + " from the smallest quarter to the largest.", S)

# %% [markdown]
# Arithmetic alone creates round percentages in small places: with 20 ballots every possible share is a multiple of 5.

# %%
ns = np.arange(10, 1501)
exact = np.array([hit(np.arange(n + 1), np.full(n + 1, n)).mean() for n in ns])
real = d.assign(h=hit(d.ballots.values, d.registered_voters.values)).groupby(pd.cut(d.registered_voters, [0, 100, 200, 400, 700, 1000, 1500, 2500, 9000])).h.mean()
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
axs[0].plot(ns, exact * 100, lw=.6, color="#4a6f8a"); axs[0].set_xlabel("ballots or voters (the bottom of the fraction)"); axs[0].set_ylabel("% of possible counts within 0.05 of a whole %")
axs[0].axhline(10, color="#c0504d", lw=1)
axs[1].bar(range(len(real)), real.values * 100, color="#4a6f8a"); axs[1].set_xticks(range(len(real))); axs[1].set_xticklabels([f"{int(i.left)}-{int(i.right)}" for i in real.index], rotation=45, fontsize=8); axs[1].axhline(10, color="#c0504d", lw=1); axs[1].set_ylabel("% of real stations with whole turnout")
rep.fig(fig, "arithmetic_artefact", f"The share of possible counts that give a whole percentage swings from {exact.min():.0%} to {exact.max():.0%} with the size of the denominator, so a flat '10% by chance' rule (red line) is wrong for small stations. Real stations show {real.iloc[0]:.0%} in the smallest band and {real.iloc[-1]:.0%} in the largest.", S)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, col, name in [(axs[0], "turnout", "turnout"), (axs[1], "share", "leader share")]:
    g = d.groupby(q)[col].quantile([.1, .5, .9]).unstack() * 100
    ax.errorbar(range(4), g[.5], yerr=[g[.5] - g[.1], g[.9] - g[.5]], fmt="o", color="#4a6f8a", capsize=4); ax.set_xticks(range(4)); ax.set_xticklabels(g.index, fontsize=7); ax.set_title(name + " (median, 10th to 90th)")
m = d.groupby(q).turnout.median()
rep.fig(fig, "size_effects", f"Small stations vote more: median turnout is {m.iloc[0]:.0%} in the smallest quarter and {m.iloc[-1]:.0%} in the largest. The simulated worlds below keep each station's real roll but do not tie turnout to size, a gap in them.", S)

# %%
sp = d.groupby("g").turnout.quantile([.25, .75]).unstack(); sp = (sp[.75] - sp[.25]) * 100
rr = d.groupby("g").apply(lambda x: np.corrcoef(x.turnout, x.share)[0, 1])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
axs[0].hist(sp, bins=25, color="#4a6f8a"); axs[0].set_xlabel("spread of turnout inside a region, points (middle half)")
axs[1].hist(rr, bins=25, color="#4a6f8a"); axs[1].set_xlabel("turnout/share correlation inside a region"); axs[1].axvline(0, color="#c0504d")
rep.fig(fig, "inside_regions", f"Inside regions the spread of turnout ranges from {sp.min():.0f} to {sp.max():.0f} points, and {(rr > 0).mean():.0%} of regions show a positive link between turnout and share. Honest causes (town against village) can produce that sign too.", S)
rep.result("regions with positive correlation", float((rr > 0).mean()))

# %%
v = d.putin[d.putin >= 100]
ld = np.bincount(v % 10, minlength=10) / len(v)
s2 = (v // 10 ** (np.floor(np.log10(v)).astype(int) - 1)) % 10
sd = np.bincount(s2, minlength=10) / len(v)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
axs[0].bar(range(10), ld * 100, color="#4a6f8a"); axs[0].axhline(10, color="#c0504d"); axs[0].set_title("last digit of leader votes (100+)"); axs[0].set_ylim(8, 12)
axs[1].bar(range(10), sd * 100, color="#4a6f8a"); axs[1].plot(range(10), BENF2 * 100, color="#c0504d", marker="o"); axs[1].set_title("second digit (red: Benford)"); axs[1].set_ylim(0, 16)
rep.fig(fig, "digits", f"Last digits range from {ld.min():.1%} to {ld.max():.1%} against 10% expected; second digits miss Benford's curve by up to {np.abs(sd - BENF2).max() * 100:.1f} percentage points. Both are digit tests people run on this kind of table.", S)

# %% [markdown]
# ## Guesses, written down before testing
# The honest worlds are described in `src/lib.py`. In short: **W0** one national coin; **W1** stations spread around one national level;
# **W2** regions differ; **W3** local commissions differ and turnout and share are linked inside them (the most realistic);
# **WX** is W2 plus 6% "closed places" (hospitals, ships, army units). WX stays out of model training in parts 2 and 3.
# All worlds keep the real voter rolls and are built with medians, so a minority of strange stations has little pull.
#
# * **G1** The textbook integer-peak rule (10% chance) fires on more than 5% of honest region-sized samples.
# * **G2** The Monte Carlo integer rule stays at or below 10% false alarms in every honest world.
# * **G3** In W3 the "turnout and share move together" rule fires on most honest regions.
# * **G4** The Shpilkin excess rule fires more often in W3 than in W2.
# * **G5** The second digit Benford rule fires on more than a quarter of honest regions.
# * **G6** The real national integer peak excess is larger than anything seen in any honest world.

# %%
t0 = time.time()
rng = np.random.default_rng(SEED)
W = Worlds(d)
G = d.g.max() + 1
worlds = list(Worlds.LABELS)
nat_rows, reg_rows, samples = [], [], {}
for w in worlds:
    for i in range(40):
        b, v = W.sample(rng, w)
        if i == 0: samples[w] = (b, v)
        nat_rows.append(detect(rng, W.reg, b, v, K=5).assign(world=w))
        if i < 20:
            reg_rows.append(detect(rng, W.reg, b, v, W.g, G, K=5).assign(world=w, region=np.arange(G), sim=i))
nat, regs = pd.concat(nat_rows, ignore_index=True), pd.concat(reg_rows, ignore_index=True)
real_nat = detect(rng, W.reg, d.ballots.values, d.putin.values, K=40).iloc[0]
real_reg = detect(rng, W.reg, d.ballots.values, d.putin.values, W.g, G, K=40)
nat.to_parquet(PROJ / "data" / "nat.parquet"); regs.to_parquet(PROJ / "data" / "regs.parquet")
real_reg.to_parquet(PROJ / "data" / "real_reg.parquet"); real_nat.to_frame("real").to_parquet(PROJ / "data" / "real_nat.parquet")
print(f"{time.time() - t0:.0f}s", len(nat), "national and", len(regs), "regional honest samples")

# %%
S = "2. Honest worlds"
fig, axs = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True, sharey=True)
panels = [("real", d.ballots.values, d.putin.values)] + [(w, *samples[w]) for w in worlds]
for ax, (w, b, v) in zip(axs.ravel(), panels):
    ax.hexbin(b / W.reg * 100, v / np.maximum(b, 1) * 100, gridsize=60, bins="log", extent=(0, 100, 0, 100)); ax.set_title("real protocols" if w == "real" else f"{w}: {Worlds.LABELS[w]}", fontsize=9)
for ax in axs[1]: ax.set_xlabel("turnout, %")
for ax in axs[:, 0]: ax.set_ylabel("leader share, %")
corn = {w: ((b / W.reg > .8) & (v / np.maximum(b, 1) > .8)).mean() for w, b, v in panels}
rep.fig(fig, "fingerprints_real_and_honest", f"One simulated election per honest world beside the real one. Stations above 80/80: real {corn['real']:.1%}, one coin {corn['W0']:.1%}, local world W3 {corn['W3']:.1%}, closed places WX {corn['WX']:.1%}.", S)

# %%
fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
bins = np.arange(49.95, 100.1, .1)
for ax, (lab, b, v) in zip(axs, [("real protocols", d.ballots.values, d.putin.values), ("honest world W3", *samples["W3"])]):
    ax.hist(b / W.reg * 100, bins=bins, color="#4a6f8a"); ax.set_title(lab + ": turnout in 0.1 point bins", fontsize=10); ax.set_ylabel("stations")
axs[1].set_xlabel("turnout, %")
def five_ratio(t):
    h, e = np.histogram(t * 100, bins=bins); c = (e[:-1] + e[1:]) / 2
    idx = np.flatnonzero((np.abs(c - np.round(c)) < .01) & (np.round(c) % 5 == 0))
    return h[idx].sum() / max(sum((h[max(i - 4, 0):i].sum() + h[i + 1:i + 5].sum()) / (len(h[max(i - 4, 0):i]) + len(h[i + 1:i + 5])) for i in idx), 1)
a, b_ = five_ratio(d.turnout.values), five_ratio(samples["W3"][0] / W.reg)
rep.fig(fig, "spikes_real_vs_honest", f"On the same station rolls, the bins at multiples of 5 are {a:.1f} times their neighbours in the real table and {b_:.1f} times in an honest simulated election.", S)

# %%
colors = ["#bbbbbb", "#9db4c0", "#6f8f9f", "#3f6274", "#c9a45c"]
def national_panels(keys, name, text):
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    for ax, k in zip(axs.ravel(), keys):
        for i, w in enumerate(worlds):
            x = nat[nat.world == w][k]
            ax.scatter(x, np.full(len(x), i), s=8, color=colors[i])
        ax.axvline(real_nat[k], color="#c0504d", lw=2); ax.axvline(DETECTORS[k][1], color="black", ls="--", lw=1)
        ax.set_yticks(range(len(worlds))); ax.set_yticklabels(worlds); ax.set_title(DETECTORS[k][0], fontsize=9)
        if k not in ("corner", "shpilkin"): ax.set_xscale("symlog")
    above = {k: int((nat[k] >= real_nat[k]).sum()) for k in keys}
    rep.fig(fig, name, text + " Red is the real table, dashed black the textbook threshold, dots are honest elections. Honest elections at or above the real value: " + "; ".join(f"{DETECTORS[k][0].split(' (')[0]} {above[k]} of {len(nat)}" for k in keys) + ".", S)
national_panels(NAMES[:4], "national_checks_a", "National values of four checks.")
national_panels(NAMES[4:], "national_checks_b", "National values of the other four checks.")

# %%
fa = fires(regs).groupby(regs.world).mean().loc[worlds]
fig, ax = plt.subplots(figsize=(10, 4.4))
im = ax.imshow(fa.values * 100, cmap="OrRd", vmin=0, vmax=100, aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(NAMES))); ax.set_xticklabels([DETECTORS[k][0].replace(" (", "\n(") for k in NAMES], rotation=40, ha="right", fontsize=8); ax.set_yticks(range(len(worlds))); ax.set_yticklabels([f"{w}: {Worlds.LABELS[w]}" for w in worlds], fontsize=8)
for i in range(len(worlds)):
    for j in range(len(NAMES)): ax.text(j, i, f"{fa.values[i, j] * 100:.0f}", ha="center", va="center", fontsize=8, color="white" if fa.values[i, j] > .6 else "black")
fig.colorbar(im, ax=ax, label="% of honest regions flagged")
rep.fig(fig, "false_alarm_table", f"False alarm rate of each textbook rule on honest region-sized samples. The worst cell is {fa.values.max():.0%} ({DETECTORS[fa.max().idxmax()][0]}), and in the most realistic world W3 the rules flag between {fa.loc['W3'].min():.0%} and {fa.loc['W3'].max():.0%} of honest regions.", S)
for k in NAMES:
    rep.result(f"false alarm W3, {k}", float(fa.loc["W3", k]))
    rep.result(f"false alarm worst world, {k}", float(fa[k].max()))

# %%
anyf = fires(regs).any(axis=1).groupby(regs.world).mean().loc[worlds]
cnt = fires(regs).sum(axis=1)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].bar(worlds, anyf * 100, color=colors); axs[0].set_ylabel("% of honest regions with at least one flag")
for i, v in enumerate(anyf): axs[0].text(i, v * 100, f"{v:.0%}", ha="center", va="bottom", fontsize=8)
for i, w in enumerate(worlds):
    h = np.bincount(cnt[regs.world == w], minlength=9) / (regs.world == w).sum()
    axs[1].plot(range(len(h)), h * 100, color=colors[i] if w != "W0" else "black", marker=".", label=w)
axs[1].set_xlabel("number of checks firing on one honest region"); axs[1].set_ylabel("% of regions"); axs[1].legend(fontsize=8)
rep.fig(fig, "any_flag", f"Running all eight rules and reporting any hit flags {anyf.min():.0%} to {anyf.max():.0%} of honest regions, depending on the world. A long list of tests makes a flag almost certain.", S)
rep.result("any rule fires, W3", float(anyf["W3"])); rep.result("any rule fires, WX", float(anyf["WX"]))

# %%
rf = fires(real_reg)
comp = pd.DataFrame({"real regions": rf.mean(), "honest W3": fa.loc["W3"], "honest WX": fa.loc["WX"]}).loc[NAMES]
fig, ax = plt.subplots(figsize=(10, 4.6))
y = np.arange(len(NAMES))
for i, c in enumerate(comp): ax.barh(y + (i - 1) * .27, comp[c] * 100, height=.27, label=c, color=["#c0504d", "#3f6274", "#c9a45c"][i])
ax.set_yticks(y); ax.set_yticklabels([DETECTORS[k][0] for k in NAMES], fontsize=8); ax.invert_yaxis(); ax.set_xlabel("% of regions flagged"); ax.legend(fontsize=8)
ex = (comp["real regions"] - comp[["honest W3", "honest WX"]].max(axis=1)).sort_values(ascending=False)
rep.fig(fig, "real_vs_honest_flag_rates", f"Real regions are flagged more often than honest ones most clearly by '{DETECTORS[ex.index[0]][0]}' ({comp['real regions'][ex.index[0]]:.0%} against at most {comp.loc[ex.index[0], ['honest W3','honest WX']].max():.0%}), and least by '{DETECTORS[ex.index[-1]][0]}' ({comp['real regions'][ex.index[-1]]:.0%} against {comp.loc[ex.index[-1], ['honest W3','honest WX']].max():.0%}).", S)
for k in NAMES: rep.result(f"real regions flagged, {k}", float(rf[k].mean()))

# %% [markdown]
# ## Verdicts

# %%
exceed = bool(real_nat["int_mc"] > nat.int_mc.max())
verdicts = [
 ("G1", "textbook integer rule fires on more than 5% of honest regions", fa.int_naive.max() > .05, f"highest rate over worlds {fa.int_naive.max():.1%}, in W3 {fa.int_naive['W3']:.1%}"),
 ("G2", "Monte Carlo integer rule stays at or below 10% in every honest world", fa.int_mc.max() <= .10, f"highest rate {fa.int_mc.max():.1%}"),
 ("G3", "in W3 the correlation rule fires on most honest regions", fa['corr']['W3'] > .5, f"rate {fa['corr']['W3']:.1%}"),
 ("G4", "Shpilkin rule fires more in W3 than in W2", fa.shpilkin['W3'] > fa.shpilkin['W2'], f"{fa.shpilkin['W3']:.1%} against {fa.shpilkin['W2']:.1%}"),
 ("G5", "second digit rule fires on more than a quarter of honest regions", fa.digit2.drop('W0').max() > .25, f"highest rate outside W0 {fa.digit2.drop('W0').max():.1%}"),
 ("G6", "real integer peak excess is larger than in every honest election", exceed, f"real z {real_nat['int_mc']:.1f}, largest honest z {nat.int_mc.max():.1f} over {len(nat)} elections")]
vt = pd.DataFrame(verdicts, columns=["guess", "statement", "held", "evidence"])
fig, ax = plt.subplots(figsize=(13, 3)); ax.axis("off")
tb = ax.table(cellText=[[g, s, "held" if h else "failed", e] for g, s, h, e in verdicts], colLabels=["", "guess", "verdict", "evidence"], colWidths=[.04, .55, .07, .34], loc="center", cellLoc="left")
tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.5)
rep.fig(fig, "verdicts", f"{int(vt.held.sum())} of {len(vt)} guesses held; failed: {', '.join(vt.guess[~vt.held]) or 'none'}.", S)
rep.result("guesses held", int(vt.held.sum())); rep.result("real integer z (Monte Carlo)", float(real_nat["int_mc"])); rep.result("largest honest integer z", float(nat.int_mc.max()))
for r_ in vt.itertuples(): print(r_.guess, "HELD" if r_.held else "FAILED", "|", r_.statement, "|", r_.evidence)
