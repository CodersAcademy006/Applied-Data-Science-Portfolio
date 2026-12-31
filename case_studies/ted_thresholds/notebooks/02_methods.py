# %% [markdown]
# # 02. Build a test that stays quiet when nothing is there
# Method: fit a smooth curve to the counts around a line, leaving out the window next to it, then compare.
# Before trusting it, I run it on invented data where I know the answer, and at made-up lines in the real data.

# %%
from common import *
u = D.usable(D.notices(pd.read_parquet(D.AWARDS))); d = u[~u.exam]

# %%
sims = {"no rounding": 0.0, "some rounding": 0.15, "heavy rounding": 0.35}
rates = {}
for name, share in sims.items():
    fit, quick = [], []
    for s in range(200):
        v = B.honest(60_000, s, share)
        fit.append(B.bunching(v, 207_000)["z"]); quick.append(B.naive_z(v, 207_000))
    rates[name] = (np.mean(np.array(quick) > 1.96), np.mean(np.array(fit) > 1.96))
    fig, ax = new(); ax.hist(quick, 30, alpha=.6, label="quick test"); ax.hist(fit, 30, alpha=.6, label="curve test"); ax.axvline(1.96, color="k", ls="--"); ax.legend(); ax.set_title(f"invented data with no rule: {name}")
    mid = float(np.median(fit))
    rep.fig(fig, f"sim_{name.replace(' ', '_')}", f"With {name} and no rule at all, the quick test fires {rates[name][0]:.0%} of the time and the curve test {rates[name][1]:.0%}. The middle curve-test score is {mid:.1f}" + (", far below zero: rounding pushes this test down, so it is biased and could miss a real pile." if mid < -1 else "."), "5. Invented data")

# %%
x = np.arange(len(rates)); fig, ax = new(); ax.bar(x - .2, [r[0] * 100 for r in rates.values()], .4, label="quick"); ax.bar(x + .2, [r[1] * 100 for r in rates.values()], .4, label="curve"); ax.set_xticks(x, rates); ax.set_ylabel("% false alarms"); ax.axhline(2.5, color="k", ls="--"); ax.legend()
rep.fig(fig, "false_alarm_summary", f"Worst false-alarm rate: quick test {max(r[0] for r in rates.values()):.0%}, curve test {max(r[1] for r in rates.values()):.0%}; the target is 2.5%. It fires {rates['no rounding'][0]:.0%} with no tidy numbers at all, so tidy numbers are not the cause: the counts naturally slope across the line. H1 {'holds' if rates['heavy rounding'][0] > 2 * rates['no rounding'][0] else 'fails'}.", "5. Invented data")

# %% [markdown]
# Settings are picked on made-up lines of the real data: the one that needs the lowest score to beat 97.5% of those lines.

# %%
spread = {}
for window in [0.03, 0.05, 0.08]:
    for degree in [2, 3, 4]:
        for drop_round in [False, True]:
            vals = d.value[~D.is_round(d.value)] if drop_round else d.value
            z, _ = B.placebo(vals, 207_000, n=200, window=window, degree=degree)
            spread[(window, degree, drop_round)] = (np.quantile(z, .975), z.std())
s = pd.DataFrame(spread, index=["cut at 97.5%", "spread"]).T.sort_values("cut at 97.5%")
best = s.index[0]
for key, val in zip(["window", "degree", "drop round values"], best):
    rep.result(f"chosen {key}", float(val))
fig, ax = new(9, 6); ax.barh([f"window {w:.0%}, degree {k}, {'no tidy values' if r else 'all values'}" for w, k, r in s.index], s["cut at 97.5%"]); ax.axvline(1.96, color="k", ls="--"); ax.set_xlabel("score needed to beat 97.5% of made-up lines")
rep.fig(fig, "setting_choice", f"Best setting: window {best[0]:.0%}, curve degree {best[1]}, {'tidy values removed' if best[2] else 'all values kept'}. With it a score has to pass {s.iloc[0, 0]:.1f}; the worst setting needs {s.iloc[-1, 0]:.1f}, against a textbook 1.96.", "6. Choosing settings")

# %%
fig, ax = new()
for r, lab in [(False, "all values"), (True, "tidy values removed")]:
    vals = d.value[~D.is_round(d.value)] if r else d.value
    z, L = B.placebo(vals, 207_000, window=best[0], degree=int(best[1])); o = np.argsort(L); ax.plot(L[o], z[o], ".", label=lab)
ax.legend(); ax.axhline(1.96, color="k", ls="--"); ax.set_xlabel("made-up line, euro"); ax.set_ylabel("curve test score")
rep.fig(fig, "tidy_values_effect", f"Scores at made-up lines near EUR 207,000 with and without tidy values. The chosen setting {'removes' if best[2] else 'keeps'} them.", "6. Choosing settings")

# %%
kw = dict(window=best[0], degree=int(best[1]))
def prep(v):
    return v[~D.is_round(v)] if best[2] else v

power = {}
for grp, T in D.THRESHOLDS.items():
    vals = prep(d.value[d.group == grp].to_numpy())
    cut = np.quantile(B.placebo(vals, T, **kw)[0], .975)
    shares = [0, .1, .2, .3, .4, .6, .8]
    z = [np.median([B.bunching(B.inject(vals, T, sh, seed=k, window=best[0]), T, **kw)["z"] for k in range(15)]) for sh in shares]
    power[grp] = next((sh for sh, v in zip(shares, z) if v > cut), None)
    fig, ax = new(); ax.plot(np.array(shares) * 100, z, "o-"); ax.axhline(cut, color="k", ls="--"); ax.set_xlabel("% of notices just above that I moved just below"); ax.set_ylabel("score"); ax.set_title(grp)
    rep.fig(fig, f"power_{slug(grp)}", f"{grp}: " + (f"the first share I tried that clears the bar is {power[grp]:.0%}." if power[grp] is not None else "even moving 80% does not clear the bar, so this group is too thin to judge."), "7. What could it even see")
