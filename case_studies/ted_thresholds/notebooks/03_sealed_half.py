# %% [markdown]
# # 03. The sealed half, opened once
# Settings come from notebook 02. A real line counts as unusual only if its score beats 97.5% of made-up lines nearby.

# %%
from common import *
u = D.usable(D.notices(pd.read_parquet(D.AWARDS))); e = u[u.exam]
window, degree, drop = rep.res["chosen window"], int(rep.res["chosen degree"]), bool(rep.res["chosen drop round values"])
kw = dict(window=window, degree=degree)
def prep(v):
    v = np.asarray(v, float)
    return v[~D.is_round(v)] if drop else v

# %%
out = {}
for grp, T in D.THRESHOLDS.items():
    vals = prep(e.value[e.group == grp])
    r = B.bunching(vals, T, **kw); z, _ = B.placebo(vals, T, **kw); cut = np.quantile(z, .975)
    out[grp] = (r, cut, float((z >= r["z"]).mean()))
    rep.result(f"EXAM {grp}: below ratio", float(r["below"])); rep.result(f"EXAM {grp}: score", float(r["z"])); rep.result(f"EXAM {grp}: score needed", float(cut))
    fig, ax = new(); x = T * np.exp(r["mid"]); ax.bar(x, r["h"], width=x * .024, color=np.where(r["out"], "C1", "C0")); ax.plot(x, r["fit"], "k"); ax.axvline(T, color="k", ls=":"); ax.set_title(grp)
    rep.fig(fig, f"exam_curve_{slug(grp)}", f"{grp}: {r['seen']:.0f} notices in the window below the line, {r['expected']:.0f} expected ({r['below']:.2f} times).", "8. Sealed half")
    fig, ax = new(); ax.hist(z, 30); ax.axvline(r["z"], color="C3", lw=2); ax.axvline(cut, color="k", ls="--")
    rep.fig(fig, f"exam_placebo_{slug(grp)}", f"{grp}: real line scores {r['z']:.1f} (red), the bar is {cut:.1f}; {out[grp][2]:.0%} of made-up lines score as high. {'Unusual.' if r['z'] > cut else 'Nothing unusual.'}", "8. Sealed half")

# %%
hits = [g for g, (r, cut, p) in out.items() if r["z"] > cut]
rep.result("EXAM unusual groups", len(hits))
fig, ax = new(); ax.barh(list(out), [o[0]["z"] for o in out.values()]); ax.plot([o[1] for o in out.values()], list(out), "k|", ms=30)
rep.fig(fig, "exam_summary", f"{len(hits)} of 4 lines beat their own bar (black marks){': ' + ', '.join(hits) if hits else ''}. H3 {'holds' if hits else 'fails'}.", "8. Sealed half")

# %%
for window_i in [0.03, 0.05, 0.08]:
    z = {g: B.bunching(prep(e.value[e.group == g]), T, window=window_i, degree=degree)["z"] for g, T in D.THRESHOLDS.items()}
    fig, ax = new(); ax.barh(list(z), list(z.values())); ax.axvline(0, color="k"); ax.set_title(f"window {window_i:.0%}")
    rep.fig(fig, f"sensitivity_window_{int(window_i * 100)}", f"With a {window_i:.0%} window the largest score is {max(z.values()):.1f} ({max(z, key=z.get)}). Each window needs its own bar from made-up lines, built here only for the 5% window, so a score above {max(o[1] for o in out.values()):.1f} at another width is a reason for caution.", "9. How fragile")

# %%
g = "other public bodies: supplies and services"; T = D.THRESHOLDS[g]
top = e[e.group == g].country.value_counts().head(8).index
res = {c: B.bunching(prep(e.value[(e.group == g) & (e.country == c)]), T, **kw) for c in top}
fig, ax = new(); ax.bar(list(res), [r["below"] for r in res.values()], yerr=[1.96 / np.sqrt(r["expected"]) for r in res.values()]); ax.axhline(1, color="k", ls="--"); ax.set_ylabel("seen / expected below the line")
rep.fig(fig, "exam_by_country", f"By country the ratio runs from {min(r['below'] for r in res.values()):.2f} to {max(r['below'] for r in res.values()):.2f}. {max(res, key=lambda c: res[c]['below'])} is highest. Bars are rough counting error only and eight looks invite a chance hit; the follow-up below looks at France.", "9. How fragile")

# %%
fig, ax = new()
band = pd.cut(e.value / e.group.map(D.THRESHOLDS), [0.7, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3])
med = e.groupby(band, observed=False).offers.mean(); ax.bar([str(i) for i in med.index], med.values); ax.set_xlabel("notice value as a share of its line"); ax.set_ylabel("average offers")
rep.fig(fig, "offers_near_line", f"Average number of offers just below the line: {med.iloc[2]:.1f}; just above: {med.iloc[3]:.1f}. This is a description; many things differ on the two sides.", "9. How fragile")

# %% [markdown]
# ## A follow-up, added after seeing the country chart
# France stood out above. A country cut was not in my guesses, so this is a lead to check. It proves nothing by itself.
# I repeat it on the working half, with and without tidy values.

# %%
for half, h in [("working half", u[~u.exam]), ("sealed half", e)]:
    fr = h.value[(h.group == g) & (h.country == "FR")].to_numpy()
    both = {"all values": fr, "tidy values removed": fr[~D.is_round(fr)]}
    res = {k: B.bunching(v, T, **kw) for k, v in both.items()}
    cuts = {k: np.quantile(B.placebo(v, T, **kw)[0], .975) for k, v in both.items()}
    for k in both:
        rep.result(f"FR {half}, {k}: below ratio", float(res[k]["below"])); rep.result(f"FR {half}, {k}: score", float(res[k]["z"])); rep.result(f"FR {half}, {k}: score needed", float(cuts[k]))
    fig, ax = new(); ax.bar(list(res), [r["below"] for r in res.values()]); ax.axhline(1, color="k", ls="--"); ax.set_ylabel("seen / expected below the line"); ax.set_title(f"France, {half}")
    a_, b_ = res["all values"], res["tidy values removed"]
    rep.fig(fig, f"france_{half.split()[0]}", f"France, {half}: {a_['below']:.2f} times the expected count below the line (score {a_['z']:.1f}, bar {cuts['all values']:.1f}); without tidy values {b_['below']:.2f} times (score {b_['z']:.1f}, bar {cuts['tidy values removed']:.1f}). {int((fr == 200_000).sum())} notices are exactly EUR 200,000.", "10. Follow-up on France")
