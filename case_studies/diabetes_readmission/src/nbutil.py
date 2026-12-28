"""Small helpers shared by the notebooks: smoke-run switch, data loading, text that is computed from the data."""
import os, pathlib
import numpy as np, pandas as pd
from IPython.display import Markdown, display

SMOKE = os.environ.get("SMOKE") == "1"      # SMOKE=1: tiny real-data sample, writes to /tmp, used only to test the code


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    out = pathlib.Path("/tmp/diab_smoke") if SMOKE else proj
    return proj, out


def load(proj):
    """raw table, clean table (with y), feature table. In a smoke run keeps about 20,000 rows, whole patients only."""
    from data import load_raw, clean
    from features import add_features
    raw = load_raw(proj / "data" / "diabetic_data.csv")
    if SMOKE:
        pats = raw.patient_nbr.drop_duplicates().sample(frac=.27, random_state=0)
        raw = raw[raw.patient_nbr.isin(pats)].head(20000).reset_index(drop=True)
    df, log = clean(raw)
    return raw, df, log, add_features(df)


def say(md):
    display(Markdown(md))


def verdict(hyp, ok, why):
    """Prints a verdict line whose words come from the computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {hyp}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def read_ids(path):
    """IDS_mapping.csv holds three small tables stacked in one file. Returns three dicts id -> text."""
    blocks, cur = [], None
    for line in open(path).read().splitlines():
        if line.strip() in ("", ","): cur = None; continue
        a, b = line.split(",", 1)
        if a.endswith("_id"): cur = {}; blocks.append(cur); continue
        cur[int(a)] = b.strip().strip('"')
    return blocks


def wilson(k, n, z=1.96):
    """95% range for a share k/n (stays sensible for small groups)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / np.maximum(n, 1); d = 1 + z**2 / np.maximum(n, 1)
    c = (p + z**2 / (2 * np.maximum(n, 1))) / d
    h = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z**2 / (4 * np.maximum(n, 1)**2)) / d
    return c - h, c + h


def rate_by(df, col, order=None, min_n=30, target="y"):
    """Table: stays, returners, rate and 95% range of the 30-day readmission rate for each value of col."""
    g = df.groupby(col, observed=True)[target].agg(["size", "sum"]).rename(columns={"size": "n", "sum": "k"})
    g = g[g.n >= min_n]
    if order is not None: g = g.reindex([o for o in order if o in g.index])
    g["rate"] = g.k / g.n; g["lo"], g["hi"] = wilson(g.k, g.n)
    return g


def rate_bars(ax, tab, base, xlabel="", horizontal=False, color="#5c7c8a"):
    """Bars of readmission rate (%) with whiskers for the 95% range, a dashed line for the overall rate."""
    lab = [str(i) for i in tab.index]; r, lo, hi = 100 * tab.rate.values, 100 * tab.lo.values, 100 * tab.hi.values
    err = [r - lo, hi - r]
    if horizontal:
        ax.barh(lab, r, xerr=err, color=color, capsize=2); ax.axvline(100 * base, ls="--", c="k", lw=1); ax.set_xlabel("30-day readmission rate (%)"); ax.set_ylabel(xlabel); ax.invert_yaxis()
        for i, (v, n) in enumerate(zip(r, tab.n)): ax.text(hi[i], i, f" {v:.1f}%  (n={n:,})", va="center", fontsize=8)
    else:
        ax.bar(lab, r, yerr=err, color=color, capsize=2); ax.axhline(100 * base, ls="--", c="k", lw=1); ax.set_ylabel("30-day readmission rate (%)"); ax.set_xlabel(xlabel)
        for i, v in enumerate(r): ax.text(i, hi[i], f"{v:.1f}", ha="center", va="bottom", fontsize=8, bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))  # white patch so the dashed overall line does not strike through the number
    ax.plot([], [], ls="--", c="k", lw=1, label=f"overall {100*base:.1f}%")
    if horizontal: ax.legend(loc="upper right", bbox_to_anchor=(1, -0.14), fontsize=8, frameon=False)  # under the axis, away from the value labels
    else: ax.set_ylim(0, max(ax.get_ylim()[1], max(hi.max(), 100 * base) * 1.22)); ax.legend(loc="upper right", fontsize=8, frameon=False)  # headroom so the legend cannot sit on a value label
