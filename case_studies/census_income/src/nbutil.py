"""Helpers shared by the notebooks: run switches, text computed from data, group-rate tables with honest error bars."""
import os, pathlib
import numpy as np, pandas as pd
from IPython.display import Markdown, display
from data import SMOKE

N_JOBS = int(os.environ.get("NJOBS", "1" if SMOKE else "2"))
# every heavy size lives here; smoke mode shrinks them all (set the env var to override on Kaggle)
CFG = {
    "cv_frac": float(os.environ.get("CV_FRAC", "1.0" if SMOKE else "0.3")),      # share of dev rows used for model comparison
    "tune_frac": float(os.environ.get("TUNE_FRAC", "1.0" if SMOKE else "0.15")),
    "n_boot": int(os.environ.get("N_BOOT", "20" if SMOKE else "200")),
    "shap_n": int(os.environ.get("SHAP_N", "300" if SMOKE else "2000")),
    "n_trees": int(os.environ.get("N_TREES", "60" if SMOKE else "300")),
    "folds": 3,
}


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    out = pathlib.Path("/tmp/census_smoke") if SMOKE else proj
    cache = (out / "cache") if SMOKE else (proj / "data" / "cache")
    cache.mkdir(parents=True, exist_ok=True)
    return proj, out, cache


def say(md):
    display(Markdown(md))


def verdict(hyp, ok, why):
    """Prints a verdict whose words come from a computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {hyp}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def wilson(k, n, z=1.96):
    """95% range for a share k/n that stays sensible for small groups."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    m = np.maximum(n, 1); p = k / m; d = 1 + z**2 / m
    c = (p + z**2 / (2 * m)) / d
    h = z * np.sqrt(p * (1 - p) / m + z**2 / (4 * m**2)) / d
    return c - h, c + h


def rate_by(df, col, order=None, min_n=30, target="y", weight=None):
    """Table: people, high earners, rate with 95% range. With weight=, adds the population-weighted rate."""
    g = df.groupby(col, observed=True).agg(n=(target, "size"), k=(target, "sum"))
    if weight:
        w = df.assign(_wy=df[target] * df[weight]).groupby(col, observed=True).agg(sw=(weight, "sum"), swy=("_wy", "sum"))
        g["wrate"] = w.swy / w.sw; g["pop"] = w.sw
    g = g[g.n >= min_n]
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    g["rate"] = g.k / g.n; g["lo"], g["hi"] = wilson(g.k, g.n)
    g["lo"] = np.minimum(g.lo, g.rate); g["hi"] = np.maximum(g.hi, g.rate)    # guard against rounding noise
    return g


def rate_bars(ax, tab, base, xlabel="", horizontal=False, color="#5c7c8a"):
    """Bars of the share earning above 50k (%) with whiskers for the 95% range and a dashed line for the overall share."""
    lab = [str(i)[:34] for i in tab.index]; r, lo, hi = 100 * tab.rate.values, 100 * tab.lo.values, 100 * tab.hi.values
    err = [r - lo, hi - r]
    if horizontal:
        ax.barh(lab, r, xerr=err, color=color, capsize=2); ax.axvline(100 * base, ls="--", c="k", lw=1)
        ax.set_xlabel("earn above 50k (%)"); ax.set_ylabel(xlabel); ax.invert_yaxis()
        for i, (v, n) in enumerate(zip(r, tab.n)):
            ax.text(hi[i], i, f" {v:.1f}%  (n={n:,})", va="center", fontsize=8)
    else:
        ax.bar(lab, r, yerr=err, color=color, capsize=2); ax.axhline(100 * base, ls="--", c="k", lw=1)
        ax.set_ylabel("earn above 50k (%)"); ax.set_xlabel(xlabel)
        for i, v in enumerate(r):
            ax.text(i, hi[i], f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.plot([], [], ls="--", c="k", lw=1, label=f"overall {100*base:.1f}%"); ax.legend(fontsize=8, frameon=False)


def wmean(x, w):
    return float(np.average(x, weights=w))
