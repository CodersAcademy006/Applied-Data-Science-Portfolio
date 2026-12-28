"""Small plotting and caption helpers shared by notebooks 02 and 03 (plain matplotlib)."""
import textwrap
import numpy as np


def ci_err(mean, low, high):
    """Error-bar sizes, clipped at zero (a range on an all-one-class group can sit a hair below the mean)."""
    return [np.clip(np.asarray(mean) - np.asarray(low), 0, None), np.clip(np.asarray(high) - np.asarray(mean), 0, None)]


def short(name, width=13):
    return textwrap.fill(name, width)


def grouped_ci(ax, tab, metric, ks=(5, 10, 20), models=None):
    """Bars per model, one bar per k, with 95% bootstrap ranges. tab comes from evalrec.table."""
    models = models or list(dict.fromkeys(tab.model))
    w = .8 / len(ks)
    for i, k in enumerate(ks):
        t = tab[(tab.metric == metric) & (tab.k == k)].set_index("model").reindex(models)
        x = np.arange(len(models)) + (i - (len(ks) - 1) / 2) * w
        ax.bar(x, t["mean"].fillna(0), w, yerr=ci_err(t["mean"].fillna(0), t.low.fillna(0), t.high.fillna(0)), label=f"k={k}", capsize=2)
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels([short(m, 10) for m in models], fontsize=7)
    ax.legend(fontsize=8)


def get(tab, model, metric, k):
    r = tab[(tab.model == model) & (tab.metric == metric) & (tab.k == k)]
    return float(r["mean"].iloc[0]) if len(r) else float("nan")


def best(tab, metric, k, exclude=()):
    t = tab[(tab.metric == metric) & (tab.k == k) & ~tab.model.isin(exclude)].dropna(subset=["mean"])
    if t.empty:
        return None, float("nan")
    r = t.loc[t["mean"].idxmax()]
    return r.model, float(r["mean"])


def overlap(tab, a, b, metric, k):
    """True when the 95% ranges of models a and b overlap (so the gap between them may be noise)."""
    ra = tab[(tab.model == a) & (tab.metric == metric) & (tab.k == k)].iloc[0]
    rb = tab[(tab.model == b) & (tab.metric == metric) & (tab.k == k)].iloc[0]
    return bool(ra.low <= rb.high and rb.low <= ra.high)
