"""Small plotting helpers shared by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY, RED, GREEN = "#2f6690", "#e07a1f", "#9a9a9a", "#b23a48", "#3a7d44"


def barh(values, xlabel, title, color=BLUE, fmt="{:,.0f}", size=None):
    fig, ax = plt.subplots(figsize=size or (8, max(2.6, .38 * len(values) + 1)))
    ax.barh([str(i) for i in values.index], values.values, color=color)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    for i, v in enumerate(values.values):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=8)
    ax.margins(x=.14)
    return fig


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def rates(d, by):
    g = d.groupby(by, observed=True).denied.agg(["sum", "size", "mean"])
    g["lo"], g["hi"] = wilson(g["sum"], g["size"])
    return g


def lines_by_group(d, col, order, groups, title, xlabel, min_n=100):
    """Denial rate along one column, one line per group. Points with few applicants are left out."""
    t = d.groupby([col, "group"], observed=True).denied.agg(["mean", "size"])
    t = t[t["size"] >= min_n]["mean"].unstack().reindex(order)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for g, c in zip(groups, ["black", RED, ORANGE, BLUE, GREEN, GREY]):
        if g in t:
            ax.plot(range(len(order)), 100 * t[g], marker="o", label=g, color=c)
    ax.set_xticks(range(len(order)), [str(o) for o in order], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("denied (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=8, ncols=3)
    return fig, t


def heat(t, title, fmt="{:.1f}", cmap="Blues", size=None, center=False):
    fig, ax = plt.subplots(figsize=size or (1.2 * t.shape[1] + 3, .45 * t.shape[0] + 1.6))
    v = t.to_numpy(float)
    m = np.nanmax(np.abs(v))
    im = ax.imshow(v, cmap=cmap, aspect="auto", vmin=-m if center else None, vmax=m if center else None)
    ax.set_xticks(range(t.shape[1]), [str(c) for c in t.columns], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(t.shape[0]), [str(i) for i in t.index], fontsize=8)
    ax.grid(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if np.isfinite(v[i, j]):
                r, g, b, _ = im.cmap(im.norm(v[i, j]))
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if .299 * r + .587 * g + .114 * b < .5 else "black")
    ax.set_title(title)
    return fig
