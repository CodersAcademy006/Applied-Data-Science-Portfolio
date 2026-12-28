"""Small plotting helpers shared by the notebooks (plain matplotlib)."""
import numpy as np
import matplotlib.pyplot as plt

COL = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#72b7b2", "#9d755d", "#bab0ac"]


def qini_plot(ax, curves, title="", ylabel="extra outcomes per user in the whole population", band=None, lw=2):
    """curves: name -> (x, gain). Draws the random-targeting line from the first curve's end point."""
    first = next(iter(curves.values()))
    ax.plot([0, 1], [0, first[1][-1]], "k--", lw=1, label="random targeting")
    for i, (k, (x, g)) in enumerate(curves.items()):
        ax.plot(x, g, color=COL[i % len(COL)], lw=lw, label=k)
    if band is not None:
        ax.fill_between(band[0], band[1], band[2], color=COL[0], alpha=.2)
    ax.set_xlabel("share of users targeted (highest score first)"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8)


def forest(ax, labels, est, lo, hi, color="#4c78a8", ref=None, xlabel=""):
    est, lo, hi = map(np.asarray, (est, lo, hi))
    y = np.arange(len(labels))[::-1]
    err = np.vstack([np.clip(est - lo, 0, None), np.clip(hi - est, 0, None)])
    ax.errorbar(est, y, xerr=err, fmt="o", color=color, capsize=3)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    if ref is not None:
        ax.axvline(ref, color="k", lw=1, ls="--")
    ax.set_xlabel(xlabel)


def decile_bars(ax, tab, title="", color="#4c78a8", unit=1.0, ylabel="measured uplift"):
    err = np.vstack([np.clip(tab["diff"] - tab.lo, 0, None), np.clip(tab.hi - tab["diff"], 0, None)]) * unit
    ax.bar(tab.bin, tab["diff"] * unit, yerr=err, color=color, capsize=2)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("score decile (1 = highest predicted uplift)"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.set_xticks(tab.bin)
