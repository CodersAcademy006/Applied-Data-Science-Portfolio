"""Small plotting helpers shared by the notebooks (plain matplotlib)."""
import numpy as np
import matplotlib.pyplot as plt

SUPER_COLORS = {"animals": "#4c78a8", "natural soundscapes": "#54a24b", "human non-speech": "#e45756",
                "interior / domestic": "#b279a2", "exterior / urban": "#f58518"}


def class_table(meta):
    """one row per class present: target, category, super group, in order of target id"""
    return meta.drop_duplicates("target").sort_values("target")[["target", "category", "super"]].reset_index(drop=True)


def gallery(meta, draw, classes_per_fig=25, title=""):
    """Yield figures of up to 25 classes, 5 by 5. draw(ax, row_index, category) paints one panel. Panels use the first clip of the class in fold 1."""
    ct = class_table(meta)
    for s in range(0, len(ct), classes_per_fig):
        sub = ct.iloc[s:s + classes_per_fig]
        n = len(sub); cols = 5; rows = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(14, 2.1 * rows), squeeze=False)
        for ax in axs.ravel(): ax.axis("off")
        for ax, (_, r) in zip(axs.ravel(), sub.iterrows()):
            ax.axis("on"); rows_c = meta.index[(meta.target == r.target)]
            first = meta.loc[rows_c].sort_values(["fold", "filename"]).index[0]
            draw(ax, first, r.category); ax.set_title(r.category.replace("_", " "), fontsize=9, color=SUPER_COLORS[r.super])
        fig.suptitle(title, y=1.0, fontsize=11); fig.tight_layout()
        yield s // classes_per_fig, sub, fig


def bar_by_class(ax, ct, values, ylabel, sort=True, colour_by_super=True, top=None):
    v = np.asarray(values, float); order = np.argsort(v)[::-1] if sort else np.arange(len(v))
    if top: order = order[:top]
    cols = [SUPER_COLORS[ct.super[i]] for i in order] if colour_by_super else "#4c78a8"
    ax.bar(range(len(order)), v[order], color=cols)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([ct.category[i].replace("_", " ") for i in order], rotation=90, fontsize=7)
    ax.set_ylabel(ylabel); return order


def super_legend(ax, loc="best"):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=k) for k, c in SUPER_COLORS.items()], fontsize=7, loc=loc)


def pct(x, d=0): return f"{100*x:.{d}f}%"


def pts(x, d=1): return f"{100*x:.{d}f} points"
