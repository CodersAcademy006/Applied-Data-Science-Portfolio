import numpy as np


def errbar(ax, labels, rows, horizontal=True, color="#4c78a8", label=None):
    """Points with 90% ranges. rows come from survey.group_stat. Error sizes are clipped at zero."""
    est = np.array([r["est"] for r in rows]); lo = np.array([r["lo"] for r in rows]); hi = np.array([r["hi"] for r in rows])
    err = [np.clip(est - lo, 0, None), np.clip(hi - est, 0, None)]
    pos = np.arange(len(rows))
    if horizontal:
        ax.errorbar(est, pos, xerr=err, fmt="o", color=color, capsize=3, label=label); ax.set_yticks(pos); ax.set_yticklabels(labels)
    else:
        ax.errorbar(pos, est, yerr=err, fmt="o", color=color, capsize=3, label=label); ax.set_xticks(pos); ax.set_xticklabels(labels, rotation=45, ha="right")
