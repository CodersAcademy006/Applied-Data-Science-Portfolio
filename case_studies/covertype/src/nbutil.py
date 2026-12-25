"""Small helpers shared by the notebooks: paths, the data loader, and text that is computed from the data."""
import pathlib
import numpy as np, pandas as pd
from IPython.display import Markdown, display
from data import SMOKE, ROOT, load_dev_exam, RAW_FEATS, CLASSES, SEED, TUNE_ROWS
from features import engineer, ALL_FEATS

OUT = pathlib.Path("/tmp/covertype_smoke") if SMOKE else ROOT        # smoke runs never write into the repo
CACHE = OUT / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#9d755d", "#72b7b2"]   # one fixed colour per forest type


def load():
    """raw (published columns), df (tidy, with y and block), exam mask, X (all features as float32)."""
    raw, df, ex, tries = load_dev_exam()
    X = engineer(raw[RAW_FEATS].astype("float32"))[ALL_FEATS].astype("float32")
    return raw, df, ex, X


def tune_idx(dev, n=TUNE_ROWS):
    """A fixed random subset of development rows for searching and tuning (cheap), same in every notebook."""
    return np.sort(np.random.RandomState(SEED).choice(dev, min(n, len(dev)), replace=False))


def say(md):
    display(Markdown(md))


def verdict(hyp, ok, why):
    """Prints a verdict whose words come from the computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {hyp}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def wilson(k, n, z=1.96):
    """95% range for a share k/n that stays sensible for small groups."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / np.maximum(n, 1); d = 1 + z**2 / np.maximum(n, 1)
    c = (p + z**2 / (2 * np.maximum(n, 1))) / d
    h = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z**2 / (4 * np.maximum(n, 1)**2)) / d
    return c - h, c + h


def confusion(y, pred, k=7, normalize=False):
    m = np.zeros((k, k)); np.add.at(m, (y, pred), 1)
    return m / np.maximum(m.sum(1, keepdims=True), 1) if normalize else m


def heat(ax, m, labels, fmt=".2f", cmap="Blues", vmax=None):
    import seaborn as sns
    sns.heatmap(m, annot=True, fmt=fmt, cmap=cmap, ax=ax, xticklabels=labels, yticklabels=labels, vmax=vmax, cbar=False, annot_kws={"size": 8})
    ax.tick_params(axis="x", rotation=45, labelsize=8); ax.tick_params(axis="y", labelsize=8)
