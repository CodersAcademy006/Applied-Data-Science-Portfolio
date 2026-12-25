"""Small helpers for the notebooks: paths, text computed from the data, a verdict printer."""
import pathlib
import numpy as np
from IPython.display import Markdown, display


def paths(here):
    return here.parent if here.name == "notebooks" else here


def say(md):
    display(Markdown(md))


def verdict(tag, guess, ok, why):
    """Prints a verdict whose words come from a computed check, so the text cannot drift from the numbers."""
    say(f"**{tag} guess:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")
    return bool(ok)


class Results:
    def __init__(self, rep): self.rep = rep
    def __getitem__(self, k): return self.rep.res[k]
    def __setitem__(self, k, v): self.rep.result(k, v)
    def get(self, k, default=None): return self.rep.res.get(k, default)


def pct(x, d=1): return f"{100*x:.{d}f}%"


def boot_people(err, cols, n=1000, seed=42):
    """err: one row per forecast day with a 'person' column and absolute-error columns. 95% range of the pooled MAE of each column, resampling whole people
    (days of one person are not independent, so people are the unit that gets resampled)."""
    g = err.groupby("person")[cols].sum(); c = err.groupby("person").size().values; S = g.values; r = np.random.default_rng(seed); out = []
    for _ in range(n):
        i = r.integers(0, len(c), len(c)); out.append(S[i].sum(0) / c[i].sum())
    return np.percentile(out, [2.5, 97.5], axis=0)


def boot_skill(err, a, b, n=1000, seed=42):
    """95% range of 1 - MAE(a)/MAE(b): the share of b's error that a removes, people resampled, both scored on the same days in each resample."""
    g = err.groupby("person")[[a, b]].sum().values; c = err.groupby("person").size().values; r = np.random.default_rng(seed); out = []
    for _ in range(n):
        i = r.integers(0, len(c), len(c)); t = g[i].sum(0); out.append(1 - t[0] / t[1])
    return np.percentile(out, [2.5, 97.5])
