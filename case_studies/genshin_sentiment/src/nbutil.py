"""Helpers for the notebooks: text computed from the data, intervals, scores."""
import numpy as np
from IPython.display import Markdown, display
from scipy import stats

NEG, POS, GREY, BLUE = "#c0504d", "#4c8c6a", "#8a8a8a", "#5c7c8a"


def say(md):
    display(Markdown(md))


def verdict(guess, ok, why):
    """Prints a verdict whose words come from a computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1)
    p = k / n; d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def mwu(a, b):
    """Mann-Whitney p-value (two-sided), safe for ties."""
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def pfmt(p):
    return "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"


class Results:
    """R[key] = value saves the value to reports/results.json at once (the Report object does the writing)."""
    def __init__(self, rep): self.rep = rep
    def __getitem__(self, k): return self.rep.res[k]
    def __setitem__(self, k, v): self.rep.result(k, v)
    def get(self, k, default=None): return self.rep.res.get(k, default)
