"""Small helpers for the notebooks: smoke switch, paths, text computed from the data."""
import pathlib
import numpy as np
from IPython.display import Markdown, display
from data import SMOKE

NJOBS = int(__import__("os").environ.get("NJOBS", "1"))


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    return proj, (pathlib.Path("/tmp/sms_smoke") if SMOKE else proj)


def say(md):
    display(Markdown(md))


def verdict(guess, ok, why):
    """Prints a verdict whose words come from a computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1)
    p = k / n; d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


class Results:
    """R[key] = value saves the value to reports/results.json at once (the Report object does the writing)."""
    def __init__(self, rep): self.rep = rep
    def __getitem__(self, k): return self.rep.res[k]
    def __setitem__(self, k, v): self.rep.result(k, v)
    def get(self, k, default=None): return self.rep.res.get(k, default)
