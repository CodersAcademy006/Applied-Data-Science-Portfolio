"""Small helpers for the notebooks: smoke switch, paths, text computed from the data."""
import pathlib
import numpy as np
from IPython.display import Markdown, display
from data import SMOKE


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    return proj, (pathlib.Path("/tmp/ins_smoke") if SMOKE else proj)


def say(md):
    display(Markdown(md))


def verdict(guess, ok, why):
    """Prints a verdict whose words come from a computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def rate_ci(y, e):
    """Claims per insured year with a 95% range (square-root rule for counts)."""
    y, e = np.asarray(y, float), np.maximum(np.asarray(e, float), 1e-9)
    r = y / e; h = 1.96 * np.sqrt(np.maximum(y, 1)) / e
    return r, np.maximum(r - h, 0), r + h


class Results:
    def __init__(self, rep): self.rep = rep
    def __getitem__(self, k): return self.rep.res[k]
    def __setitem__(self, k, v): self.rep.result(k, v)
    def get(self, k, default=None): return self.rep.res.get(k, default)
