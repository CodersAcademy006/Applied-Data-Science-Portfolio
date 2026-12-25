"""Small helpers for the notebooks: smoke switch, paths, text computed from the data."""
import pathlib
import numpy as np
from IPython.display import Markdown, display
from data import SMOKE


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    return proj, (pathlib.Path("/tmp/sf_smoke") if SMOKE else proj)


def say(md):
    display(Markdown(md))


VERDICTS = []


def verdict(guess, ok, why):
    """Prints a verdict whose words come from a computed check, so the text cannot drift from the data."""
    VERDICTS.append(bool(ok))
    say(f"**Guess:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


class Results:
    def __init__(self, rep): self.rep = rep
    def __getitem__(self, k): return self.rep.res[k]
    def __setitem__(self, k, v): self.rep.result(k, v)
    def get(self, k, default=None): return self.rep.res.get(k, default)
