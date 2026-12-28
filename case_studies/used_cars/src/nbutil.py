"""Notebook helpers: sizes for smoke vs full runs, text that is computed from the data."""
import os, pathlib, sys
import numpy as np, pandas as pd
from IPython.display import Markdown, display

SMOKE = os.environ.get("USEDCARS_SAMPLE") == "1"
N = dict(dev=80_000, mid=40_000, tune=40_000, boot=200, shap=2000, tune_iters=8, junk=20_000, perm=2000, lc=(5000, 10000, 20000, 40000, 80000)) if not SMOKE else \
    dict(dev=3000, mid=2000, tune=1500, boot=30, shap=200, tune_iters=2, junk=800, perm=200, lc=(300, 600, 1200))
SMOKE_DIR = "/tmp/usedcars_smoke"


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    return proj, (pathlib.Path(SMOKE_DIR) if SMOKE else proj)


def say(md):
    display(Markdown(md))


def verdict(hyp, ok, why):
    """A guess written before the check, and a verdict whose words come from the computed answer."""
    say(f"**Guess:** {hyp}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def usd(x):
    return f"${x:,.0f}"
