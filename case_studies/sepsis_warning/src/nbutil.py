"""Small helpers for the notebooks: imports of paths, the report object and verdicts whose words come from a check."""
import os, pathlib, sys, warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

PROJ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ.parents[1]))
from reportkit import Report

rep = Report(os.environ.get("SMOKE") or PROJ)          # SMOKE holds a scratch folder for the quick run
BLUE, RED, GREY, GOLD, GREEN = "#3b6c8f", "#b5443c", "#9a9a9a", "#c79a3a", "#4f8a5b"


def say(md):
    display(Markdown(md))


def verdict(name, guess, ok, why):
    say(f"**Guess {name}:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")
    v = rep.res.get("verdicts", {})
    v[name] = {"guess": guess, "right": bool(ok), "evidence": why}
    rep.result("verdicts", v)


def panel(w=7.5, h=3.6, n=1):
    fig, ax = plt.subplots(1, n, figsize=(w, h), layout="constrained")
    return fig, ax


COL = {"clock only": GREY, "values, gaps filled": BLUE, "values, gaps left in": GOLD, "ordering only": RED, "everything": GREEN,
       "bedside rule": "#7a5ea8", "ordering, counts only": "#e08a5a", "random alarms": "black", "no clock inputs": "#2aa3a3"}


def budget_axis(ax, ylabel="mean warning hours per sepsis patient"):
    ax.set_xscale("log")
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2], ["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlim(0.015, 2.2)
    ax.set_xlabel("false alarms per bed per day")
    ax.set_ylabel(ylabel)
