"""Small helpers for the notebooks: paths and text computed from the data."""
import pathlib
from IPython.display import Markdown, display


def paths(here):
    return here.parent if here.name == "notebooks" else here


def say(md):
    display(Markdown(md))


def verdict(guess, ok, why):
    """Prints a verdict whose words come from a computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


BLUE, RED, GREY, GREEN, ORANGE = "#3b6e8f", "#c0504d", "#8c8c8c", "#5b9a5b", "#d98e32"


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 80, "font.size": 9, "axes.titlesize": 10})
