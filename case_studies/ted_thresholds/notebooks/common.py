import sys, pathlib
HERE = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path[:0] = [str(HERE / "src"), str(HERE.parents[1])]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportkit import Report
import data as D, bunch as B

rep = Report(HERE)
GROUPS = list(D.THRESHOLDS)
slug = lambda g: g.split(":")[0].replace(" ", "_")


def new(w=9, h=4):
    return plt.subplots(figsize=(w, h))


def euro(v):
    return f"EUR {v:,.0f}"
