"""Plain matplotlib maps from the borough geojson (no geopandas)."""
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

ASPECT = 1 / np.cos(np.radians(51.5))      # one degree of longitude is shorter than one of latitude at London's latitude


def outline(ax, polys, color="#888", lw=.6):
    ax.add_collection(PatchCollection([Polygon(r, closed=True) for rs in polys.values() for r in rs], facecolor="none", edgecolor=color, linewidth=lw))
    frame(ax, polys)


def frame(ax, polys):
    xy = np.vstack([r for rs in polys.values() for r in rs])
    ax.set_xlim(xy[:, 0].min() - .01, xy[:, 0].max() + .01); ax.set_ylim(xy[:, 1].min() - .01, xy[:, 1].max() + .01)
    ax.set_aspect(ASPECT); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def choropleth(ax, polys, values, sealed=(), cmap="viridis", vmin=None, vmax=None):
    """Colour each borough by values[borough]. Sealed boroughs (final exam) and boroughs with no value are drawn light grey."""
    have = {b: v for b, v in values.items() if b not in sealed and pd.notna(v)}
    grey = [Polygon(r, closed=True) for b, rs in polys.items() if b not in have for r in rs]
    if grey:
        ax.add_collection(PatchCollection(grey, facecolor="#e6e6e6", edgecolor="white", linewidth=.6))
    col = [Polygon(r, closed=True) for b, rs in polys.items() if b in have for r in rs]
    arr = [have[b] for b, rs in polys.items() if b in have for _ in rs]
    pc = PatchCollection(col, cmap=cmap, edgecolor="white", linewidth=.6)
    pc.set_array(np.asarray(arr, dtype=float))
    if vmin is not None or vmax is not None:
        pc.set_clim(vmin, vmax)
    ax.add_collection(pc); frame(ax, polys)
    return pc
