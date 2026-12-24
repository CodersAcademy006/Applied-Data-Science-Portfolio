"""Taxi zones: the lookup table, polygon centroids and a small choropleth helper (zone map without geopandas)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZONES = ROOT / "data" / "zones"
AIRPORTS = {1: "EWR (Newark)", 132: "JFK", 138: "LaGuardia"}
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "EWR"]   # order used on every borough table


def _ring_centroid(r):
    x, y = r[:, 0], r[:, 1]
    cr = x[:-1] * y[1:] - x[1:] * y[:-1]
    a = cr.sum() / 2
    if abs(a) < 1e-9: return r[:, 0].mean(), r[:, 1].mean(), 0.0
    return ((x[:-1] + x[1:]) * cr).sum() / (6 * a), ((y[:-1] + y[1:]) * cr).sum() / (6 * a), a


def load_zones():
    """Returns (table, polygons). table: id, borough, zone, service_zone, cx, cy (centroid in miles, state-plane grid).
    polygons: {zone id: [ring arrays in miles]}. Zone ids 264 and 265 (Unknown, N/A) have no shape."""
    import shapefile                                              # pyshp
    lk = pd.read_csv(ZONES / "taxi_zone_lookup.csv").rename(columns={"LocationID": "id", "Borough": "borough", "Zone": "zone"})
    r = shapefile.Reader(str(ZONES / "taxi_zones" / "taxi_zones"))
    polys = {}
    for sr in r.shapeRecords():
        pts = np.array(sr.shape.points) / 5280.0                  # feet -> miles
        cuts = list(sr.shape.parts) + [len(pts)]
        polys.setdefault(int(sr.record["LocationID"]), []).extend(pts[a:b] for a, b in zip(cuts[:-1], cuts[1:]))
    cen = {}
    for k, rings in polys.items():
        c = np.array([_ring_centroid(x) for x in rings])
        cen[k] = ((c[:, 0] * c[:, 2]).sum() / c[:, 2].sum(), (c[:, 1] * c[:, 2]).sum() / c[:, 2].sum())
    lk["cx"] = lk.id.map(lambda k: cen.get(k, (np.nan, np.nan))[0])
    lk["cy"] = lk.id.map(lambda k: cen.get(k, (np.nan, np.nan))[1])
    lk["borough"] = lk.borough.fillna("Unknown")
    return lk, polys


def choropleth(ax, polys, values, cmap="viridis", vmin=None, vmax=None, norm=None, edge="white"):
    """Colour each zone by values (Series indexed by zone id). Zones without a value are light grey. Returns the mappable."""
    from matplotlib.collections import PolyCollection
    import matplotlib as mpl
    v = pd.Series(values)
    ids = [k for k in polys]
    rings, cols = [], []
    for k in ids:
        for r in polys[k]:
            rings.append(r); cols.append(v.get(k, np.nan))
    cols = np.array(cols, float)
    if norm is None:
        norm = mpl.colors.Normalize(vmin=np.nanmin(cols) if vmin is None else vmin, vmax=np.nanmax(cols) if vmax is None else vmax)
    cm = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    fc = [cm(norm(c)) if np.isfinite(c) else (.9, .9, .9, 1) for c in cols]
    ax.add_collection(PolyCollection(rings, facecolors=fc, edgecolors=edge, linewidths=.25))
    allp = np.vstack(rings); ax.set_xlim(allp[:, 0].min(), allp[:, 0].max()); ax.set_ylim(allp[:, 1].min(), allp[:, 1].max())
    ax.set_aspect("equal"); ax.axis("off")
    return mpl.cm.ScalarMappable(norm=norm, cmap=cm)
