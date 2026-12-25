"""Feature sets. Raw 54 columns as published, plus a few hand-made columns whose reasons are written next to them."""
import numpy as np
import pandas as pd
from data import NUM, WILD, SOIL, RAW_FEATS

# groups of columns, used for ablations (drop a group, see what breaks) and for grouped permutation importance
GROUPS = {
    "Elevation": ["Elevation"],
    "Wilderness area (4 flags)": WILD,
    "Soil type (40 flags)": SOIL,
    "Distance to water (H and V)": ["Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology"],
    "Distance to roads and fire": ["Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points"],
    "Slope and aspect": ["Slope", "Aspect"],
    "Hillshade (9am, noon, 3pm)": ["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"],
}

WATER = ["Dist_Water_Straight", "Elev_minus_WaterV", "Elev_minus_WaterH_x02"]
ROADFIRE = ["Road_plus_Fire", "Road_minus_Fire", "Water_plus_Fire", "Water_minus_Fire"]
ASPECT = ["Aspect_sin", "Aspect_cos"]
ENG = WATER + ROADFIRE + ASPECT
ALL_FEATS = RAW_FEATS + ENG


def engineer(X):
    """Extra columns. Each one combines raw columns the way a forester might reason about a spot."""
    X = X.copy()
    h, v = X.Horizontal_Distance_To_Hydrology, X.Vertical_Distance_To_Hydrology
    X["Dist_Water_Straight"] = np.sqrt(h**2 + v**2)                      # straight-line distance to water, the two legs combined
    X["Elev_minus_WaterV"] = X.Elevation - v                             # elevation of the nearest water itself
    X["Elev_minus_WaterH_x02"] = X.Elevation - 0.2 * h                   # elevation drops toward water; 0.2 is a rough slope guess
    r, f = X.Horizontal_Distance_To_Roadways, X.Horizontal_Distance_To_Fire_Points
    X["Road_plus_Fire"], X["Road_minus_Fire"] = r + f, r - f             # trees cannot split on a sum or gap by themselves
    X["Water_plus_Fire"], X["Water_minus_Fire"] = h + f, h - f
    X["Aspect_sin"], X["Aspect_cos"] = np.sin(np.deg2rad(X.Aspect)), np.cos(np.deg2rad(X.Aspect))   # 359 degrees is next to 0
    return X


def drop_group(cols, group):
    gone = set(GROUPS[group])
    return [c for c in cols if c not in gone]
