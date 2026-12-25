"""Feature engineering. Nothing here uses the target, so it is safe to apply before the split."""
import numpy as np
import pandas as pd


def add_features(df):
    f = df.copy()
    f["cut_n"] = f.cut.cat.codes
    f["color_n"] = f.color.cat.codes
    f["clarity_n"] = f.clarity.cat.codes
    f["log_carat"] = np.log(f.carat)
    f["volume"] = f.x * f.y * f.z
    f["xy_ratio"] = f.x / f.y
    f["depth_calc"] = 100 * 2 * f.z / (f.x + f.y)
    f["depth_gap"] = f.depth - f.depth_calc
    f["just_below_round"] = f.carat.round(2).isin([0.29, 0.39, 0.49, 0.69, 0.79, 0.89, 0.99, 1.49, 1.99]).astype(int)
    f["at_round"] = f.carat.round(2).isin([0.3, 0.4, 0.5, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0]).astype(int)
    return f

BASE = ["carat", "depth", "table", "x", "y", "z"]
ORD = ["cut_n", "color_n", "clarity_n"]
ENG = ["log_carat", "volume", "xy_ratio", "depth_gap", "just_below_round", "at_round"]
