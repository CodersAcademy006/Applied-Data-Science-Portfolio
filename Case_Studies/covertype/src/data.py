"""Load Covertype, tidy it, and make the area blocks used for honest validation."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("COVER_SAMPLE") == "1"          # 20,000 real rows, only to test that the code runs
RAW = DATA / ("sample.parquet" if SMOKE else "covtype.parquet")
SEED = 42
NJOBS = int(os.environ.get("NJOBS", "1" if SMOKE else "-1"))
# heavy sizes sit behind env vars, so a quick run and the full run use the same code
TUNE_ROWS = int(os.environ.get("COVER_TUNE_ROWS", "4000" if SMOKE else "25000"))    # rows used for model search and tuning
FIT_ROWS = int(os.environ.get("COVER_FIT_ROWS", "12000" if SMOKE else "200000"))    # rows the final models are trained on
N_BOOT = int(os.environ.get("COVER_BOOT", "30" if SMOKE else "200"))                # bootstrap redraws
N_SHAP = int(os.environ.get("COVER_SHAP", "300" if SMOKE else "2000"))              # rows explained with SHAP

NUM = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
       "Horizontal_Distance_To_Roadways", "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm", "Horizontal_Distance_To_Fire_Points"]
WILD = [f"Wilderness_Area{i}" for i in range(1, 5)]
SOIL = [f"Soil_Type{i}" for i in range(1, 41)]
NAMES = NUM + WILD + SOIL + ["Cover_Type"]
RAW_FEATS = NUM + WILD + SOIL                          # the 54 columns exactly as published
CLASSES = ["Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine", "Cottonwood/Willow", "Aspen", "Douglas-fir", "Krummholz"]
WILD_NAMES = ["Rawah", "Neota", "Comanche Peak", "Cache la Poudre"]


def load_raw(path=RAW):
    """The file as published, plus `row` (position in the original file). Target column Cover_Type is 1..7."""
    return pd.read_parquet(path).reset_index(drop=True)


def tidy(raw):
    """Readable version: y = 0..6, wilderness = 1..4, soil = 1..40 (one number that replaces 4 and 40 flags)."""
    df = raw[["row"] + NUM].copy()
    df["wilderness"] = raw[WILD].values.argmax(1) + 1
    df["soil"] = raw[SOIL].values.argmax(1) + 1
    df["y"] = raw.Cover_Type.values - 1
    return df


def make_blocks(raw, k=100):
    """Pseudo-location blocks. The file has no map coordinates, so I group cells that sit at similar elevation and similar
    distances to roads, fire points and water. Cells in the same block are near-neighbours in feature space, which is the
    closest stand-in for 'cells in the same part of the forest' that the published columns allow."""
    from sklearn.cluster import KMeans
    cols = ["Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points", "Horizontal_Distance_To_Hydrology"]
    X = raw[cols].values.astype("float64"); X = (X - X.mean(0)) / X.std(0)
    k = max(10, min(k, len(raw) // 150))
    sub = np.random.RandomState(SEED).choice(len(X), min(len(X), 50_000), replace=False)
    return KMeans(k, n_init=3, random_state=SEED).fit(X[sub]).predict(X)


def exam_split(blocks, y, frac=.2, min_per_class=20):
    """Hand whole blocks to the final exam, so the exam is a set of areas the model never saw. Retries the draw (seeded)
    until every forest type has at least min_per_class rows in both parts."""
    ub = np.unique(blocks)
    for t in range(500):
        pick = np.random.RandomState(SEED + t).permutation(ub)[: max(2, int(round(frac * len(ub))))]
        ex = np.isin(blocks, pick)
        if min(np.bincount(y[ex], minlength=7).min(), np.bincount(y[~ex], minlength=7).min()) >= min_per_class:
            return ex, t
    raise RuntimeError("no block split keeps every class in both parts")


def load_dev_exam():
    """raw, tidy table (with block), exam mask, number of redraws. Dev rows are used everywhere except notebook 03."""
    raw = load_raw()
    df = tidy(raw)
    df["block"] = make_blocks(raw)
    ex, tries = exam_split(df.block.values, df.y.values)
    return raw, df, ex, tries
