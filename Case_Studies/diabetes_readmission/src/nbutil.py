"""Small helpers shared by the notebooks: smoke-run switch, data loading, text that is computed from the data."""
import os, pathlib
import numpy as np, pandas as pd
from IPython.display import Markdown, display

SMOKE = os.environ.get("SMOKE") == "1"      # SMOKE=1: tiny real-data sample, writes to /tmp, used only to test the code


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    out = pathlib.Path("/tmp/diab_smoke") if SMOKE else proj
    return proj, out


def load(proj):
    """raw table, clean table (with y), feature table. In a smoke run keeps about 20,000 rows, whole patients only."""
    from data import load_raw, clean
    from features import add_features
    raw = load_raw(proj / "data" / "diabetic_data.csv")
    if SMOKE:
        pats = raw.patient_nbr.drop_duplicates().sample(frac=.27, random_state=0)
        raw = raw[raw.patient_nbr.isin(pats)].head(20000).reset_index(drop=True)
    df, log = clean(raw)
    return raw, df, log, add_features(df)


def say(md):
    display(Markdown(md))


def verdict(hyp, ok, why):
    """Prints a verdict line whose words come from the computed check, so the text cannot drift from the data."""
    say(f"**Guess:** {hyp}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def read_ids(path):
    """IDS_mapping.csv holds three small tables stacked in one file. Returns three dicts id -> text."""
    blocks, cur = [], None
    for line in open(path).read().splitlines():
        if line.strip() in ("", ","): cur = None; continue
        a, b = line.split(",", 1)
        if a.endswith("_id"): cur = {}; blocks.append(cur); continue
        cur[int(a)] = b.strip().strip('"')
    return blocks
