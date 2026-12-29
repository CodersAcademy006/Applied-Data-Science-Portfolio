"""Reading and tidying the notice file. One row per award goes in, one row per notice comes out."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
AWARDS = DATA / "awards.parquet"
KEEP = ["id_notice_can", "iso_country_code", "cae_type", "type_of_contract", "b_fra_agreement", "top_type",
        "value_euro", "award_value_euro", "award_est_value_euro", "number_offers", "out_of_directives"]
# EU publication thresholds in force during 2014-2015, in euro (Regulation 1336/2013).
THRESHOLDS = {"central: supplies and services": 134_000, "other public bodies: supplies and services": 207_000,
              "utilities: supplies and services": 414_000, "works": 5_186_000}
CENTRAL = {"1", "N", "5", "5A"}          # buyer codes read as central government or EU bodies (assumption, see README)


def read_arff(path):
    cols = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.upper().startswith("@ATTRIBUTE"):
                cols.append(line.split()[1].strip("'\""))
            if line.upper().startswith("@DATA"):
                break
        d = pd.read_csv(f, names=cols, quotechar="'", escapechar="\\", na_values="?", low_memory=False, usecols=KEEP)
    d = d[d.id_notice_can.astype(str) != "@DATA"].copy()
    for c in ["id_notice_can", "value_euro", "award_value_euro", "award_est_value_euro", "number_offers"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["cae_type"] = d.cae_type.astype(str)
    return d


def group_of(contract, cae):
    if contract == "W":
        return "works"
    if cae == "4":
        return "utilities: supplies and services"
    if cae in CENTRAL:
        return "central: supplies and services"
    return "other public bodies: supplies and services"


def notices(awards):
    """One row per notice: total value, number of lots, median offers."""
    g = awards.groupby("id_notice_can", sort=True)
    n = g.agg(country=("iso_country_code", "first"), cae=("cae_type", "first"), contract=("type_of_contract", "first"),
              value=("value_euro", "first"), lot_sum=("award_value_euro", "sum"), lots=("value_euro", "size"),
              offers=("number_offers", "median"), procedure=("top_type", "first"), framework=("b_fra_agreement", "first"))
    n["group"] = [group_of(c, a) for c, a in zip(n.contract, n.cae)]
    n["exam"] = (n.index.astype("int64") * 2654435761 % 2**32) % 2 == 1      # half sealed for notebook 03
    return n


def usable(n):
    return n[(n.value >= 1_000) & (n.value <= 1e9)]


def is_round(v):
    v = np.asarray(v, float)
    return np.isclose(np.mod(v, 5_000), 0, atol=0.5)
