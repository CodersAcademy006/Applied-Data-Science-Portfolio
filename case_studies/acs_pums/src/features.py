"""Derived columns, the wage-worker table and the model feature lists."""
import numpy as np, pandas as pd

OCC_EDGES = [440, 960, 1240, 1560, 1980, 2060, 2180, 2555, 2920, 3550, 3655, 3960, 4160, 4255, 4655, 4965, 5940, 6130, 6950, 7640, 8990, 9760, 9830]
OCC_NAMES = ["Management", "Business and finance", "Computer and math", "Architecture and engineering", "Science", "Community and social service",
             "Legal", "Education and library", "Arts, media, sports", "Health practitioners", "Health support", "Protective service",
             "Food preparation and serving", "Cleaning and grounds", "Personal care", "Sales", "Office and admin", "Farming and forestry",
             "Construction and extraction", "Installation and repair", "Production", "Transportation and moving", "Military"]
IND_EDGES = [290, 490, 690, 770, 3990, 4590, 5790, 6390, 6780, 7190, 7790, 8470, 8690, 9290, 9590, 9890]
IND_NAMES = ["Agriculture", "Mining", "Utilities", "Construction", "Manufacturing", "Wholesale", "Retail", "Transport and warehousing", "Information",
             "Finance and real estate", "Professional and business", "Education and health", "Arts, food, lodging", "Other services", "Public administration", "Military"]
EDUC_NAMES = ["Below high school", "High school or GED", "Some college", "Associate", "Bachelor", "Master", "Professional or doctorate"]
MODES = ["Drive alone", "Carpool", "Public transit", "Walk or bike", "Work from home", "Other"]

FEATS_NUM = ["AGEP", "AGE2", "educ", "WKHP", "WKWN"]
FEATS_CAT = ["occ_group", "occ_detail", "ind_group", "COW", "MAR", "NATIVITY", "DIS", "ENG", "PUMA"]
FEATS_PROTECTED = ["sex", "race_eth"]          # the sex and race columns, kept out of the "blind" model
GROUPS = {"age": ["AGEP", "AGE2"], "education": ["educ"], "hours and weeks": ["WKHP", "WKWN"], "occupation": ["occ_group", "occ_detail"],
          "industry": ["ind_group"], "job type": ["COW"], "home and family": ["MAR", "NATIVITY", "DIS", "ENG"], "place (PUMA)": ["PUMA"],
          "sex and race": FEATS_PROTECTED}


def _bin(code, edges, names):
    c = pd.to_numeric(code, errors="coerce").to_numpy(float)
    idx = np.searchsorted(edges, c, side="left")
    out = np.array(names + [None], dtype=object)[np.where(np.isnan(c) | (idx >= len(edges)), len(names), idx)]
    return pd.Series(out, index=code.index)


def prepare(df):
    """Add readable columns. Works on the whole file; nothing here looks at the model target of any split."""
    d = df.copy()
    d["wage"] = d.WAGP * d.ADJINC / 1e6                           # wages in 2024 dollars
    d["hours_year"] = d.WKHP * d.WKWN
    d["hourly"] = d.wage / d.hours_year
    d["sex"] = d.SEX.map({1: "Men", 2: "Women"})
    d["race_eth"] = np.select([d.HISP > 1, d.RAC1P == 1, d.RAC1P == 2, d.RAC1P == 6], ["Hispanic", "White", "Black", "Asian"], "Other or multiple")
    d["educ"] = np.select([d.SCHL <= 15, d.SCHL <= 17, d.SCHL <= 19, d.SCHL == 20, d.SCHL == 21, d.SCHL == 22], [0, 1, 2, 3, 4, 5], 6)
    d.loc[d.SCHL.isna(), "educ"] = np.nan
    d["AGE2"] = d.AGEP ** 2 / 100
    d["occ_group"] = _bin(d.OCCP, OCC_EDGES, OCC_NAMES)
    d["ind_group"] = _bin(d.INDP, IND_EDGES, IND_NAMES)
    top = d.OCCP.value_counts().head(60).index
    d["occ_detail"] = d.OCCP.where(d.OCCP.isin(top), "other")
    d["mode"] = np.select([d.JWTRNS == 1, d.JWTRNS.between(2, 6), d.JWTRNS.isin([9, 10]), d.JWTRNS == 11, d.JWTRNS.isin([7, 8, 12])],
                          ["Car", "Public transit", "Walk or bike", "Work from home", "Other"], None)
    d.loc[d.JWTRNS.isna(), "mode"] = None
    d.loc[(d["mode"] == "Car") & (d.JWRIP == 1), "mode"] = "Drive alone"
    d.loc[d["mode"] == "Car", "mode"] = "Carpool"
    d["employed"] = d.ESR.isin([1, 2, 4, 5])
    d["age_band"] = pd.cut(d.AGEP, [0, 24, 34, 44, 54, 64, 120], labels=["under 25", "25-34", "35-44", "45-54", "55-64", "65+"], right=True)
    for c in ("COW", "MAR", "NATIVITY", "DIS", "ENG", "PUMA"):
        d[c + "_n"] = d[c]
    return d


def wage_workers(d):
    """Employees aged 25-64 with positive wages, hours and weeks, and a believable hourly wage ($4 to $400)."""
    m = d.AGEP.between(25, 64) & d.ESR.isin([1, 2]) & d.COW.between(1, 5) & (d.WAGP > 0) & (d.WKHP > 0) & (d.WKWN > 0)
    w = d[m & d.hourly.between(4, 400) & d.occ_group.notna() & d.ind_group.notna()].copy()
    w["y"] = np.log(w.hourly)
    w["ENG"] = w.ENG.fillna(0)
    for c in FEATS_CAT:
        w[c] = w[c].astype(str).astype("category")
    for c in FEATS_PROTECTED:
        w[c] = w[c].astype(str).astype("category")
    return w, int(m.sum()), int((m & ~d.hourly.between(4, 400)).sum())
