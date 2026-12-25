"""Load, audit and clean the Diabetes 130-US Hospitals table. Every cleaning rule is logged with a count."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "diabetic_data.csv"
EXPIRED = [11, 19, 20, 21]      # patient died: cannot be readmitted
HOSPICE = [13, 14]              # discharged to hospice: comfort care, readmission is not the plan
AGE_ORDER = [f"[{a}-{a+10})" for a in range(0, 100, 10)]
MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide", "glipizide",
            "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
            "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
            "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]


def load_raw(path=DATA):
    """Read every cell as written. keep_default_na=False matters: 'None' in A1Cresult is a real answer
    (test not done) and pandas would silently turn it into NaN."""
    return pd.read_csv(path, keep_default_na=False, na_values=[], dtype={"diag_1": str, "diag_2": str, "diag_3": str})


def icd_group(code):
    """ICD-9 code (string) -> broad disease group, following the grouping used in the original paper."""
    s = pd.Series(code, dtype="object").fillna("?").astype(str)
    num = pd.to_numeric(s.where(~s.str[0].isin(["V", "E", "?"])), errors="coerce")
    out = pd.Series("Other", index=s.index, dtype="object")
    out[s == "?"] = "Missing"
    out[s.str[0].isin(["V", "E"])] = "Supplementary (V/E codes)"
    for name, lo, hi in [("Neoplasms", 140, 240), ("Musculoskeletal", 710, 740), ("Genitourinary", 580, 630),
                         ("Injury", 800, 1000), ("Digestive", 520, 580), ("Respiratory", 460, 520), ("Circulatory", 390, 460)]:
        out[(num >= lo) & (num < hi)] = name
    out[num.between(785, 785.999)] = "Circulatory"
    out[num.between(786, 786.999)] = "Respiratory"
    out[num.between(787, 787.999)] = "Digestive"
    out[num.between(788, 788.999)] = "Genitourinary"
    out[num.between(250, 250.999)] = "Diabetes"
    return out.values


def audit(df):
    """Counts of every data-quality issue we check for."""
    q = (df == "?")
    return {
        "rows": len(df), "columns": df.shape[1],
        "distinct patients": int(df.patient_nbr.nunique()),
        "rows from patients seen more than once": int(df.patient_nbr.duplicated(keep=False).sum()),
        "weight is '?'": int(q.weight.sum()), "payer_code is '?'": int(q.payer_code.sum()),
        "medical_specialty is '?'": int(q.medical_specialty.sum()), "race is '?'": int(q.race.sum()),
        "diag_3 is '?'": int(q.diag_3.sum()), "diag_1 is '?'": int(q.diag_1.sum()),
        "discharged as expired": int(df.discharge_disposition_id.isin(EXPIRED).sum()),
        "discharged to hospice": int(df.discharge_disposition_id.isin(HOSPICE).sum()),
        "discharge code unknown (18, 25, 26)": int(df.discharge_disposition_id.isin([18, 25, 26]).sum()),
        "gender Unknown/Invalid": int((df.gender == "Unknown/Invalid").sum()),
        "columns with one single value": int((df.nunique() == 1).sum()),
        "duplicate encounter ids": int(df.encounter_id.duplicated().sum()),
    }


def clean(df, keep_ended=False):
    """Returns (clean_df, log). Drops rows where readmission is impossible or the record is unusable, fixes '?'."""
    log, out = [], df.copy()
    for name, fn in [
        ("discharged as expired (died, cannot be readmitted)", lambda d: d.discharge_disposition_id.isin(EXPIRED)),
        ("discharged to hospice (comfort care, readmission is not the plan)", lambda d: d.discharge_disposition_id.isin(HOSPICE)),
        ("gender Unknown/Invalid", lambda d: d.gender == "Unknown/Invalid"),
    ]:
        mask = fn(out); log.append((name, int(mask.sum())))
        if not (keep_ended and ("expired" in name or "hospice" in name)): out = out[~mask]
    consts = [c for c in out.columns if out[c].nunique() == 1]
    drop = ["weight"] + consts
    log.append((f"columns dropped: weight (97% '?') and single-value columns {consts}", len(drop)))
    out = out.drop(columns=drop)
    for c, lab in [("race", "Unknown"), ("payer_code", "Missing"), ("medical_specialty", "Missing")]:
        n = int((out[c] == "?").sum()); out[c] = out[c].replace("?", lab); log.append((f"{c}: '?' kept as its own category '{lab}'", n))
    for c in ["diag_1", "diag_2", "diag_3"]:
        n = int((out[c] == "?").sum()); out[c] = out[c].replace("?", np.nan); log.append((f"{c}: '?' turned into empty", n))
    out["y"] = (out.readmitted == "<30").astype(int)
    return out.reset_index(drop=True), log
