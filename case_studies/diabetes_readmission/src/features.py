"""Feature engineering. Nothing here looks at the target, so it is safe to apply before the split."""
import numpy as np
import pandas as pd
from data import icd_group, MED_COLS, AGE_ORDER

NUM = ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
       "number_emergency", "number_inpatient", "number_diagnoses", "prior_visits", "n_drugs_on", "n_drugs_changed",
       "labs_per_day", "meds_per_day"]
TOP_SPEC = 12


def _disp(i):
    if i == 1: return "Home"
    if i in (6, 8): return "Home with health service"
    if i in (3, 4, 5, 22, 23, 24): return "Nursing, rehab or long-term care"
    if i == 7: return "Left against advice"
    if i in (18, 25, 26): return "Unknown"
    return "Other hospital or institution"


def _src(i):
    if i in (1, 2, 3): return "Referral (physician, clinic, HMO)"
    if i == 7: return "Emergency room"
    if i in (4, 5, 6, 10, 18, 22, 25, 26): return "Transfer from another facility"
    return "Other or unknown"


def _typ(i):
    return {1: "Emergency", 2: "Urgent", 3: "Elective"}.get(i, "Other or unknown")


def add_features(df, top_spec=None):
    f = df.copy()
    f["age_mid"] = f.age.map({a: 5 + 10 * i for i, a in enumerate(AGE_ORDER)})
    for k in (1, 2, 3):
        f[f"dx{k}_group"] = icd_group(f[f"diag_{k}"])
    f["disp_group"] = f.discharge_disposition_id.map(_disp)
    f["source_group"] = f.admission_source_id.map(_src)
    f["type_group"] = f.admission_type_id.map(_typ)
    top = top_spec if top_spec is not None else f.medical_specialty.value_counts().index[:TOP_SPEC].tolist()
    f["specialty_group"] = np.where(f.medical_specialty.isin(top), f.medical_specialty, "Other specialty")
    f["prior_visits"] = f.number_outpatient + f.number_emergency + f.number_inpatient
    meds = f[[c for c in MED_COLS if c in f.columns]]
    f["n_drugs_on"] = (meds != "No").sum(axis=1)
    f["n_drugs_changed"] = meds.isin(["Up", "Down"]).sum(axis=1)
    f["labs_per_day"] = f.num_lab_procedures / f.time_in_hospital
    f["meds_per_day"] = f.num_medications / f.time_in_hospital
    f["med_change"] = (f.change == "Ch").astype(int)
    f["on_diabetes_med"] = (f.diabetesMed == "Yes").astype(int)
    f["a1c_tested"] = (f.A1Cresult != "None").astype(int)
    return f


CAT = ["race", "gender", "payer_code", "specialty_group", "dx1_group", "dx2_group", "dx3_group", "disp_group", "source_group",
       "type_group", "max_glu_serum", "A1Cresult"]
FLAGS = ["med_change", "on_diabetes_med"]
GROUPS = {
    "who (age, race, gender)": ["age_mid", "race", "gender"],
    "prior hospital use": ["number_outpatient", "number_emergency", "number_inpatient", "prior_visits"],
    "this stay": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses", "labs_per_day", "meds_per_day"],
    "diagnoses (ICD-9 groups)": ["dx1_group", "dx2_group", "dx3_group"],
    "admission and discharge": ["disp_group", "source_group", "type_group"],
    "diabetes care": ["max_glu_serum", "A1Cresult", "med_change", "on_diabetes_med", "n_drugs_on", "n_drugs_changed"],
    "payer and specialty": ["payer_code", "specialty_group"],
    "drug-by-drug": [f"drug_{c}" for c in ["insulin", "metformin", "glipizide", "glyburide", "pioglitazone", "rosiglitazone", "glimepiride"]],
}


def make_X(f, cols=None):
    """Model table: categories as pandas 'category' (LightGBM reads them directly), numbers as numbers."""
    X = f.copy()
    for c in ["insulin", "metformin", "glipizide", "glyburide", "pioglitazone", "rosiglitazone", "glimepiride"]:
        X[f"drug_{c}"] = X[c]
    cols = cols or [c for g in GROUPS.values() for c in g]
    X = X[cols].copy()
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype).startswith("str"):
            X[c] = X[c].astype("category")
    return X
