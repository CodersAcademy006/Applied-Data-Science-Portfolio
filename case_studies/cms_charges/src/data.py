"""Load and prepare the CMS inpatient file. One row = one hospital billing one DRG (a procedure or diagnosis bundle) in one year."""
import os, pathlib, re
import numpy as np, pandas as pd

SMOKE = bool(os.environ.get("CMS_SAMPLE"))
PROJ = pathlib.Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "cms.parquet"
SEED = 7
COLS = ['drg_name', 'pid', 'name', 'addr', 'city', 'state', 'zip', 'hrr', 'n', 'chg', 'pay', 'mcare']

# keyword -> body-system family. The first match wins, so order matters.
FAMILY = [("heart", r"MYOCARDIAL|VASCULAR|HEART|CARDIAC|CIRCULATORY|CORONARY|PACEMAKER|DEFIBRILL|ATHEROSCLEROSIS|HYPERTENSION|ARRHYTHMIA|ANGINA|SYNCOPE|CHEST PAIN|PERC CARDIOVASC|CARDIOVASC"),
          ("bones and joints", r"JOINT|FEMUR|HIP|SPINAL|FUSION|BACK|MUSCULOSKEL|CONNECTIVE|AMPUTAT|FRACTURES|BONE"),
          ("lungs", r"PULMON|RESPIRAT|PNEUMONIA|BRONCH|COPD|PLEURAL|SIMPLE PNEUMONIA|PULMONARY"),
          ("brain and nerves", r"NERV|CEREBR|INTRACRANIAL|STROKE|SEIZURE|HEADACHE|CRANIAL|TRANSIENT ISCHEMIA|CONCUSSION|DELIRIUM|EXTRACRANIAL"),
          ("digestive", r"DIGEST|GASTRO|ESOPHAG|INTESTIN|BOWEL|HERNIA|APPENDIX|ABDOMINAL|BILIARY|PANCREAS|LIVER|G\.I\.|ESOPH|COLON|PERITONEAL|CHOLECYST"),
          ("kidney and urine", r"KIDNEY|RENAL|URINARY|URETHRAL"),
          ("blood and infection", r"SEPTICEMIA|INFECTION|BLOOD|DIABETES|NUTRITION|METABOL|ENDOCRINE|MISC DISORDERS|FLUID|ELECTROLYTE|LEUKEMIA|LYMPHOMA")]


def prepare_cols(d):
    d = d.copy(); d.columns = COLS
    d["drg_code"] = d.drg_name.astype(str).str[:3]
    d["drg_text"] = d.drg_name.astype(str).str[6:]
    d["state"] = d.state.astype(str)
    d["hrr_name"] = d.hrr.astype(str)
    d["hrr"] = d.hrr_name
    d["zip3"] = (d.zip // 100).astype(int)
    d["severity"] = np.where(d.drg_text.str.contains(r"W MCC"), "major", np.where(d.drg_text.str.contains(r"W CC|W CC/MCC"), "minor", "none"))
    d["surgical"] = d.drg_text.str.contains(r"PROC|PACEMAKER|JOINT REPLACEMENT|FUSION|CHOLECYST", regex=True)
    def fam(t):
        for k, pat in FAMILY:
            if re.search(pat, t): return k
        return "other"
    d["family"] = d.drg_text.map(fam)
    for c in ["chg", "pay", "mcare"]:
        d["log_" + c] = np.log(d[c])
    d["log_markup"] = d.log_chg - d.log_pay
    d["hrr_code"] = pd.Categorical(d.state + "|" + d.hrr).codes
    d["log_n"] = np.log(d.n)
    return d


def load_raw():
    d = pd.read_parquet(RAW)
    if SMOKE:  # keeps whole hospitals so a sample still looks like the real file
        keep = set(np.random.RandomState(0).choice(d.provider_id.unique(), 600, replace=False))
        d = d[d.provider_id.isin(keep)].reset_index(drop=True)
    return d


def prepare(raw):
    return prepare_cols(raw)


def split(d, share=0.2, seed=SEED):
    """Hospital-level split: every row of a hospital goes to the same side. Exam hospitals are never seen in development."""
    rs = np.random.RandomState(seed)
    ids = np.sort(d.pid.unique())
    ex = set(rs.choice(ids, int(len(ids) * share), replace=False))
    m = d.pid.isin(ex).values
    return d[~m].reset_index(drop=True), d[m].reset_index(drop=True)
