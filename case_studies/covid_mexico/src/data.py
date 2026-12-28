"""Load and prepare the Mexico COVID-19 file. One row = one person who got a test.

Key facts the code relies on (all checked in notebook 0):
- The death date is only filled in if the person had died by the day the record was written (FECHA_ARCHIVO).
  So a person who dies later still shows as alive: the "label" has a clock. We treat the file as survival data
  with censoring at the record day.
- Codes 97, 98 and 99 mean "not applicable / not known / not given" and are turned into missing values.
"""
import os, pathlib
import numpy as np, pandas as pd

SMOKE = bool(os.environ.get("COVID_SAMPLE"))
PROJ = pathlib.Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "covid.parquet"
SEED = 7
H = 14  # horizon in days for the fixed-window outcome "died within 14 days of first symptoms"
COMORB = ["DIABETES", "EPOC", "ASMA", "INMUSUPR", "HIPERTENSION", "OTRA_COM", "CARDIOVASCULAR", "OBESIDAD", "RENAL_CRONICA", "TABAQUISMO"]
COMORB_NAMES = ["diabetes", "COPD", "asthma", "immune suppression", "high blood pressure", "other illness", "heart and vessels", "obesity", "chronic kidney", "smoking"]
EXAM_START = pd.Timestamp("2020-05-11")  # first symptom day of the sealed exam
# three feature sets: the person, then what the clinic sees at the door, then how the person got into the file
PEOPLE = ["EDAD", "male", "pregnant"] + COMORB
DOOR = PEOPLE + ["pneumonia", "hospitalized", "admit_delay"]
QUEUE = DOOR + ["sentinel", "sector", "state", "positive"]


def load_raw():
    d = pd.read_parquet(RAW)
    if SMOKE:
        d = d.sample(30000, random_state=0).reset_index(drop=True)
    return d


def prepare(raw):
    d = pd.DataFrame(index=raw.index)
    d["onset"] = pd.to_datetime(raw.FECHA_SINTOMAS)
    d["admit"] = pd.to_datetime(raw.FECHA_INGRESO)
    d["archive"] = pd.to_datetime(raw.FECHA_ARCHIVO)
    d["died_on"] = pd.to_datetime(raw.FECHA_DEF.where(raw.FECHA_DEF != "9999-99-99"), errors="coerce")
    d["dead"] = d.died_on.notna()
    d["fu"] = (d.archive - d.onset).dt.days.clip(lower=0)               # days between first symptoms and the day the record was written
    d["t"] = np.where(d.dead, (d.died_on - d.onset).dt.days, d.fu).clip(min=0)  # days observed: until death, or until the record day
    d["EDAD"] = raw.EDAD.astype(float)
    d["male"] = (raw.SEXO == 2).astype(float)                           # 1 = woman, 2 = man in the source file
    yn = lambda c: raw[c].map({1: 1.0, 2: 0.0})                         # yes/no columns; 97, 98, 99 become missing
    for c in COMORB + ["NEUMONIA"]:
        d[c] = yn(c)
    d["pregnant"] = yn("EMBARAZO").fillna(0.0)                          # 97 = not applicable (men); treated as no
    d["pneumonia"] = d.NEUMONIA
    d["hospitalized"] = (raw.TIPO_PACIENTE == 2).astype(float)          # 1 = went home, 2 = stayed in hospital
    d["admit_delay"] = (d.admit - d.onset).dt.days.clip(0, 30).astype(float)
    d["sentinel"] = (raw.ORIGEN == 1).astype(float)                     # 1 = USMER sentinel clinic (tests a sample of mild cases)
    d["sector"] = raw.SECTOR.astype(float)
    d["state"] = raw.ENTIDAD_UM.astype(float)
    d["positive"] = (raw.RESULTADO == 1).astype(float)
    d["icu"] = raw.UCI.map({1: 1.0, 2: 0.0})                            # only filled for people who stayed in hospital
    d["intubated"] = raw.INTUBADO.map({1: 1.0, 2: 0.0})
    d["state_name"] = raw.ENTIDAD.astype(str).str.strip("'")
    d["is_exam"] = d.onset >= EXAM_START
    return d.reset_index(drop=True)


def split(d):
    return d[~d.is_exam].copy(), d[d.is_exam].copy()


def censor_curve(df, hmax=60):
    """Kaplan-Meier curve of CENSORING: the share of people whose record would still be unwritten after day t.
    A death counts as 'not censored' here. Returns G with G[t] for t = 0..hmax."""
    t = df.t.clip(upper=hmax).astype(int).values; cen = (~df.dead.values).astype(int)
    n = len(t); G = np.ones(hmax + 1); s = 1.0
    c_at = np.bincount(t, weights=cen, minlength=hmax + 1); all_at = np.bincount(t, minlength=hmax + 1); risk = n
    for k in range(hmax + 1):
        if risk > 0: s *= 1 - c_at[k] / risk
        G[k] = s; risk -= all_at[k]
    return G


def _weeks(df):
    return df.onset.dt.to_period("W").dt.start_time


def censor_curves(df, min_n=200):
    """Censoring curves per (stay type, week of first symptoms). The week matters a lot: rows from the first big file dump
    all have 14+ days of follow-up, rows from later weeks were written within days of onset, so one curve for everybody
    would be wrong. Groups with fewer than `min_n` people use the curve of their stay type alone (key 0.0 or 1.0)."""
    out = {g: censor_curve(df[df.hospitalized == g]) for g in (0.0, 1.0)}
    wk = _weeks(df)
    for (g, w), sub in df.groupby([df.hospitalized, wk]):
        if len(sub) >= min_n: out[(g, w)] = censor_curve(sub)
    return out


def y14(df, Gs):
    """Fixed-window outcome with weights that undo the clock.
    y = 1 if the person died within H days of first symptoms. Rows whose record was written before day H and who had not died
    cannot be labelled (they might die later): weight 0. Everyone else gets weight 1 / G(min(t, H)), which counts each
    labelled person as many times as people like them (same stay type, same week of onset) who dropped out of view
    (inverse probability of censoring weighting).
    Gs is a dict from censor_curves, or one curve (array) used for everybody."""
    t = df.t.values.astype(int); tt = np.minimum(t, H)
    died = (df.dead.values & (t <= H))
    known = died | (df.fu.values >= H) | df.dead.values
    if isinstance(Gs, dict):
        g = np.ones(len(df)); wk = _weeks(df).values; hh = df.hospitalized.values
        key = pd.Series(list(zip(hh, wk)), index=df.index)
        for k_, idx in key.groupby(key).indices.items():
            G = Gs.get(k_, Gs[k_[0]]); g[idx] = G[tt[idx]]
    else:
        g = Gs[tt]
    w = np.where(known, 1.0 / np.maximum(g, 0.02), 0.0)
    return died.astype(float), w


def time_folds(d):
    """Rolling-origin splits on first-symptom date: train up to the cut, test on the window after it."""
    cuts = [("train to 31 Mar, test 1-15 Apr", "2020-03-31", "2020-04-15"), ("train to 15 Apr, test 16-30 Apr", "2020-04-15", "2020-04-30"), ("train to 30 Apr, test 1-10 May", "2020-04-30", "2020-05-10")]
    out = []
    for name, a, b in cuts:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        out.append((name, d.index[d.onset <= a], d.index[(d.onset > a) & (d.onset <= b)]))
    return out
