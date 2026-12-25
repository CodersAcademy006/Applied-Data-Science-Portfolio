"""Load, derive and clean the Stack Overflow Developer Survey table. Every cleaning rule is logged with a row count."""
import os, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("SO_SAMPLE") == "1"                 # real-data sample (get_data.py --sample) for quick code checks
RAW = DATA / ("sample.csv" if SMOKE else "survey_results_public.csv")
SEED = 42

# multi-select questions: prefix -> source column (a cell holds every ticked option joined by ';')
MULTI = {"lang": "LanguagesHaveWorkedWith", "db": "DatabasesHaveWorkedWith", "cloud": "CloudPlatHaveWorkedWith",
         "web": "WebFrameworkHaveWorkedWith", "ide": "DevIDEHaveWorkedWith", "role": "Role", "aiuse": "AISelect"}
LABELS = {}                                                # slug -> original option text, filled by multi_hot
SHORT_COUNTRY = {"United States of America": "USA", "United Kingdom of Great Britain and Northern Ireland": "UK",
                 "Russian Federation": "Russia", "Iran, Islamic Republic of...": "Iran", "Viet Nam": "Vietnam",
                 "Republic of Korea": "South Korea", "Hong Kong (S.A.R.)": "Hong Kong", "United Republic of Tanzania": "Tanzania"}


def load_raw(path=RAW):
    return pd.read_csv(path, low_memory=False, encoding="utf-8-sig")


def slug(s):
    s = str(s).lower().replace("++", "pp").replace("#", "sharp").replace("+", "plus")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:28]


def multi_hot(s, prefix):
    """Turn 'a;b;c' cells into 0/1 columns. A row that skipped the question gets NaN (not 0): skipping is not the same as ticking nothing."""
    h = s.dropna().astype(str).str.get_dummies(sep=";")
    h.columns = [c.strip() for c in h.columns]
    if h.columns.duplicated().any(): h = h.T.groupby(level=0).max().T
    out = h.astype(float)
    cols = []
    for opt in out.columns:
        k = f"{prefix}_{slug(opt)}"
        while k in cols: k += "x"
        cols.append(k); LABELS[k] = opt
    out.columns = cols
    return out.reindex(s.index)                             # unanswered rows become all-NaN


def parse_range_mid(txt):
    """'35-44 years old' -> 39.5 ; 'Under 18' -> 16 ; '65 years or older' -> 70 ; unknown -> NaN."""
    if not isinstance(txt, str): return np.nan, np.nan
    n = [float(x) for x in re.findall(r"\d+", txt.replace(",", ""))]
    if "Under" in txt and n: return n[0] - 2, n[0] - 1
    if ("older" in txt or "more" in txt) and n: return n[0] + 5, n[0] + 10
    if len(n) >= 2: return (n[0] + n[1]) / 2, n[1]
    return np.nan, np.nan


def org_size(txt):
    """Company size text to a number of employees (middle of the band); 'I don't know' -> NaN."""
    if not isinstance(txt, str): return np.nan
    if "Just me" in txt: return 1.0
    n = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", txt)]
    if not n: return np.nan
    if "Less than" in txt: return n[0] / 2
    if "more" in txt: return n[0] * 1.5
    return float(np.sqrt(n[0] * n[1])) if len(n) >= 2 else n[0]


EDU_KEYS = [("Primary", 1), ("Secondary", 2), ("Some college", 3), ("Associate", 4), ("Bachelor", 5), ("Master", 6), ("Professional", 7)]
AI_SENT = {"Very favorable": 2, "Somewhat favorable": 1, "Neutral": 0, "Somewhat unfavorable": -1, "Very unfavorable": -2}


def edu_rank(t):
    if not isinstance(t, str): return np.nan
    for k, v in EDU_KEYS:
        if t.startswith(k): return float(v)
    return np.nan


def work_setting(t):
    if not isinstance(t, str): return np.nan
    t = t.lower()
    if t.startswith("remote"): return "remote"
    if t.startswith("in-person"): return "in_person"
    if "hybrid" in t: return "hybrid"
    return "flexible"


def icpm(t):
    if not isinstance(t, str): return np.nan
    if "senior or staff" in t: return "senior_ic"
    if t.startswith("Both"): return "both"
    if t.startswith("People"): return "manager"
    return "ic"


def gender(t):
    if not isinstance(t, str): return "unknown"
    t = t.strip()
    if t == "Man": return "man"
    if t == "Woman": return "woman"
    if t.startswith("Non-binary") or t.startswith("Prefer to self"): return "another"
    return "unknown"


def prepare(raw):
    """Derived columns used everywhere. Returns a new frame; nothing is dropped here."""
    d = pd.DataFrame(index=raw.index)
    d["resp"] = raw["ResponseId"]
    am = raw["Age"].map(parse_range_mid)
    d["age_mid"] = [a[0] for a in am]; d["age_hi"] = [a[1] for a in am]
    d["edu"] = raw["Education"].map(edu_rank)
    d["org"] = raw["OrgSize"].map(org_size); d["org_log"] = np.log(d["org"])
    d["yrs"] = pd.to_numeric(raw["YearsCode"], errors="coerce"); d["exp"] = pd.to_numeric(raw["WorkExp"], errors="coerce")
    d["country"] = raw["Country"].replace(SHORT_COUNTRY)
    d["cur"] = raw["Currency"].astype(str).str[:3].where(raw["Currency"].notna())
    d["comp"] = pd.to_numeric(raw["Compensation"], errors="coerce"); d["usd"] = pd.to_numeric(raw["ConvertedCompYearly"], errors="coerce")
    emp = raw["Employment"].fillna("").str.split(";")
    d["employed"] = emp.map(lambda t: any(x.strip().startswith(("Employed", "Independent")) for x in t))
    d["freelance"] = emp.map(lambda t: any(x.strip().startswith("Independent") for x in t)).astype(float)
    d["workset"] = raw["WorkSetting"].map(work_setting); d["icpm"] = raw["ICorPM"].map(icpm)
    d["industry"] = raw["Industry"].fillna("not answered")
    d["gender"] = raw["Gender"].map(gender)
    d["jobsat"] = pd.to_numeric(raw["JobSat"], errors="coerce")
    d["ai_sent"] = raw["AISentiment"].map(AI_SENT)
    d["has_so"] = raw["SOAccount"].eq("Yes").astype(float).where(raw["SOAccount"].notna())
    d["job_hard"] = raw["JobDifficulty"]
    d["job_easy"] = raw["JobEase"]
    d["code_main"] = raw["CodeMain"]
    for pre, col in MULTI.items():
        if col in raw: d = d.join(multi_hot(raw[col], pre))
    for pre in ("lang", "db", "cloud"):
        cols = [c for c in d.columns if c.startswith(pre + "_")]
        d[f"n_{pre}"] = d[cols].sum(axis=1, min_count=1) if cols else np.nan
    return d


def fx_audit(d):
    """Per currency: how stable is the implied rate usd/comp? Rows far from the currency's median rate are flagged."""
    x = d[(d.comp > 0) & (d.usd > 0) & d.cur.notna()].copy()
    x["rate"] = x.usd / x.comp
    med = x.groupby("cur").rate.transform("median")
    x["off"] = (x.rate / med - 1).abs() > 0.02
    g = x.groupby("cur").agg(n=("rate", "size"), median_rate=("rate", "median"), off_share=("off", "mean"),
                              median_comp_all=("comp", "median"))
    g["median_comp_off"] = x[x.off].groupby("cur").comp.median()
    return x, g.sort_values("n", ascending=False)


def pay_table(d):
    """The rows used for salary work, with a cleaning log. Hard rules only; the statistical outlier flag is added separately."""
    log = [("all responses", len(d), "")]
    def step(df, name, mask, why):
        out = df[mask]; log.append((name, len(out), why)); return out
    t = step(d, "employed or freelancing", d.employed, "students, retired and not-employed people do not have a job salary")
    t = step(t, "has a pay figure in a currency", (t.comp > 0) & (t.usd > 0) & t.cur.notna(), "blank, zero or negative answers carry no pay")
    t = step(t, "pay at least 1,000 USD a year", t.usd >= 1000, "below this the figure is almost surely monthly, in thousands or a typo")
    t = step(t, "pay at most 1,000,000 USD a year", t.usd <= 1_000_000, "above this the figure is almost surely a currency or unit slip")
    t = step(t, "work experience fits the age", ~(t.exp > (t.age_hi - 14)), "someone cannot have worked more years than age minus 14")
    t = step(t, "country given", t.country.notna(), "needed for the country effect")
    t = t.copy(); t["ly"] = np.log(t.usd)
    return t, pd.DataFrame(log, columns=["step", "rows_left", "why"])


def country_outlier_flag(t, min_n=15, z=3.5):
    """Robust z-score of log pay inside each country (median and MAD). Countries with fewer than min_n rows are never flagged."""
    g = t.groupby("country").ly
    med = g.transform("median"); mad = g.transform(lambda s: np.median(np.abs(s - s.median()))) * 1.4826
    n = g.transform("size")
    zz = (t.ly - med) / mad.replace(0, np.nan)
    return ((zz.abs() > z) & (n >= min_n)).fillna(False)


def is_exam(resp, frac=0.2, seed=SEED):
    """True for the rows that belong to the sealed exam. A pure function of ResponseId, so every table (salary, satisfaction) agrees on who is in the exam."""
    h = (np.asarray(resp, dtype=np.int64) * 2654435761 + seed * 40503) % (2 ** 31 - 1)
    return h / float(2 ** 31 - 1) < frac


def split(d, frac_exam=0.2, seed=SEED):
    """Dev rows and exam rows. The exam rows are used once, in notebook 03."""
    m = is_exam(d.resp.values, frac_exam, seed)
    return d[~m].copy(), d[m].copy()


def load_prepared():
    """raw and prepared tables, with the prepared one cached on disk (building the 0/1 option columns takes about 20 s)."""
    import pickle
    raw = load_raw(); cache = DATA / ("prepared_sample.pkl" if SMOKE else "prepared.pkl")
    if cache.exists():
        d, lab = pickle.loads(cache.read_bytes()); LABELS.update(lab)
    else:
        d = prepare(raw); cache.write_bytes(pickle.dumps((d, dict(LABELS))))
    return raw, d
