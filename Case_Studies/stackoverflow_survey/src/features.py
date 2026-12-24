"""Turn the prepared table into model matrices. Option lists are picked by how common they are in the DEV rows only."""
import numpy as np
import pandas as pd

NUM = ["yrs", "exp", "age_mid", "edu", "org_log", "n_lang", "n_db", "n_cloud", "freelance"]
CATS = {"workset": ["remote", "hybrid", "in_person", "flexible"], "icpm": ["ic", "senior_ic", "both", "manager"]}
TOP_K = {"lang": 14, "db": 8, "cloud": 6, "role": 12}


def make_vocab(dev, min_share=0.02):
    """Which multi-select options and industries become columns (by prevalence among answerers in dev)."""
    v = {"industry": dev.industry.value_counts().head(10).index.tolist()}
    for pre, k in TOP_K.items():
        cols = [c for c in dev.columns if c.startswith(pre + "_")]
        if not cols: v[pre] = []; continue
        share = dev[cols].mean().sort_values(ascending=False)
        v[pre] = share[share >= min_share].head(k).index.tolist()
    return v


def build(df, vocab, with_multi=True, with_cats=True):
    X = df[[c for c in NUM if c in df]].copy()
    if with_cats:
        for col, levels in CATS.items():
            for lv in levels: X[f"{col}_{lv}"] = np.where(df[col].isna(), np.nan, (df[col] == lv).astype(float))
        for ind in vocab["industry"]: X["ind_" + str(ind)[:20]] = (df.industry == ind).astype(float)
    if with_multi:
        for pre in TOP_K:
            for c in vocab.get(pre, []): X[c] = df[c]
    X.columns = [str(c).replace(" ", "_").replace(",", "").replace("/", "_") for c in X.columns]
    return X


def groups_of(cols):
    """Column name -> feature family, for ablations and plots."""
    out = {}
    for c in cols:
        if c in ("yrs", "exp", "age_mid"): out[c] = "experience and age"
        elif c in ("edu",): out[c] = "education"
        elif c in ("org_log",): out[c] = "company size"
        elif c.startswith(("workset_", "icpm_", "freelance")): out[c] = "work setup"
        elif c.startswith("ind_"): out[c] = "industry"
        elif c.startswith(("lang_", "n_lang")): out[c] = "languages"
        elif c.startswith(("db_", "n_db", "cloud_", "n_cloud")): out[c] = "databases and cloud"
        elif c.startswith("role_"): out[c] = "job roles"
        elif c in ("country_enc",): out[c] = "country"
        else: out[c] = "other"
    return out


def sat_frame(rows, ref):
    """Satisfaction table. ref maps ResponseId to the log pay the salary model expects for that person (out-of-fold on dev, exam prediction on exam).
    rel_pay = actual log pay minus expected log pay: positive means paid above people like them."""
    s = rows.reset_index(drop=True).copy()
    s["ly"] = np.where((s.usd >= 1000) & (s.usd <= 1e6), np.log(s.usd.clip(lower=1)), np.nan)
    s["rel_pay"] = s.ly - s.resp.map(ref)
    return s


def sat_matrix(s, vocab):
    X = build(s, vocab)
    for c in ("ly", "rel_pay", "ai_sent", "has_so"): X[c] = s[c]
    X["gender_woman"] = (s.gender == "woman").astype(float)
    return X
