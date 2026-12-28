"""Load, audit, clean and split the Amazon Fine Food Reviews table. Every cleaning rule logs how many rows it touches."""
import os
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("AMAZON_SAMPLE") == "1"                 # small made-up table, only checks that the code runs
FRAC = float(os.environ.get("AMAZON_FRAC", "1.0" if SMOKE else "0.25"))   # share of USERS kept for modelling (all of their reviews)
RAW = DATA / ("sample.parquet" if SMOKE else "reviews.parquet")
MIN_VOTES = 5                                                   # helpfulness share is only trusted when at least this many people voted
COLS = ["id", "item", "user", "h_num", "h_den", "score", "time", "summary", "text"]


def load_raw(path=RAW):
    return add_dates(pd.read_parquet(path)[COLS])


def add_dates(df):
    df = df.copy(); df["date"] = pd.to_datetime(df.time, unit="s"); df["year"] = df.date.dt.year
    return df


def audit(df):
    """Counts of every data-quality issue we check for."""
    t = df.text.fillna("")
    key = ["user", "time", "text"]
    dup = df.duplicated(key, keep="first")
    texts = df.groupby("text").user.nunique()
    return {
        "rows": len(df),
        "empty text": int((t.str.strip() == "").sum()),
        "missing summary": int(df.summary.isna().sum()),
        "votes: yes votes above total votes": int((df.h_num > df.h_den).sum()),
        "score outside 1 to 5": int((~df.score.between(1, 5)).sum()),
        "same user + same second + same text (repeat copies)": int(dup.sum()),
        "texts used by 2 or more different users": int((texts > 1).sum()),
        "html tags like <br /> in text": int(t.str.contains(r"<[^>]+>", regex=True).sum()),
        "web links in text": int(t.str.contains(r"http|www\.", regex=True).sum()),
        "very short text (under 3 words)": int((t.str.split().str.len() < 3).sum()),
    }


def clean(df, dedup=True, now=None):
    """Returns (cleaned table, log of rows touched). dedup=False keeps repeat copies (used to measure their leak)."""
    log = []
    d = add_dates(df) if "date" not in df else df.copy()
    n = int((d.text.fillna("").str.strip() == "").sum()); d = d[d.text.fillna("").str.strip() != ""]; log.append(("drop empty text", n))
    bad = d.h_num > d.h_den
    d.loc[bad, ["h_num", "h_den"]] = np.nan; log.append(("impossible votes set to missing", int(bad.sum())))
    if dedup:
        dup = d.duplicated(["user", "time", "text"], keep="first"); d = d[~dup]; log.append(("drop repeat copies of one review under other products", int(dup.sum())))
    html = d.text.str.contains(r"<[^>]+>", regex=True)
    d["text"] = d.text.str.replace(r"<[^>]+>", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    log.append(("html tags replaced by a space", int(html.sum())))
    d["helpful_share"] = np.where(d.h_den >= MIN_VOTES, d.h_num / d.h_den, np.nan)
    d["age_days"] = ((now if now is not None else d.date.max()) - d.date).dt.days
    return d.reset_index(drop=True), pd.DataFrame(log, columns=["rule", "rows"])


def pool(df, frac=FRAC):
    """Keep a hash-chosen share of USERS with all of their reviews, so repeat reviewers stay realistic."""
    if frac >= 1: return df
    h = pd.util.hash_pandas_object(df.user, index=False).to_numpy() % 10000
    return df[h < frac * 10000]


def sentiment(df):
    """Task A: stars 1-2 = 0 (negative), 4-5 = 1 (positive); 3 stars dropped."""
    d = df[df.score != 3].copy(); d["y"] = (d.score >= 4).astype(int)
    return d.reset_index(drop=True)


def dev_exam(df, months=12, now=None):
    """Final exam = the last `months` of data, from users who never reviewed earlier. Dev = everything before."""
    cut = (now if now is not None else df.date.max()) - pd.DateOffset(months=months)
    dev = df[df.date < cut]
    late = df[(df.date >= cut) & ~df.user.isin(set(dev.user))]
    return dev.reset_index(drop=True), late.reset_index(drop=True), cut


def make_splits(d, n_train=None, n_test=None, seed=42, test_frac=.2):
    """Five ways to cut one table into train/test (positional indices), cut to equal sizes so the comparison is fair.
    random, user (test users never seen), product (test products never seen), time (test = latest reviews), strict (latest reviews AND new users)."""
    r = np.random.default_rng(seed); n = len(d); idx = np.arange(n)
    def by_group(col):
        g = d[col].unique(); te_g = set(r.choice(g, int(len(g) * test_frac), replace=False)); m = d[col].isin(te_g).to_numpy()
        return idx[~m], idx[m]
    perm = r.permutation(n); k = int(n * (1 - test_frac))
    order = np.argsort(d.time.to_numpy(), kind="stable"); kt = int(n * (1 - test_frac))
    tr_t, te_t = order[:kt], order[kt:]
    seen = set(d.user.iloc[tr_t]); strict_te = te_t[~d.user.iloc[te_t].isin(seen).to_numpy()]
    sp = {"random": (perm[:k], perm[k:]), "user": by_group("user"), "product": by_group("item"), "time": (tr_t, te_t), "strict": (tr_t, strict_te)}
    sp = {k_: v for k_, v in sp.items() if len(v[0]) and len(v[1])}
    n_train = n_train or min(len(a) for a, _ in sp.values()); n_test = n_test or min(len(b) for _, b in sp.values())
    out = {}
    for k_, (a, b) in list(sp.items()):
        if len(b) == 0 or len(a) == 0: print(f"split '{k_}' is empty on this table, skipped"); continue
        a = np.sort(r.choice(a, min(n_train, len(a)), replace=False)); b = np.sort(r.choice(b, min(n_test, len(b)), replace=False)); out[k_] = (a, b)
    return out


TUNE_N = int(os.environ.get("AMAZON_TUNE_N", "24000"))     # rows used for model tuning (3-fold, grouped by user)


def tables(raw):
    """Every table the notebooks need, built the same way in notebooks 01-03. The exam tables exist here but notebook 02 never touches them."""
    now = raw.date.max()
    d, log = clean(pool(raw), now=now)
    dev, exam, cut = dev_exam(d, now=now)
    s_dev, s_exam = sentiment(dev), sentiment(exam)
    tune = pool(s_dev, min(1.0, TUNE_N / max(len(s_dev), 1))).reset_index(drop=True)
    hv, _ = clean(raw[raw.h_den >= MIN_VOTES], now=now); hv = hv[hv.helpful_share.notna()]
    # Task B: recent reviews have had little time to collect 5 votes, so its exam is a fifth of the USERS (all years), in place of the last 12 months
    ex_users = pd.util.hash_pandas_object(hv.user, index=False).to_numpy() % 5 == 0
    hv_dev, hv_exam = hv[~ex_users], hv[ex_users]
    return SimpleNamespace(now=now, d=d, log=log, dev=dev, exam=exam, cut=cut, s_dev=s_dev, s_exam=s_exam, tune=tune, hv_dev=hv_dev.reset_index(drop=True), hv_exam=hv_exam.reset_index(drop=True))
