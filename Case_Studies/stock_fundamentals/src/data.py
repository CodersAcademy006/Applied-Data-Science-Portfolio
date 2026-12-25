"""Load the filings file, clean it, build accounting ratios and the next-filing label.
One row = one filing (a quarterly or annual report) of one company. The label of a row is read from the NEXT filing of the same company."""
import os, pathlib
import numpy as np, pandas as pd

SMOKE = bool(os.environ.get("SF_SAMPLE"))
PROJ = pathlib.Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw.parquet"
EXAM_START = pd.Timestamp("2019-01-01")   # filings on or after this day form the sealed exam
SEED = 7
RATIOS = ["log_assets", "roa", "eps", "eq_ratio", "lev", "ca_ratio", "ap_ratio", "rev_assets", "net_margin", "gross_margin",
          "opex_rev", "cash_ratio", "dep_ratio", "log_shares", "div_flag", "n_missing", "stale_share"]
HISTORY = ["lag_roa", "roa_chg", "pos_last4", "loss_streak", "lag_ni_pos", "days_since_prev"]
FEATS = RATIOS + ["ni_pos", "month"] + HISTORY
STALE_COLS = ["assetscurrent", "liabilities", "stockholdersequity", "liabilitiesandstockholdersequity", "accountspayablecurrent", "commonstockvalue"]
CAP = 10.0   # ratios are clipped to +-10 so one broken denominator cannot make an infinite value


def load_raw():
    d = pd.read_parquet(RAW)
    d["fd"] = pd.to_datetime(d.filing_date)
    if SMOKE:
        keep = pd.Series(d.stock.unique()).sample(600, random_state=0)
        d = d[d.stock.isin(keep)].reset_index(drop=True)
    return d


def clean(raw):
    """Drops the empty column, repeated rows and conflicting same-day rows, then sorts oldest first inside each company.
    Returns the cleaned frame plus a dict of counts for the audit."""
    n = {"raw rows": len(raw)}
    d = raw.drop(columns=["operatingcycle"]).copy()
    d["file_order"] = np.arange(len(d))
    cols = [c for c in d.columns if c not in ("Unnamed:_0", "file_order")]
    d = d.drop_duplicates(cols); n["exact repeated rows dropped"] = n["raw rows"] - len(d)
    d["filled"] = d.drop(columns=["stock", "filing_date", "fd", "file_order", "Unnamed:_0"]).notna().sum(axis=1)
    before = len(d)
    d = d.sort_values(["stock", "fd", "filled"]).drop_duplicates(["stock", "fd"], keep="last")
    n["same-day conflicting rows dropped"] = before - len(d)
    d = d.sort_values(["stock", "fd"]).reset_index(drop=True)
    return d, n


def safe_div(a, b):
    return (a / b.where(b.abs() > 0)).clip(-CAP, CAP)


def build(d):
    """Ratios from the current filing, history features from earlier filings only, and the label from the next filing."""
    d = d.copy()
    A = d.liabilitiesandstockholdersequity
    d["assets_ok"] = A > 0
    Aok = A.where(A > 0)
    num = [c for c in d.columns if d[c].dtype.kind == "f"]
    d["n_missing"] = d[[c for c in num if c not in ("filled",)]].isna().sum(axis=1)
    d["log_assets"] = np.log10(Aok)
    d["roa"] = safe_div(d.netincomeloss, Aok)
    d["eps"] = d.earningspersharebasic.clip(-CAP, CAP)
    d["eq_ratio"] = safe_div(d.stockholdersequity, Aok)
    d["lev"] = safe_div(d.liabilities, Aok)
    d["ca_ratio"] = safe_div(d.assetscurrent, Aok)
    d["ap_ratio"] = safe_div(d.accountspayablecurrent, Aok)
    d["rev_assets"] = safe_div(d.revenues, Aok)
    d["net_margin"] = safe_div(d.netincomeloss, d.revenues)
    d["gross_margin"] = safe_div(d.grossprofit, d.revenues)
    d["opex_rev"] = safe_div(d.operatingexpenses, d.revenues)
    d["cash_ratio"] = safe_div(d.cash, Aok)
    d["dep_ratio"] = safe_div(d.depreciation, Aok)
    d["log_shares"] = np.log10(d.commonstocksharesissued.where(d.commonstocksharesissued > 0))
    d["div_flag"] = d.dividends.notna().astype(float)
    d["month"] = d.fd.dt.month
    d["ni_pos"] = np.where(d.netincomeloss.isna(), np.nan, (d.netincomeloss > 0).astype(float))
    g = d.groupby("stock", sort=False)
    same = pd.concat([((d[c] == g[c].shift(1)) & d[c].notna()).astype(float).where(d[c].notna()) for c in STALE_COLS], axis=1)
    d["stale_share"] = same.mean(axis=1)
    # history: oldest-first order, so shift(1) really is the earlier filing
    d["lag_roa"] = g.roa.shift(1)
    d["roa_chg"] = d.roa - d.lag_roa
    d["lag_ni_pos"] = g.ni_pos.shift(1)
    d["pos_last4"] = g.ni_pos.transform(lambda s: s.rolling(4, min_periods=1).mean())
    loss = (d.ni_pos == 0).astype(int)
    grp = (loss == 0).groupby(d.stock).cumsum()
    d["loss_streak"] = loss.groupby([d.stock, grp]).cumsum()
    d["days_since_prev"] = (d.fd - g.fd.shift(1)).dt.days
    # label from the next filing of the same company
    d["next_fd"] = g.fd.shift(-1)
    d["gap_next"] = (d.next_fd - d.fd).dt.days
    d["next_ni"] = g.netincomeloss.shift(-1)
    d["next_roa"] = g.roa.shift(-1)
    ok = d.gap_next.between(20, 200) & d.next_ni.notna() & d.ni_pos.notna() & d.assets_ok
    d["y"] = np.where(ok, (d.next_ni > 0).astype(float), np.nan)
    return d


def load():
    clean_d, counts = clean(load_raw())
    return build(clean_d), counts


def split(d, start=EXAM_START):
    """Labelled rows -> development rows and sealed exam rows.
    Exam: filings on or after `start`. Development: filings whose NEXT filing (the day their label becomes known) is before `start`.
    The few rows in between (label known only after the exam begins) go in neither part: that is the purge."""
    L = d[d.y.notna()]
    exam = L[L.fd >= start]
    dev = L[(L.fd < start) & (L.next_fd < start)]
    purged = L[(L.fd < start) & (L.next_fd >= start)]
    return dev.reset_index(drop=True), exam.reset_index(drop=True), purged.reset_index(drop=True)
