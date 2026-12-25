"""Load, audit and clean Online Retail II. Every cleaning rule is logged with a row count and revenue."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("RETAIL_SAMPLE") == "1"          # small real-data sample for quick code checks
RAW = DATA / ("sample.parquet" if SMOKE else "online_retail_II.parquet")
CLEAN = DATA / ("clean_sample.parquet" if SMOKE else "clean_sales.parquet")
RETURNS = DATA / ("returns_sample.parquet" if SMOKE else "returns.parquet")
ANON = DATA / ("anon_sample.parquet" if SMOKE else "anon.parquet")
DATA_END = pd.Timestamp("2011-12-09 23:59:59")          # last day in the file (a partial month)
RENAME = {"Invoice": "invoice", "StockCode": "stock", "Description": "desc", "Quantity": "qty",
          "InvoiceDate": "date", "Price": "price", "Customer ID": "cust", "Country": "country"}


def load_raw(path=RAW):
    df = pd.read_parquet(path).rename(columns=RENAME)
    df["revenue"] = df.qty * df.price
    return df


def is_product(stock):
    """Real products have a 5-digit code, optionally followed by letters (85123A). Everything else is a service or admin code."""
    return stock.str.match(r"^\d{5}")


def audit(df):
    """Counts of every data-quality issue we check for."""
    cancel = df.invoice.str.startswith("C")
    return {
        "rows": len(df),
        "cancellation lines (invoice starts with C)": int(cancel.sum()),
        "non-product stock codes": int((~is_product(df.stock)).sum()),
        "no Customer ID": int(df.cust.isna().sum()),
        "price zero": int((df.price == 0).sum()),
        "price negative": int((df.price < 0).sum()),
        "negative quantity, not a cancellation": int(((df.qty < 0) & ~cancel).sum()),
        "exact duplicate lines": int(df.drop(columns="sheet").duplicated().sum()),
        "quantity above 5,000 in one line": int((df.qty > 5000).sum()),
    }


def clean(df):
    """Returns (sales, returns, anon, log).
    sales   = real product purchases by known customers (positive quantity, price > 0)
    returns = cancellation lines of known customers for real products (kept for return rates)
    anon    = purchases with no Customer ID (kept only to say how much revenue they carry)
    log     = list of (rule, rows removed, revenue removed) in the order applied
    """
    log, out = [], df.copy()

    def drop(name, mask):
        log.append((name, int(mask.sum()), float(out.loc[mask, "revenue"].sum())))
        return out[~mask]

    # 1. the two sheets overlap on 2010-12-01 .. 2010-12-09: keep the 2009-2010 sheet's copy of any invoice found in both
    s1, s2 = sorted(out.sheet.unique())[:2] if out.sheet.nunique() > 1 else (None, None)
    if s1:
        both = set(out.loc[out.sheet == s1, "invoice"]) & set(out.loc[out.sheet == s2, "invoice"])
        out = drop("invoice present in both sheets (second copy)", out.invoice.isin(both) & (out.sheet == s2))
    out = drop("exact duplicate lines inside a sheet", out.drop(columns="sheet").duplicated())
    cancel = out.invoice.str.startswith("C")
    out = drop("non-product stock codes (POST, D, M, BANK CHARGES, ...)", ~is_product(out.stock))
    cancel = out.invoice.str.startswith("C")
    ret = out[cancel & out.cust.notna()].copy()
    out = drop("cancellations (invoice starts with C)", cancel)
    out = drop("price zero or negative", out.price <= 0)
    out = drop("negative quantity without a C (damage, adjustments)", out.qty <= 0)
    anon = out[out.cust.isna()].copy()
    out = drop("no Customer ID", out.cust.isna())
    out["cust"] = out.cust.astype(int)
    ret["cust"] = ret.cust.astype(int)
    return out.reset_index(drop=True), ret.reset_index(drop=True), anon.reset_index(drop=True), log


def load_clean():
    """Cached cleaned tables (built by notebook 01)."""
    return pd.read_parquet(CLEAN), pd.read_parquet(RETURNS), pd.read_parquet(ANON)
