"""RFM table, cohorts, CLV and the repeat-purchase feature builder. Features at a cutoff use only rows dated before it."""
import numpy as np
import pandas as pd

HORIZON = 90
DEV_CUTOFFS = list(pd.date_range("2010-03-09", "2011-06-09", freq="MS") + pd.Timedelta(days=8))   # the 9th of each month
EXAM_CUTOFF = pd.Timestamp("2011-09-09")   # label window ends 2011-12-08, inside the data
FEATS = ["recency", "frequency", "monetary", "aov", "lines", "products", "tenure", "gap_mean", "since_gap",
         "orders_30", "orders_90", "orders_180", "rev_90", "return_lines", "is_uk", "qty_per_line"]


def invoices(sales):
    """One row per invoice."""
    g = sales.groupby(["cust", "invoice"], as_index=False).agg(
        date=("date", "min"), revenue=("revenue", "sum"), lines=("stock", "size"), qty=("qty", "sum"),
        country=("country", "first"))
    return g


def rfm(sales, snapshot):
    """Recency (days since last order), frequency (number of orders), monetary (total spend) per customer."""
    inv = invoices(sales[sales.date < snapshot])
    g = inv.groupby("cust").agg(last=("date", "max"), first=("date", "min"), frequency=("invoice", "nunique"),
                                monetary=("revenue", "sum"))
    g["recency"] = (snapshot - g["last"]).dt.days
    g["tenure"] = (snapshot - g["first"]).dt.days
    g["aov"] = g.monetary / g.frequency
    return g


def build(sales, returns, cutoff, horizon=HORIZON):
    """Features from before `cutoff`, label from the `horizon` days after. Rows: customers with at least one order before the cutoff."""
    past = sales[sales.date < cutoff]
    inv = invoices(past)
    g = rfm(past, cutoff)
    g["lines"] = past.groupby("cust").size()
    g["products"] = past.groupby("cust").stock.nunique()
    g["qty_per_line"] = past.groupby("cust").qty.mean()
    dd = inv.sort_values(["cust", "date"]).groupby("cust").date.diff().dt.days
    g["gap_mean"] = dd.groupby(inv.sort_values(["cust", "date"]).cust).mean().reindex(g.index)
    g["since_gap"] = g.recency / (g.gap_mean + 1)                         # overdue ratio: above 1 means later than usual
    age = (cutoff - inv.date).dt.days
    for d in (30, 90, 180):
        g[f"orders_{d}"] = inv[age <= d].groupby("cust").invoice.nunique().reindex(g.index).fillna(0)
    g["rev_90"] = inv[age <= 90].groupby("cust").revenue.sum().reindex(g.index).fillna(0)
    r = returns[returns.date < cutoff]
    g["return_lines"] = r.groupby("cust").size().reindex(g.index).fillna(0)
    ctry = inv.groupby("cust").country.last()
    g["country"] = ctry.reindex(g.index)
    g["is_uk"] = (g.country == "United Kingdom").astype(int)
    fut = sales[(sales.date >= cutoff) & (sales.date < cutoff + pd.Timedelta(days=horizon))]
    nxt = fut.groupby("cust").invoice.nunique()
    g["y"] = g.index.isin(nxt.index).astype(int)
    g["future_orders"] = nxt.reindex(g.index).fillna(0)
    g["future_rev"] = fut.groupby("cust").revenue.sum().reindex(g.index).fillna(0)
    g["cutoff"] = cutoff
    return g.drop(columns=["last", "first"]).reset_index()


def stack(sales, returns, cutoffs):
    return pd.concat([build(sales, returns, c) for c in cutoffs], ignore_index=True)


def cohorts(sales):
    """Customer cohort = month of first order. Returns (customers active, revenue) tables, months since first order across."""
    inv = invoices(sales)
    inv["month"] = inv.date.dt.to_period("M")
    inv["cohort"] = inv.groupby("cust").month.transform("min")
    inv["age"] = (inv.month - inv.cohort).apply(lambda x: x.n)
    act = inv.groupby(["cohort", "age"]).cust.nunique().unstack()
    rev = inv.groupby(["cohort", "age"]).revenue.sum().unstack()
    return act, rev
