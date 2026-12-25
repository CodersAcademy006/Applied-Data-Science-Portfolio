"""Fetch the US pollution table (OpenML data id 43586, licence ODbL) and build the small tables the notebooks use.

  data/us_pollution.pq   the file as published (26 MB, 1,746,661 rows)
  data/site_day.parquet  one row per monitor site and day (the raw file repeats each day about 4 times)
  data/site_month.parquet  one row per site, pollutant and month

Needs internet once. On a Mac, if Python complains about certificates, set SSL_CERT_FILE=/etc/ssl/cert.pem.
"""
import urllib.request
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parent / "data"; D.mkdir(exist_ok=True)
RAW = D / "us_pollution.pq"
URL = "https://data.openml.org/datasets/0004/43586/dataset_43586.pq"
if not RAW.exists() or RAW.stat().st_size < 20_000_000:
    urllib.request.urlretrieve(URL, RAW)
cols = ["State_Code", "County_Code", "Site_Num", "State", "County", "City", "Date_Local", "NO2_Mean", "O3_Mean", "SO2_Mean", "CO_Mean"]
r = pd.read_parquet(RAW, columns=cols)
r["site"] = r.State_Code.astype(str).str.zfill(2) + "-" + r.County_Code.astype(str).str.zfill(3) + "-" + r.Site_Num.astype(str).str.zfill(4)
r["city"] = r.City.where(r.City != "Not in a city", r.County + " county (no city)") + ", " + r.State
r["day"] = pd.to_datetime(r.Date_Local)
pols = ["NO2", "O3", "SO2", "CO"]
# the file repeats a monitor-day once for every combination of the four gases' instruments: average the repeats
sd = r.groupby(["site", "day"], sort=False)[[p + "_Mean" for p in pols]].mean().rename(columns=lambda c: c[:-5]).reset_index()
meta = r.drop_duplicates("site")[["site", "city", "State", "County"]]
sd.to_parquet(D / "site_day.parquet")
sd["month"] = sd.day.dt.to_period("M").dt.to_timestamp()
long = sd.melt(["site", "day", "month"], pols, "pol", "v").dropna(subset=["v"])
sm = long.groupby(["site", "pol", "month"]).v.agg(["mean", "count"]).rename(columns={"mean": "v", "count": "days"}).reset_index()
sm = sm.merge(meta, on="site")
sm.to_parquet(D / "site_month.parquet")
print("raw rows", len(r), "| site-days", len(sd), "| site-pollutant-months", len(sm), "| sites", sm.site.nunique(), "| cities", sm.city.nunique())
