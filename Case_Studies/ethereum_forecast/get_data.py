"""Copy the daily Ethereum file that already ships with this repo into data/ and write a few facts about it.
The file is a CoinMarketCap daily export (about 0.5 MB). Its name says April-June 2018 but the rows run 2018-04-08 to 2024-08-29.
  python get_data.py"""
import json, shutil
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "Featured Projects" / "Ethereum_LSTM_Forecasting" / "data" / "Ethereum_4_7_2018-6_6_2018_historical_data_coinmarketcap.csv"
DST = HERE / "data" / "eth_daily.csv"

if __name__ == "__main__":
    DST.parent.mkdir(exist_ok=True)
    shutil.copyfile(SRC, DST)
    raw = pd.read_csv(DST)
    day = pd.to_datetime(raw.timeOpen, utc=True).dt.tz_localize(None).dt.normalize()
    facts = {"rows": int(len(raw)), "columns": list(raw.columns), "first_day": str(day.min().date()), "last_day": str(day.max().date()),
             "duplicate_days": int(day.duplicated().sum()), "missing_calendar_days": int(len(pd.date_range(day.min(), day.max())) - day.nunique()),
             "null_cells": int(raw.isna().sum().sum()), "file_bytes": DST.stat().st_size, "file_name": SRC.name}
    (HERE / "data" / "file_facts.json").write_text(json.dumps(facts, indent=1))
    print(facts)
