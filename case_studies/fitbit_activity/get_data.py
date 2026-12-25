"""Download the Crowd-sourced Fitbit datasets (Zenodo record 53894, licence CC-BY-4.0, two zip files, about 46 MB)
and turn them into three small tables in data/:
  daily.parquet    one row per person and day (steps from the minute table, sleep, heart rate, the tracker's own daily summary)
  hourly.parquet   steps per person, day and hour (24 columns)
  file_facts.json  counts and examples that notebook 00 prints, so it does not need the big raw files again

Needs internet once. If Python complains about certificates on a Mac, point SSL_CERT_FILE at /etc/ssl/cert.pem.
Reads straight from the zip files, nothing is unpacked, so the disk use stays small."""
import json, os, sys, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"
BASE = "https://zenodo.org/api/records/53894/files/"
PARTS = {"part1.zip": "mturkfitbit_export_3.12.16-4.11.16.zip", "part2.zip": "mturkfitbit_export_4.12.16-5.12.16.zip"}
T12 = "%m/%d/%Y %I:%M:%S %p"


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for local, remote in PARTS.items():
        p = RAW / local
        if not p.exists():
            urllib.request.urlretrieve(BASE + remote + "/content", p)


def rd(key, **kw):
    out = []
    for local in PARTS:
        z = zipfile.ZipFile(RAW / local)
        name = [n for n in z.namelist() if n.endswith("/" + key)]
        if name:
            d = pd.read_csv(z.open(name[0]), **kw); d["part"] = local[:5]; out.append(d)
    return pd.concat(out, ignore_index=True)


def main():
    DATA.mkdir(exist_ok=True)
    fetch()
    facts = {}
    # minute steps: the only table that covers all 35 people for the whole 62 days
    m = rd("minuteStepsNarrow_merged.csv")
    facts["minute_rows_raw"] = len(m)
    m["t"] = pd.to_datetime(m.ActivityMinute, format=T12)
    facts["minute_rows_duplicated_across_parts"] = int(m.duplicated(["Id", "t"]).sum())
    facts["minute_example"] = m.head(3)[["Id", "ActivityMinute", "Steps"]].astype(str).values.tolist()
    m = m.drop_duplicates(["Id", "t"])
    m["date"] = m.t.dt.floor("D"); m["hour"] = m.t.dt.hour
    daily = m.groupby(["Id", "date"]).agg(steps=("Steps", "sum"), n_minutes=("Steps", "size"), moving_minutes=("Steps", lambda s: int((s > 0).sum())),
                                          peak_minute=("Steps", "max")).reset_index()
    hourly = m.pivot_table(index=["Id", "date"], columns="hour", values="Steps", aggfunc="sum").add_prefix("h").reset_index()
    del m
    # tracker daily summary (calories, intensity minutes); covers fewer days than the minute table
    da = rd("dailyActivity_merged.csv")
    da["date"] = pd.to_datetime(da.ActivityDate, format="%m/%d/%Y")
    da = da.drop_duplicates(["Id", "date"])[["Id", "date", "TotalSteps", "Calories", "VeryActiveMinutes", "FairlyActiveMinutes", "LightlyActiveMinutes", "SedentaryMinutes"]]
    facts["daily_summary_rows"] = len(da)
    daily = daily.merge(da, on=["Id", "date"], how="left")
    # sleep: minute table, one night is one logId, credited to the day it ends on
    s = rd("minuteSleep_merged.csv")
    s["t"] = pd.to_datetime(s.date, format=T12)
    s = s.drop_duplicates(["Id", "t", "logId"])
    facts["sleep_rows"] = len(s)
    log = s.groupby(["Id", "logId"]).agg(start=("t", "min"), end=("t", "max"), asleep=("value", lambda v: int((v == 1).sum())), minutes=("value", "size")).reset_index()
    log["date"] = log.end.dt.floor("D")
    sl = log.groupby(["Id", "date"]).agg(sleep_asleep=("asleep", "sum"), sleep_in_bed=("minutes", "sum"), sleep_logs=("logId", "size"),
                                         sleep_start_hour=("start", lambda t: float((t.dt.hour + t.dt.minute / 60).iloc[0]))).reset_index()
    daily = daily.merge(sl, on=["Id", "date"], how="left")
    del s
    # heart rate: seconds table, only some people wore it with heart rate on
    hr = rd("heartrate_seconds_merged.csv", usecols=["Id", "Time", "Value"])
    facts["heartrate_rows"] = len(hr)
    hr["date"] = pd.to_datetime(hr.Time, format=T12).dt.floor("D")
    hr = hr.drop_duplicates(["Id", "Time"])
    h = hr.groupby(["Id", "date"]).Value.agg(hr_mean="mean", hr_p5=lambda v: v.quantile(.05), hr_seconds="size").reset_index()
    daily = daily.merge(h, on=["Id", "date"], how="left")
    facts["people_with_heartrate"] = int(h.Id.nunique())
    daily = daily.sort_values(["Id", "date"]).reset_index(drop=True)
    daily.to_parquet(DATA / "daily.parquet"); hourly.to_parquet(DATA / "hourly.parquet")
    facts.update(people=int(daily.Id.nunique()), person_days=len(daily), first_day=str(daily.date.min().date()), last_day=str(daily.date.max().date()))
    (DATA / "file_facts.json").write_text(json.dumps(facts, indent=1))
    print({k: v for k, v in facts.items() if k != "minute_example"})
    assert daily.Id.nunique() == 35 and len(daily) == 1935 and daily.steps.min() >= 0, "unexpected shape"


if __name__ == "__main__":
    sys.exit(main())
