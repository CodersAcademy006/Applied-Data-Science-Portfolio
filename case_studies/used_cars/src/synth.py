"""A fake listings table with the same columns and the same kinds of junk as the real Craigslist file.
Used only to test the code on a small machine. Numbers from it mean nothing."""
import numpy as np
import pandas as pd

MAKES = {"ford": 0.0, "chevrolet": -0.05, "toyota": 0.15, "honda": 0.1, "nissan": -0.1, "bmw": 0.3, "jeep": 0.1, "ram": 0.2, "gmc": 0.15, "tesla": 0.5}
MODELS = {m: [f"{m} m{i}" for i in range(12)] for m in MAKES}
STATES = ["ca", "tx", "fl", "ny", "wa", "oh", "mi", "co"]
REGIONS = {s: [f"{s} region {i}" for i in range(6)] for s in STATES}
CATS = dict(condition=["new", "like new", "excellent", "good", "fair", "salvage"], cylinders=["4 cylinders", "6 cylinders", "8 cylinders", "other"],
            fuel=["gas", "diesel", "hybrid", "electric", "other"], title_status=["clean", "clean", "clean", "rebuilt", "salvage", "lien", "missing"],
            transmission=["automatic", "manual", "other"], drive=["fwd", "rwd", "4wd"], size=["compact", "mid-size", "full-size"],
            type=["sedan", "SUV", "truck", "pickup", "coupe", "hatchback", "wagon", "van"], paint_color=["white", "black", "silver", "blue", "red", "grey"])


def make(n=12000, seed=0):
    r = np.random.default_rng(seed)
    mk = r.choice(list(MAKES), n)
    st = r.choice(STATES, n)
    year = np.clip(2021 - r.gamma(2.2, 4.0, n).astype(int), 1960, 2022)
    age = 2021 - year
    odo = np.clip(age * 12000 * r.lognormal(0, .35, n) + r.normal(0, 3000, n), 0, None).round(0)
    logp = 10.4 + np.vectorize(MAKES.get)(mk) - 0.11 * age - 0.000004 * odo + r.normal(0, .25, n)
    price = np.exp(logp).round(0)
    df = pd.DataFrame({"id": np.arange(n), "region": [r.choice(REGIONS[s]) for s in st], "price": price, "year": year.astype(float), "manufacturer": mk,
                       "model": [r.choice(MODELS[m]) for m in mk], "odometer": odo, "state": st, "lat": r.uniform(26, 48, n), "long": r.uniform(-122, -72, n),
                       "VIN": [None] * n, "county": [None] * n})
    for c, v in CATS.items():
        df[c] = r.choice(v, n)
    df["posting_date"] = pd.Timestamp("2021-04-04") + pd.to_timedelta(r.uniform(0, 31, n), unit="D")
    df["desc_len"] = r.integers(20, 3000, n) if hasattr(r, "integers") else 100
    df["has_image"] = r.random(n) > .05
    df["VIN"] = [("1HGCM82633A%06d" % i) if x else None for i, x in enumerate(r.random(n) < .4)]
    # hide values the way real listings do
    for c, p in dict(condition=.4, cylinders=.4, drive=.3, size=.7, type=.2, paint_color=.3, manufacturer=.04, odometer=.01, year=.003).items():
        df.loc[r.random(n) < p, c] = np.nan
    df["title_status"] = df.title_status.where(r.random(n) > .02)
    # junk
    j = r.random(n)
    df.loc[j < .06, "price"] = 0
    df.loc[(j >= .06) & (j < .065), "price"] = 1
    df.loc[(j >= .065) & (j < .068), "price"] = 123456789
    df.loc[(j >= .068) & (j < .07), "price"] = 1234567890
    df.loc[(j >= .07) & (j < .09), "price"] = r.choice([500, 1000, 1500, 2000, 4999], int(((j >= .07) & (j < .09)).sum()))
    df.loc[(j >= .09) & (j < .093), "odometer"] = 10_000_000
    df.loc[(j >= .093) & (j < .096), "odometer"] = 123456
    df.loc[(j >= .096) & (j < .098), "year"] = 1900 + r.integers(0, 30, int(((j >= .096) & (j < .098)).sum()))
    # same car reposted in another region
    rep = df.sample(frac=.08, random_state=1).copy()
    rep["region"] = [r.choice(REGIONS[s]) for s in rep.state]
    rep["id"] += 10_000_000
    df = pd.concat([df, rep], ignore_index=True)
    df["price"] = df.price.astype("float64")
    return df
