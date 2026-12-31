"""Pick the stars, download their Kepler long-cadence light curves and the catalogues used later for scoring.

Sources (public, no account needed):
  light curves   MAST public bucket  s3://stpubdata/kepler/public/lightcurves (same files as archive.stsci.edu)
  catalogues     NASA Exoplanet Archive TAP service; Kepler eclipsing binaries (Kirk et al. 2016) from VizieR

data/sample.csv      the stars the search reads: id and stellar properties, nothing about planets
data/sealed/         which group each star is in, and every catalogue; only the scoring code reads these
PH_SAMPLE=1 takes a handful of stars into data_sample/ for a quick code check.
"""
import io, os, re, ssl, sys, time, urllib.parse, urllib.request
import certifi
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from fits import read_table

SMALL = os.environ.get("PH_SAMPLE") == "1"
DATA = HERE / ("data_sample" if SMALL else "data")
SEALED, LC = DATA / "sealed", DATA / "lc"
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
BUCKET = "https://stpubdata.s3.amazonaws.com/"
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/AJ/151/68/catalog&-out.max=unlimited&-out=KIC&-out=Per&-out=Morph"
SEED = 7
CTX = ssl.create_default_context(cafile=certifi.where())  # python.org builds on a Mac ship without root certificates
N_PLANET, N_FALSE, N_EMPTY = (6, 3, 6) if SMALL else (70, 30, 200)


def fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120, context=CTX) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def tap(query):
    return pd.read_csv(io.BytesIO(fetch(TAP + "?" + urllib.parse.urlencode({"query": query, "format": "csv"}))))


def catalogues():
    SEALED.mkdir(parents=True, exist_ok=True)
    q = {"koi": "select kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_time0bk,koi_depth,koi_duration,koi_prad,"
                "koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec from cumulative",
         "tce": "select kepid,tce_plnt_num,tce_period,tce_time0bk,tce_depth,tce_model_snr from q1_q17_dr25_tce",
         "confirmed": "select pl_name,hostname,pl_orbper,pl_rade,ra,dec from pscomppars",
         "toi": "select toi,tid,tfopwg_disp,pl_orbper,ra,dec from toi where ra between 275 and 305 and dec between 35 and 55"}
    for name, sql in q.items():
        path = SEALED / f"{name}.csv"
        if not path.exists():
            tap(sql).to_csv(path, index=False)
    eb = SEALED / "eb.csv"
    if not eb.exists():
        lines = [l for l in fetch(VIZIER).decode().splitlines() if l and not l.startswith("#")]
        t = pd.DataFrame([l.split("\t") for l in lines[3:]], columns=lines[0].split("\t"))
        t = t.apply(pd.to_numeric, errors="coerce").dropna(subset=["KIC", "Per"])
        t.astype({"KIC": int}).to_csv(eb, index=False)


def choose_stars():
    if (DATA / "sample.csv").exists():
        return pd.read_csv(DATA / "sample.csv")
    cols = "kepid,kepmag,teff,logg,radius,mass,ra,dec,nkoi,ntce,dutycycle,dataspan,rrmscdpp06p0"
    s = tap(f"select {cols} from keplerstellar where st_delivname='q1_q17_dr25_stellar' and kepmag<14.5 and radius is not null "
            "and mass is not null and dataspan>1300 and dutycycle>0.75")
    s = s.drop_duplicates("kepid").sort_values("kepid")
    k = pd.read_csv(SEALED / "koi.csv")
    in_range = k.koi_period.between(1, 60)
    confirmed = set(k.kepid[in_range & (k.koi_disposition == "CONFIRMED")])
    not_false = set(k.kepid[k.koi_disposition != "FALSE POSITIVE"])
    false_only = set(k.kepid[in_range & (k.koi_disposition == "FALSE POSITIVE")]) - not_false
    empty = s[~s.kepid.isin(set(k.kepid)) & s.kepmag.between(10, 13.5) & s.logg.between(4.1, 4.7) & s.teff.between(4800, 6200)]
    rng = np.random.default_rng(SEED)
    parts = []
    for group, pool, n in [("planet host", s[s.kepid.isin(confirmed)], N_PLANET),
                           ("false positive only", s[s.kepid.isin(false_only)], N_FALSE),
                           ("nothing listed", empty, N_EMPTY)]:
        pick = pool.iloc[rng.choice(len(pool), n, replace=False)].copy()
        pick["group"] = group
        pick["split"] = np.where(np.arange(n) % 2 == 0, "development", "exam")
        pick["pool_size"] = len(pool)
        parts.append(pick)
    s = pd.concat(parts).sample(frac=1, random_state=SEED)
    s[["kepid", "group", "split", "pool_size", "nkoi", "ntce"]].to_csv(SEALED / "labels.csv", index=False)
    pub = s[["kepid", "kepmag", "teff", "logg", "radius", "mass", "rrmscdpp06p0", "ra", "dec"]].rename(columns={"rrmscdpp06p0": "cdpp6h"})
    pub.to_csv(DATA / "sample.csv", index=False)
    # injection needs stars without a listed signal; this file carries ids only
    s[s.group == "nothing listed"][["kepid", "split"]].to_csv(DATA / "inject_hosts.csv", index=False)
    return pub


def one_star(kepid):
    out = LC / f"{kepid}.npz"
    if out.exists():
        return 0
    k = f"{kepid:09d}"
    listing = fetch(f"{BUCKET}?list-type=2&prefix=kepler/public/lightcurves/{k[:4]}/{k}/").decode()
    keys = sorted(x for x in re.findall(r"<Key>([^<]+)</Key>", listing) if x.endswith("_llc.fits"))
    if SMALL:
        keys = keys[:8]
    cols = ["TIME", "PDCSAP_FLUX", "SAP_FLUX", "MOM_CENTR1", "MOM_CENTR2", "SAP_QUALITY"]
    parts, n_bytes = [], 0
    for i, key in enumerate(keys):
        raw = fetch(BUCKET + key)
        n_bytes += len(raw)
        t = read_table(raw, cols)
        t["quarter"] = np.full(len(t["TIME"]), i, np.int16)
        parts.append(t)
    d = {c: np.concatenate([p[c] for p in parts]) for c in cols + ["quarter"]}
    tmp = LC / f"{kepid}.part.npz"
    np.savez_compressed(tmp, **d, n_bytes=n_bytes)
    tmp.rename(out)  # a killed run never leaves half a file behind
    return n_bytes


def main():
    LC.mkdir(parents=True, exist_ok=True)
    catalogues()
    stars = choose_stars()
    t = time.time()
    with ThreadPoolExecutor(24) as ex:
        got = 0
        for i, n in enumerate(ex.map(one_star, stars.kepid), 1):
            got += n
            if i % 25 == 0 or i == len(stars):
                print(f"{i}/{len(stars)} stars, {got/1e9:.2f} GB this run, {time.time()-t:.0f} s", flush=True)
            if got > 4.5e9:
                raise SystemExit("download cap reached")


if __name__ == "__main__":
    main()
