"""Get the Criteo uplift data without ever holding it all in memory.

  python get_data.py              Kaggle / big machine: download the 297 MB csv.gz from Hugging Face, stream it in chunks,
                                  keep a FIXED random ~1.5M rows (seeded) -> data/sample.parquet, and count the whole file
                                  (rows, treated share, visit and conversion rates per arm) -> data/full_counts.json
  python get_data.py --synthetic  Mac smoke test: 30,000 made-up rows with the same columns and a planted effect
                                  -> data/synthetic.parquet (never used for any claim, only to check the code runs)

Size of the kept sample: CRITEO_KEEP (default 1500000).
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
DATA = Path(__file__).resolve().parent / "data"
GZ, SAMPLE, SYN, COUNTS = DATA / "criteo.csv.gz", DATA / "sample.parquet", DATA / "synthetic.parquet", DATA / "full_counts.json"
EXPECT = 13_979_592           # row count in the dataset card; only used to pick the keep probability and a loose check
FEATS = [f"f{i}" for i in range(12)]
KEEP_SEED = 20261224          # fixed: the same rows are kept on every run


def download():
    DATA.mkdir(exist_ok=True)
    if not GZ.exists():
        # curl uses the system certificate store (python's ssl fails on some Macs)
        subprocess.run(["curl", "-sSL", "--max-time", "1800", "-o", str(GZ), URL], check=True)
    print("csv.gz", GZ.stat().st_size // 1_000_000, "MB")


def sample(keep=int(os.environ.get("CRITEO_KEEP", 1_500_000))):
    rng = np.random.default_rng(KEEP_SEED); p = keep / EXPECT
    kept, seen = [], 0
    tot = {a: dict(rows=0, visit=0, conversion=0, exposure=0) for a in (0, 1)}
    for ch in pd.read_csv(GZ, chunksize=1_000_000):
        seen += len(ch)
        for a in (0, 1):
            m = ch[ch.treatment == a]
            tot[a]["rows"] += len(m)
            for c in ("visit", "conversion", "exposure"):
                tot[a][c] += int(m[c].sum())
        kept.append(ch[rng.random(len(ch)) < p])
        print(f"read {seen:,} rows", flush=True)
    df = pd.concat(kept, ignore_index=True)
    df[FEATS] = df[FEATS].astype("float32")
    for c in ("treatment", "conversion", "visit", "exposure"):
        df[c] = df[c].astype("int8")
    assert seen > .5 * EXPECT, f"only {seen} rows read"
    df.to_parquet(SAMPLE)
    COUNTS.write_text(json.dumps({"rows_in_file": seen, "rows_kept": len(df), "keep_seed": KEEP_SEED, "by_arm": tot}, indent=1))
    print(f"file has {seen:,} rows; kept {len(df):,} -> {SAMPLE.name}")


def synthetic(n=30_000):
    """Same columns as the real file. Planted truth: treatment lifts visits for people with high f2 and f5, and hurts
    people with high f7. Treatment share 85%."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(n, 12)) @ (np.eye(12) + .15 * rng.normal(size=(12, 12)))
    t = (rng.random(n) < .85).astype(int)
    sig = lambda a: 1 / (1 + np.exp(-a))
    base = -2.2 + .4 * z[:, 0] + .3 * z[:, 3]
    lift = .55 * (z[:, 2] > 0) + .25 * z[:, 5] - .7 * (z[:, 7] > 1)
    visit = (rng.random(n) < sig(base + t * lift)).astype(int)
    conv = (visit * (rng.random(n) < sig(-1.8 + .3 * z[:, 1] + .4 * t))).astype(int)
    expo = t * (rng.random(n) < .3)
    df = pd.DataFrame(z * [3, 1, 2, 1.5, 1, 2, .5, 2, 1, 1, 4, 1] + [12, 10, 8, 4, 10, 4, -4, 5, 4, 4, 5, 3], columns=FEATS).astype("float32")
    for c, v in (("treatment", t), ("conversion", conv), ("visit", visit), ("exposure", expo)):
        df[c] = v.astype("int8")
    DATA.mkdir(exist_ok=True); df.to_parquet(SYN)
    print("synthetic rows:", len(df), "->", SYN.name)


if __name__ == "__main__":
    if "--synthetic" in sys.argv:
        synthetic()
    else:
        if not SAMPLE.exists():
            download(); sample()
        print("sample ready:", len(pd.read_parquet(SAMPLE, columns=["visit"])), "rows")
