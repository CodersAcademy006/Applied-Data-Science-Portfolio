"""Build the working sample from flights.csv (5.8M rows, 560 MB: run this on Kaggle; a small machine cannot hold it).

  python get_data.py              real file: looks in /kaggle/input, data/raw/ or $FLIGHTS_RAW
  python get_data.py --synthetic  small made-up frame for smoke runs (then set FLIGHTS_SAMPLE=1)

Order of work: read all rows -> repair numeric airport codes -> clocks -> aircraft chain and airport state (on ALL rows, so a
flight's previous leg is never lost to sampling) -> sample: every departure from ATL, ORD, DFW (weight 1) plus a random 5% of the
rest (weight 20) -> save parquet and a few facts about the full file."""
import glob, json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import data as D


def find_raw():
    for pat in (os.environ.get("FLIGHTS_RAW", ""), "/kaggle/input/*/flights.csv", "/kaggle/input/*/*/flights.csv", str(D.DATA / "raw" / "flights.csv")):
        hit = glob.glob(pat) if pat else []
        if hit:
            return Path(hit[0])
    raw = D.DATA / "raw"   # not on disk: fetch it with the official Kaggle CLI (needs your API token)
    subprocess.run(["kaggle", "datasets", "download", "usdot/flight-delays", "-p", str(raw), "--unzip"], check=True)
    return raw / "flights.csv"


def main(synthetic):
    D.DATA.mkdir(exist_ok=True); t = time.time()
    if synthetic:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
        import synth
        raw = D.standardise(synth.make_raw()); al, ap = synth.tables()
    else:
        src = find_raw(); print("reading", src, flush=True)
        raw = D.read_raw(src, nrows=int(os.environ["FLIGHTS_NROWS"]) if os.environ.get("FLIGHTS_NROWS") else None)
        al, ap = pd.read_csv(src.parent / "airlines.csv"), pd.read_csv(src.parent / "airports.csv")
    print("raw rows", len(raw), f"{time.time()-t:.0f}s", flush=True)
    df, junk = D.recover_codes(raw)
    print("airport numbers recovered:", int(junk.accepted.sum()), "of", len(junk), f"{time.time()-t:.0f}s", flush=True)
    junk["numeric_cells_before"] = junk.attrs.get("numeric_cells_before", 0)
    df["origin_raw"] = raw.ORIGIN_AIRPORT.astype(str).astype("category"); df["dest_raw"] = raw.DESTINATION_AIRPORT.astype(str).astype("category")
    df = D.add_clock(df); df = D.add_cascade(df); df = D.add_airport_state(df)
    print("features built", f"{time.time()-t:.0f}s", flush=True)
    pop = D.population_facts(df)
    smp = D.to_sample(df)
    smp.to_parquet(D.SAMPLE); junk.to_parquet(D.JUNK); al.to_parquet(D.AIRLINES_F); ap.to_parquet(D.AIRPORTS_F)
    pop["sample_rows"] = int(len(smp)); pop["hub_rows"] = int((smp.w == 1).sum()); pop["rate"] = D.RATE
    D.POP.write_text(json.dumps(pop, indent=1))
    print(f"saved {len(smp):,} rows ({len(smp)/len(df):.1%} of the file) to {D.SAMPLE.name}", f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main("--synthetic" in sys.argv)
