"""Download the raw Mars layers into data/raw/ (git-ignored, about 115 MB) and record size and sha256 of each file.

Public NASA PDS, ASU TES archive, NASA GSFC and USGS services. No account is needed.
The crater table comes from the USGS OGC API in pages of 10,000 rows and is saved as one CSV.
"""
import csv, hashlib, json, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
PDS = "https://pds-geosciences.wustl.edu"
FILES = {
    "megt90n000eb.img": PDS + "/mgs/mgs-m-mola-5-megdr-l3-v1/mgsl_300x/meg016/megt90n000eb.img",
    "gmm3_120_sha.tab": PDS + "/mro/mro-m-rss-5-sdp-v1/mrors_1xxx/data/shadr/gmm3_120_sha.tab",
    "global_albedo_8ppd.img": "http://tes.asu.edu/mineral_map/global_albedo_8ppd.img",
    "ti_nmap2003.bin": "http://tes.asu.edu/mineral_map/ti_nmap2003.bin",
    "am8e8_dbr_360x180.bin": "https://mgs-mager.gsfc.nasa.gov/publications/pnas_102_42_connerney/data/am8e8_dbr_360x180.bin",
}
SIZES = {"megt90n000eb.img": 33177600, "global_albedo_8ppd.img": 16588800,
         "ti_nmap2003.bin": 51847200, "am8e8_dbr_360x180.bin": 259200}
# Two files only come over plain HTTP (the TES server has no valid certificate), so every grid has to match
# the sha256 of the copy this study was run on. That catches any later change to the bytes.
SHA256 = {"megt90n000eb.img": "d18d9b9ab8c5516d02e157dd2cde0f1d0d160c21940e953ba22391269a545e7b",
          "gmm3_120_sha.tab": "eb4913b1afb6682406e6a9dad5be7918a162fa8462473c9a2e7aae258d4c2c9c",
          "global_albedo_8ppd.img": "47ee17fc9aca6aa9fd5d49e383c1acc366d4cb31cab4635bc823bc27a33283c7",
          "ti_nmap2003.bin": "ce28ab69365023cf3d85d8a12d9758f38d61f77c9b0af7580b5fbc186c3e1379",
          "am8e8_dbr_360x180.bin": "1a05c84cf4531b9824a9ea59424cba5eb687454e985c09ce5a580a31ab25dac8"}
CRATERS = "https://astrogeology.usgs.gov/pygeoapi/collections/mars/robbinsv1/items?f=json&limit=10000&offset={}"


CURL = ["curl", "-sSfL", "--speed-limit", "2000", "--speed-time", "30", "--max-time", "600"]
DEADLINE = 1800  # seconds for one file


def fetch(url):
    """curl keeps certificate checks on and uses the system certificate store."""
    return subprocess.run([*CURL, "--retry", "4", "--retry-all-errors", "-o", "-", url], check=True, capture_output=True).stdout


class NoRanges(Exception):
    pass


def fetch_range(url, start, end):
    """One byte range. A dropped connection keeps what arrived and asks only for the rest.

    The server has to answer 206 with the range that was asked for. A 200 would be the start of the file.
    """
    got, stop = b"", time.time() + DEADLINE
    while len(got) < end - start:
        assert time.time() < stop, f"download passed its deadline: {url}"
        first = start + len(got)
        with tempfile.NamedTemporaryFile() as head:
            r = subprocess.run([*CURL, "-D", head.name, "-r", f"{first}-{end - 1}", url], capture_output=True)
            h = Path(head.name).read_text(errors="replace").lower()
        h = h[h.rfind("http/"):] if "http/" in h else ""   # last answer, after any redirect
        code = h.split()[1] if h else ""
        if code == "206" and f"content-range: bytes {first}-" in h:
            got += r.stdout[: end - start - len(got)]
        elif code.startswith("2"):
            raise NoRanges(url)
        if r.returncode:
            time.sleep(3)
    return got


def fetch_parts(url, size, n=16):
    """Some of these servers are slow per connection, so ask for n byte ranges at once."""
    step = size // n + 1
    try:
        with ThreadPoolExecutor(n) as ex:
            return b"".join(ex.map(lambda a: fetch_range(url, a, min(a + step, size)), range(0, size, step)))
    except NoRanges:
        return fetch(url)   # the server ignores ranges: take the whole file in one go


def check(name, data):
    assert hashlib.sha256(data).hexdigest() == SHA256[name], f"{name}: bytes differ from the pinned sha256"


def craters(out):
    rows, total, deadline = [], None, time.time() + 2400
    while total is None or len(rows) < total:
        assert time.time() < deadline, "crater download passed its 40 minute deadline"
        page = json.loads(fetch(CRATERS.format(len(rows))))
        total = page.get("numberMatched", total)
        got = [(f["properties"]["craterid"], f["properties"]["lon_e"], f["properties"]["lat"],
                f["properties"]["diamkm"]) for f in page["features"]]
        if not got:
            break
        rows += got
        print(f"craters {len(rows)} of {total}", flush=True)
    assert len(rows) > 380000 and (total is None or len(rows) == total), "crater table is short"
    tmp = out.with_suffix(".part")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["craterid", "lon_e", "lat", "diamkm"])
        w.writerows(rows)
    tmp.rename(out)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        p = RAW / name
        if not p.exists():
            print("downloading", name, flush=True)
            data = fetch_parts(url, SIZES[name]) if name in SIZES else fetch(url)
            check(name, data)
            tmp = p.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(p)
        check(name, p.read_bytes())
    if not (RAW / "robbins_craters.csv").exists():
        craters(RAW / "robbins_craters.csv")
    man = {}
    for p in sorted(RAW.iterdir()):
        man[p.name] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                       "url": FILES.get(p.name, CRATERS.format(0))}
        print(f"{p.name:28s} {p.stat().st_size/1e6:8.1f} MB  {man[p.name]['sha256'][:12]}")
    (HERE / "reports" / "data_manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    sys.exit(main())
