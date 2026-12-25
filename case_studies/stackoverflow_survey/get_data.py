"""Download the Stack Overflow Developer Survey public results file (official StackExchange/Survey GitHub archive).
   python get_data.py            full file (about 120 MB) into data/survey_results_public.csv
   python get_data.py --sample   first ~45 MB only, trimmed to complete rows (max 10,000), into data/sample.csv (Mac smoke test)
Uses curl because python urllib has SSL trouble on the Mac. No raw data is ever committed (data/ is gitignored)."""
import csv, io, subprocess, sys
from pathlib import Path

D = Path(__file__).resolve().parent / "data"; D.mkdir(exist_ok=True)
URLS = ["https://media.githubusercontent.com/media/StackExchange/Survey/refs/heads/main/packages/archive/2026/survey_results_public.csv",
        "https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2026/survey_results_public.csv"]
FULL, SAMPLE = D / "survey_results_public.csv", D / "sample.csv"
EXPECT_MB = 120   # only a loose guide: we assert at least half of this, never an exact size


def curl(url, out, byte_range=None):
    cmd = ["curl", "-sSL", "--fail", "--retry", "3", "--max-time", "1500", "-o", str(out), url]
    if byte_range: cmd[1:1] = ["-r", byte_range]
    return subprocess.run(cmd).returncode == 0


def fetch(out, byte_range=None):
    for u in URLS:
        if curl(u, out, byte_range): return u
    sys.exit("download failed from every URL")


def trim_to_rows(src, dst, max_rows):
    """Keep only whole CSV rows from a truncated download."""
    text = Path(src).read_text(encoding="utf-8-sig", errors="replace")
    rows, rd = [], csv.reader(io.StringIO(text))
    try:
        for r in rd: rows.append(r)
    except csv.Error:
        pass
    width = len(rows[0]); rows = [r for r in rows if len(r) == width][: max_rows + 1]
    with open(dst, "w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)
    return len(rows) - 1


if __name__ == "__main__":
    if "--sample" in sys.argv:
        tmp = D / "head.tmp"; fetch(tmp, "0-45000000"); n = trim_to_rows(tmp, SAMPLE, 10000); tmp.unlink()
        print(f"{SAMPLE.name}: {SAMPLE.stat().st_size/1e6:.1f} MB, {n} rows"); assert n >= 1000
    else:
        if not FULL.exists(): print("source:", fetch(FULL))
        mb = FULL.stat().st_size / 1e6
        with open(FULL, encoding="utf-8-sig", errors="replace") as f: rows = sum(1 for _ in csv.reader(f)) - 1
        print(f"{FULL.name}: {mb:.1f} MB, {rows} rows")
        assert mb > EXPECT_MB * 0.5 and rows > 5000, "file looks truncated: delete data/ and re-download"
    print("ok")
