"""Fetch the UCI SMS Spam Collection (CC BY 4.0, 5,574 messages, 0.5 MB) into data/ and check its shape.

On a Kaggle kernel the dataset can be attached as an input; elsewhere the zip is downloaded from the UCI archive.
"""
import io, sys, urllib.request, zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
FILE = DATA / "SMSSpamCollection"
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def main():
    DATA.mkdir(exist_ok=True)
    if not FILE.exists():
        raw = urllib.request.urlopen(URL, timeout=60).read()
        zipfile.ZipFile(io.BytesIO(raw)).extract("SMSSpamCollection", DATA)
    lines = FILE.read_text(encoding="utf-8").splitlines()
    print(f"{FILE.name}: {FILE.stat().st_size/1e6:.2f} MB, {len(lines)} rows")
    assert len(lines) == 5574, "unexpected row count"
    assert all(l.split("\t", 1)[0] in ("ham", "spam") for l in lines), "unexpected label"


if __name__ == "__main__":
    sys.exit(main())
