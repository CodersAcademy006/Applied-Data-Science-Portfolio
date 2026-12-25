"""Download Penn World Table 11.0 (Groningen Growth and Development Centre, licence CC BY 4.0, doi 10.34894/FABVLR)
into data/pwt110.xlsx, turn the Data sheet into data/pwt.parquet and check its shape.
The Excel file is about 5.8 MB. Needs internet once. Run from anywhere."""
import sys, urllib.request, ssl
from pathlib import Path
DATA = Path(__file__).resolve().parent / "data"
XLSX, OUT = DATA / "pwt110.xlsx", DATA / "pwt.parquet"
URL = "https://dataverse.nl/api/access/datafile/554105"   # main PWT 11.0 Excel file listed on the PWT 11.0 page


def main():
    DATA.mkdir(exist_ok=True)
    if not OUT.exists():
        if not XLSX.exists():
            ctx = ssl.create_default_context(cafile="/etc/ssl/cert.pem")   # Mac system certificates
            with urllib.request.urlopen(URL, context=ctx, timeout=120) as r:
                XLSX.write_bytes(r.read())
        import pandas as pd
        pd.read_excel(XLSX, sheet_name="Data").to_parquet(OUT)
    import pandas as pd
    df = pd.read_parquet(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size/1e6:.1f} MB, {len(df)} rows, {df.shape[1]} columns, {df.countrycode.nunique()} countries, years {df.year.min()}-{df.year.max()}")
    assert len(df) == 13690 and df.countrycode.nunique() == 185 and df.shape[1] == 51, "unexpected shape"


if __name__ == "__main__":
    sys.exit(main())
