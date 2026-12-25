"""Build data/full.parquet (all 6.36M rows + past-only account features) and data/sample.parquet (working sample) from the Kaggle csv.
On Kaggle the csv comes from the attached dataset ealaxi/paysim1. Do not run this on a small machine without PAYSIM_SAMPLE=1 (synthetic stand-in)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
from data import build_all, SMOKE
df, s = build_all()
print(("SMOKE (synthetic) " if SMOKE else "") + f"full {len(df):,} rows, {int(df.is_fraud.sum()):,} fraud | sample {len(s):,} rows, {int(s.is_fraud.sum()):,} fraud")
if not SMOKE:
    assert len(df) == 6_362_620 and int(df.is_fraud.sum()) == 8213, "unexpected PaySim file"
print("ok")
