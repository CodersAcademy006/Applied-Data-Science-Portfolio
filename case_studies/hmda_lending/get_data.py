"""Download the Washington 2016 HMDA file with the Kaggle CLI and keep a slim copy in data/."""
import pathlib, subprocess, sys, zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
import hmda

SLUG = "miker400/washington-state-home-mortgage-hdma2016"
data = HERE / "data"
data.mkdir(exist_ok=True)
if not (data / "slim.pkl.gz").exists():
    zips = list(data.glob("*.zip"))
    if not zips:
        subprocess.run(["kaggle", "datasets", "download", SLUG, "-p", str(data)], check=True, timeout=600)
        zips = list(data.glob("*.zip"))
    zipfile.ZipFile(zips[0]).extract("Washington_State_HDMA-2016.csv", data)
    hmda.build_slim(data / "Washington_State_HDMA-2016.csv", data / "slim.pkl.gz")
print("data ready")
