"""Download the Moon grids into data/raw/ (git-ignored, about 19 MB) and record size and sha256 of each file.

NASA PDS Geosciences node and the USGS Astrogeology map store. No account is needed.
"""
import hashlib, json, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
PDS = "https://pds-geosciences.wustl.edu"
MI = "https://planetarymaps.usgs.gov/mosaic/Lunar_MI_mineral_maps/4ppd/Lunar_Kaguya_MIMap_MineralDeconv_"
FILES = [
    PDS + "/lunar/lp-l-grs-5-elem-abundance-v1/lp_9001/data/lpgrs_high1_elem_abundance_2deg.tab",
    PDS + "/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_4.img",
    MI + "FeOWeightPercent_50N50S.tif",
]

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for url in FILES:
        out = RAW / url.rsplit("/", 1)[1]
        if not out.exists():
            part = out.with_suffix(".part")
            subprocess.run(["curl", "-sSfL", "--retry", "4", "--speed-limit", "2000", "--speed-time", "30",
                            "--max-time", "600", "-o", str(part), url], check=True)
            part.rename(out)
        manifest[out.name] = {"url": url, "bytes": out.stat().st_size, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
        print(out.name, manifest[out.name]["bytes"])
    (HERE / "reports").mkdir(exist_ok=True)
    (HERE / "reports" / "data_manifest.json").write_text(json.dumps(manifest, indent=1))
