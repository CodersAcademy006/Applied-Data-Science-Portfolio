"""Copy the review file from the repo's Featured Projects folder into data/ and check its shape.

The file is the 944-review Google Play export that the old Genshin_Sentiment_Analysis project already ships, so nothing is downloaded.
Its columns: Column1, reviewId, userName, userImage, content, score, thumbsUpCount, reviewCreatedVersion, at, replyContent,
repliedAt, appVersion, result, sentiment. There is no star-rating column (`score` is the confidence of the model that wrote `sentiment`).
Licence: the file does not state one. The reviews are public Google Play posts; keep the file out of anything that sells them.
"""
import hashlib, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "data" / "reviews.csv"
SRC = HERE.parents[1] / "Featured Projects" / "Genshin_Sentiment_Analysis" / "data" / "GenshinImpact_30Maret2024_MostRelevant_non995.csv"
MD5 = "4cdd5a1a0b6e087ec05d72fee956d0e3"


def main():
    CSV.parent.mkdir(exist_ok=True)
    if not CSV.exists():
        shutil.copy(SRC, CSV)
    with open(CSV, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    import pandas as pd
    d = pd.read_csv(CSV)
    print(f"{CSV.name}: {CSV.stat().st_size/1e6:.2f} MB, {len(d)} rows, {d.shape[1]} columns, md5 {md5}")
    assert md5 == MD5 and d.shape == (944, 14), "unexpected file"


if __name__ == "__main__":
    sys.exit(main())
