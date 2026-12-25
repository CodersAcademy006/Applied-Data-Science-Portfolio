"""Loading, cleaning, near-copy clusters and splits for the SMS spam study."""
import os, re, pathlib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

SMOKE = os.environ.get("SMS_SAMPLE") == "1"   # tiny run to test the code: whole clusters, about 1,500 rows, outputs go to /tmp
SEED = 42
ROOT = pathlib.Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "SMSSpamCollection"
LINK = 0.7   # two messages count as near copies when their word cosine similarity is at least this


def load_raw():
    d = pd.read_csv(FILE, sep="\t", header=None, names=["label", "text"], quoting=3, encoding="utf-8", keep_default_na=False)
    d["y"] = (d.label == "spam").astype(int)
    return d


def norm(t):
    """Shape of a message for finding copies: lower case, every digit becomes 0, spaces collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"\d", "0", t.lower())).strip()


def clusters(texts, link=LINK):
    """Connected groups of near copies (cosine of word 1-2 gram counts >= link). Returns an integer id per message."""
    X = TfidfVectorizer(preprocessor=norm, ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    A = (X @ X.T).tocsr(); A.data = (A.data >= link).astype(np.int8); A.eliminate_zeros()
    return connected_components(A, directed=False)[1]


def load(dedupe=True):
    """Messages after dropping exact repeats (kept first), with the near-copy cluster of each message."""
    d = load_raw()
    if dedupe:
        d = d.drop_duplicates("text").reset_index(drop=True)
    d["cluster"] = clusters(d.text)
    if SMOKE:
        keep = np.random.RandomState(SEED).rand(d.cluster.max() + 1) < 0.3
        d = d[keep[d.cluster]].reset_index(drop=True)
    return d


def split_exam(df, frac=0.2, seed=SEED):
    """Locked exam: 20% of near-copy clusters. Returns (dev_idx, exam_idx) as positions in df."""
    return next(GroupShuffleSplit(1, test_size=frac, random_state=seed).split(df, df.y, df.cluster))


def folds(df, k=5, seed=SEED):
    """Cluster-grouped, class-balanced folds: near copies never sit on both sides."""
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(df, df.y, df.cluster))


# --- text shape used by the models: numbers and links become words the model can count ---
def prep(t):
    t = t.lower().replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    t = re.sub(r"(https?://|www\.)\S+|\b\S+\.(com|co\.uk|net|org)\b\S*", " urltoken ", t)
    t = re.sub(r"(?:[£$€]|(?<!\w)\?(?=\d))\s?\d[\d,.]*|\d[\d,.]*\s?(p|pence|gbp)\b", " moneytoken ", t)
    t = re.sub(r"[£$€]", " poundsign ", t)
    t = re.sub(r"\d{9,}", " longnum ", t)
    t = re.sub(r"\b\d{5}\b", " shortcode ", t)
    t = re.sub(r"\b\d{1,4}\b", " smallnum ", t)
    return t


def pct(x, d=1):
    return f"{100*x:.{d}f}%"
