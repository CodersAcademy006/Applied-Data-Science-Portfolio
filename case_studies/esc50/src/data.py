"""Paths, metadata, the feature cache, and the one rule that keeps the final exam sealed (fold 5)."""
import os, time
from pathlib import Path
import numpy as np, pandas as pd

PROJ = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("ESC_SAMPLE") == "1"
OUT = Path("/tmp/esc50_smoke") if SMOKE else PROJ          # reports/ goes under OUT, smoke output never lands in the repo
DATA = PROJ / "data" / ("sample" if SMOKE else "ESC-50-master")
AUDIO, META = DATA / "audio", DATA / "meta" / "esc50.csv"
CACHE = (OUT / "cache") if SMOKE else (PROJ / "data" / "cache")
CACHE.mkdir(parents=True, exist_ok=True)
EXAM_FOLD = 5
SUPER = {0: "animals", 1: "natural soundscapes", 2: "human non-speech", 3: "interior / domestic", 4: "exterior / urban"}


def group_confusion(true_target, pred_target):
    """Share of the clips of each true group (rows) predicted as each group (columns). Inputs are class numbers 0-49."""
    t, p = (pd.Series(np.asarray(v) // 10).map(SUPER) for v in (true_target, pred_target))
    tab = pd.crosstab(t, p, normalize="index")
    order = [g for g in SUPER.values() if g in tab.index]
    return tab.reindex(index=order, columns=order).fillna(0)


def load_meta():
    m = pd.read_csv(META)
    m = m[m.filename.map(lambda f: (AUDIO / f).exists())].reset_index(drop=True)   # sample mode keeps only the files it downloaded
    m["esc10"] = m.esc10.astype(str).str.lower().eq("true")
    m["super"] = (m.target // 10).map(SUPER)
    return m


def dev_idx(meta): return np.where(meta.fold.values != EXAM_FOLD)[0]
def exam_idx(meta): return np.where(meta.fold.values == EXAM_FOLD)[0]


def folds_dev(meta):
    """Leave-one-official-fold-out over folds 1-4: [(train_rows, validation_rows)] as row positions in meta."""
    f = meta.fold.values
    return [(np.where((f != k) & (f != EXAM_FOLD))[0], np.where(f == k)[0]) for k in sorted(set(f) - {EXAM_FOLD})]


def assert_dev_only(rows, meta):
    assert (meta.fold.values[np.asarray(rows)] != EXAM_FOLD).all(), "fold 5 is the sealed exam: it must not be used before notebook 03"


N_JOBS = int(os.environ.get("ESC_JOBS", "1"))


def _decode(path):
    from audio import read_wav, to_rate, fix_length, prep, hand_features, audit_stats
    raw, sr = read_wav(path)
    x22 = fix_length(to_rate(raw, sr)); pre = prep(x22)
    return (pre[1].astype(np.float16), hand_features(x22, True, pre)[0], hand_features(x22, False, pre)[0], audit_stats(raw, sr, x22))


def build_cache(meta, force=False):
    """Decode every clip once: log-mel, hand features (two flavours), audit facts. Saved to one npz."""
    from audio import names_for
    from joblib import Parallel, delayed
    f = CACHE / "features.npz"
    if f.exists() and not force:
        z = np.load(f, allow_pickle=True)
        if list(z["filename"]) == list(meta.filename) and list(z["names"]) == names_for()[0]: return {k: z[k] for k in z.files}
    t = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(_decode)(AUDIO / fn) for fn in meta.filename)
    names, groups = names_for()
    au = pd.DataFrame([r[3] for r in res])
    d = dict(filename=np.array(meta.filename), logmel=np.stack([r[0] for r in res]), X_active=np.stack([r[1] for r in res]),
             X_all=np.stack([r[2] for r in res]), names=np.array(names), groups=np.array(groups), audit=au.to_numpy(), audit_cols=np.array(au.columns))
    np.savez(f, **d); print(f"feature cache built: {len(meta)} clips in {time.time()-t:.0f}s ({N_JOBS} job(s)) -> {f.name}")
    return d


def audit_frame(c): return pd.DataFrame(c["audit"], columns=list(c["audit_cols"]))


def _aug_one(path, kind, seed, snr):
    from audio import load_clip, hand_features, augment, add_noise
    x, _, _ = load_clip(path); rng = np.random.default_rng(seed)
    x = add_noise(x, snr, rng) if kind == "snr" else augment(x, kind, rng)
    return hand_features(x, True)[0]


def aug_features(meta, rows, kind, snr=None, seed=1000, tag=""):
    """Hand features of augmented copies of the clips in `rows` (positions in meta). kind: shift_gain, noise, speed, or snr (fixed noise level).
    One random copy per clip, seeded per clip so a rerun gives the same copies. Cached next to the main cache."""
    from joblib import Parallel, delayed
    tag = f"aug_{kind}{'' if snr is None else int(snr)}{tag}"; f = CACHE / f"{tag}.npz"; fn = np.array(meta.filename.values[rows])
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if list(z["filename"]) == list(fn): return z["X"]
    t = time.time()
    X = np.stack(Parallel(n_jobs=N_JOBS)(delayed(_aug_one)(AUDIO / meta.filename.values[r], kind, seed + int(r), snr) for r in rows))
    np.savez(f, filename=fn, X=X); print(f"{tag}: {len(rows)} augmented clips in {time.time()-t:.0f}s"); return X
