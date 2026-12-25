"""Load, audit and clean the Spotify Tracks Dataset. Every cleaning rule is logged with a row count.

Key ideas used everywhere:
  group  = the main artist (first name in the 'artists' column). All rows of one artist always land on the same side of any split.
  exam   = about 20% of artists, picked by a fixed hash of the name. Notebook 03 opens it once.
  tracks = one row per track_id (the same song is listed once per genre it was sampled under).
"""
import os, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from families import FAMILY_OF, FAMILIES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("SPOTIFY_SAMPLE") == "1"          # small real-data sample for quick code checks
RAW = DATA / ("spotify_sample.parquet" if SMOKE else "spotify.parquet")
JOBS = int(os.environ.get("SPOTIFY_JOBS", "1"))
N_BOOT = int(os.environ.get("SPOTIFY_BOOT", "20" if SMOKE else "200"))
REPORT_DIR = Path("/tmp/spotify_smoke") if SMOKE else ROOT

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_min", "explicit", "mode", "key", "time_signature"]
FEATURE_GROUPS = {
    "mood": ["valence", "energy", "mode"],
    "rhythm": ["danceability", "tempo", "time_signature"],
    "sound": ["loudness", "acousticness", "instrumentalness", "liveness"],
    "voice": ["speechiness"],
    "form": ["duration_min", "explicit", "key"],
}


def crc(s: str) -> int:
    return zlib.crc32(s.encode())


def load_raw(path=RAW) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["artist1"] = df.artists.fillna("").str.split(";").str[0].str.strip()
    df["group"] = df.artist1.str.lower()
    df["track_key"] = df.track_name.fillna("").str.lower().str.strip() + "|" + df.group
    df["duration_min"] = df.duration_ms / 60000
    df["explicit"] = df.explicit.astype(int)
    return df


def audit(df: pd.DataFrame) -> dict:
    """Counts of every data-quality issue we check for."""
    return {
        "rows": len(df),
        "distinct track_id": int(df.track_id.nunique()),
        "rows beyond the first for a repeated track_id": int(df.track_id.duplicated().sum()),
        "distinct track_key (title + main artist)": int(df.track_key.nunique()),
        "missing artist / track / album text": int(df[["artists", "track_name", "album_name"]].isna().any(axis=1).sum()),
        "tempo exactly 0": int((df.tempo == 0).sum()),
        "time_signature exactly 0": int((df.time_signature == 0).sum()),
        "duration under 30 seconds": int((df.duration_ms < 30_000).sum()),
        "duration over 20 minutes": int((df.duration_ms > 20 * 60_000).sum()),
        "popularity exactly 0": int((df.popularity == 0).sum()),
        "rows sharing an exact (title, artists, genre)": int(df.duplicated(["track_name", "artists", "track_genre"]).sum()),
    }


def clean(df: pd.DataFrame):
    """Returns (rows, log). Rows keep one line per (track_id, genre).
    Rules: drop rows with no artist or title text; treat tempo 0 and time_signature 0 as unknown (NaN, the analysis failed)."""
    log, out = [], df.copy()
    bad = out[["artists", "track_name"]].isna().any(axis=1) | (out.group == "")
    log.append(("missing artist or title (dropped)", int(bad.sum())))
    out = out[~bad].copy()
    for col, name in (("tempo", "tempo 0 -> unknown"), ("time_signature", "time_signature 0 -> unknown")):
        m = out[col] == 0
        log.append((name, int(m.sum())))
        out[col] = out[col].astype(float).mask(m)
    out["album_name"] = out.album_name.fillna("")
    out["family"] = out.track_genre.map(FAMILY_OF).fillna("other")
    return out.reset_index(drop=True), log


def exam_mask(df) -> pd.Series:
    """About 20% of artists, chosen by a fixed hash, form the untouched final exam."""
    return df.group.map(crc) % 5 == 0


def artist_sample(df, frac, salt="a"):
    """Keep every row of a random-looking `frac` of artists (so no artist is split by the sampling itself)."""
    return df[df.group.map(lambda g: crc(g + salt) % 1000) < frac * 1000]


def tracks_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per track_id: mean popularity over its copies, first copy's audio and genre, how many genres it was listed under."""
    g = rows.groupby("track_id")
    t = g.first()
    t["popularity"] = g.popularity.mean()
    t["n_genres"] = g.track_genre.nunique()
    return t.reset_index()


GEO = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo", "log_duration"]


def prepare():
    """Cleaned rows split into (all, log, dev, exam). Notebook 03 is the only one that may look at exam labels."""
    rows, log = clean(load_raw())
    rows["log_duration"] = np.log(rows.duration_min.clip(lower=.1))
    ex = exam_mask(rows)
    return rows, log, rows[~ex].reset_index(drop=True), rows[ex].reset_index(drop=True)
