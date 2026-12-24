"""Audio maths written with numpy and scipy only (no librosa, so nothing to install and nothing that changes between machines).
A clip becomes a log-mel spectrogram (pitch bands over time) plus a row of hand-made numbers."""
import numpy as np
from math import gcd
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 22050                     # every clip is brought to this rate (the originals are 44.1 kHz)
N_FFT, HOP, N_MELS, N_MFCC = 1024, 512, 64, 20
SECONDS = 5
ACTIVE_DB = -70.0              # a frame quieter than this (in dB relative to full scale) counts as silence


def read_wav(path):
    """Return (float32 samples in -1..1, original sample rate). Stereo would be averaged to mono."""
    sr, x = wavfile.read(path)
    if x.dtype == np.int16: x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32: x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8: x = (x.astype(np.float32) - 128.0) / 128.0
    else: x = x.astype(np.float32)
    if x.ndim > 1: x = x.mean(axis=1)
    return x, sr


def to_rate(x, sr, target=SR):
    if sr == target: return x
    g = gcd(int(sr), int(target))
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def fix_length(x, n=SR * SECONDS):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def load_clip(path):
    """22.05 kHz, exactly 5 s. Returns (samples, original rate, original length in samples)."""
    x, sr = read_wav(path)
    return fix_length(to_rate(x, sr)), sr, len(x)


def hz_to_mel(f): return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)
def mel_to_hz(m): return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, mid, hi = pts[i:i + 3]
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return fb / np.maximum(fb.sum(1, keepdims=True), 1e-12)     # each band averages the power it covers


_FB = mel_filterbank()
_WIN = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def frames(x, size=N_FFT, hop=HOP):
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def power_spec(x):
    """Power in each frequency bin and time frame: shape (513, frames). A full-scale sine gives about 1."""
    f = frames(x) * _WIN
    return (np.abs(np.fft.rfft(f, axis=1)) ** 2 / (_WIN.sum() ** 2 / 4)).T.astype(np.float32)


def logmel_from_power(S, top_db=80.0):
    db = 10 * np.log10(np.maximum(_FB @ S, 1e-10))
    return np.maximum(db, db.max() - top_db).astype(np.float32)   # (n_mels, frames)


def logmel(x): return logmel_from_power(power_spec(x))


def mfcc_from_logmel(lm, n=N_MFCC): return dct(lm, type=2, axis=0, norm="ortho")[:n]


def frame_rms_db(x):
    r = np.sqrt((frames(x) ** 2).mean(1))
    return 20 * np.log10(np.maximum(r, 1e-10))


def _stats(a, mask, axis=1):
    """mean and std over the chosen frames (columns) of a (rows, frames) array."""
    b = a[:, mask]
    return b.mean(axis), b.std(axis)


TEMPORAL_NAMES = ["zcr_mean", "zcr_std", "loudness_mean_db", "loudness_std_db", "loudness_max_db", "active_fraction", "crest_factor", "peak_position", "loud_fraction"]
FEATURE_GROUPS = ("mfcc_mean", "mfcc_std", "mfcc_delta", "mel_bands", "spectral", "temporal")


def prep(x):
    """Everything the hand features need, computed once per clip: (power spectrogram, log-mel, frame loudness in dB)."""
    S = power_spec(x); rms_db = frame_rms_db(x)
    T = min(S.shape[1], len(rms_db))
    S = S[:, :T]
    return S, logmel_from_power(S), rms_db[:T]


def hand_features(x, active_only=True, pre=None):
    """One clip in, (values, names, groups) out. Statistics are over active frames when active_only, so padded silence
    does not drag every average toward zero. Pass pre=prep(x) to reuse the spectrogram."""
    S, lm, rms_db = pre if pre is not None else prep(x)
    T = S.shape[1]
    act = rms_db > ACTIVE_DB
    mask = act if (active_only and act.any()) else np.ones(T, bool)
    mf = mfcc_from_logmel(lm)
    d = np.gradient(mf, axis=1)
    vals, names, groups = [], [], []
    def add(v, nm, g):
        v = np.atleast_1d(np.asarray(v, dtype=float)); vals.extend(v)
        names.extend(nm if isinstance(nm, list) else [f"{nm}{i}" for i in range(len(v))]); groups.extend([g] * len(v))
    m, s = _stats(mf, mask); add(m, "mfcc_mean_", "mfcc_mean"); add(s, "mfcc_std_", "mfcc_std")
    add(np.abs(d[:, mask]).mean(1), "mfcc_delta_", "mfcc_delta")
    m, s = _stats(lm, mask); add(m, "band_mean_", "mel_bands"); add(s, "band_std_", "mel_bands")
    freqs = np.linspace(0, SR / 2, S.shape[0])[:, None]
    P = S[:, mask] + 1e-12
    tot = P.sum(0)
    cen = (freqs * P).sum(0) / tot
    bw = np.sqrt((((freqs - cen) ** 2) * P).sum(0) / tot)
    roll = (np.cumsum(P, 0) >= 0.85 * tot).argmax(0) * (SR / 2) / (S.shape[0] - 1)
    flat = np.exp(np.log(P).mean(0)) / P.mean(0)
    flux = np.sqrt((np.diff(np.log(P), axis=1) ** 2).mean(0)) if P.shape[1] > 1 else np.zeros(1)
    for nm, v in (("centroid", cen), ("bandwidth", bw), ("rolloff85", roll), ("flatness", flat), ("flux", flux)):
        add([v.mean(), v.std()], [nm + "_mean", nm + "_std"], "spectral")
    zc = (np.diff(np.signbit(frames(x)).astype(np.int8), axis=1) != 0).mean(1)[:T]
    e = 10 ** (rms_db / 20)
    add([zc[mask].mean(), zc[mask].std(), rms_db[mask].mean(), rms_db[mask].std(), rms_db.max(), act.mean(),
         np.abs(x).max() / max(np.sqrt((x ** 2).mean()), 1e-10), int(np.argmax(e)) / T,
         ((rms_db > rms_db.max() - 20).mean())], ["t_" + n for n in TEMPORAL_NAMES], "temporal")
    return np.nan_to_num(np.array(vals, dtype=np.float32)), names, groups


def names_for(x_example=None):
    x = np.random.default_rng(0).standard_normal(SR * SECONDS).astype(np.float32) * 0.1
    _, n, g = hand_features(x)
    return n, g




def audit_stats(x_raw, sr, x22):
    """Facts about one clip as shipped: used for the audit, not for modelling."""
    r = np.sqrt((frames(x22) ** 2).mean(1))
    return dict(sr=sr, n_samples=len(x_raw), peak=float(np.abs(x_raw).max()), rms=float(np.sqrt((x_raw ** 2).mean())),
                dc=float(x_raw.mean()), clip_frac=float((np.abs(x_raw) >= 0.999).mean()),
                zero_frac=float((x_raw == 0).mean()), silent_frame_frac=float((r < 10 ** (ACTIVE_DB / 20)).mean()))


# ---- augmentation (applied to the waveform before features) ----
def add_noise(x, snr_db, rng):
    act = np.abs(x) > 1e-4
    p = (x[act] ** 2).mean() if act.any() else 1e-4
    return (x + rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))).astype(np.float32)


def shift_gain(x, rng):
    return (np.roll(x, int(rng.integers(0, len(x)))) * 10 ** (rng.uniform(-6, 6) / 20)).astype(np.float32)


def speed(x, rng):
    up, down = (9, 10) if rng.random() < .5 else (11, 10)        # plays 10 percent faster or slower: pitch moves with speed
    return fix_length(resample_poly(x, up, down).astype(np.float32), len(x))


def augment(x, kind, rng):
    if kind == "shift_gain": return shift_gain(x, rng)
    if kind == "noise": return add_noise(x, float(rng.uniform(10, 25)), rng)
    if kind == "speed": return speed(x, rng)
    raise ValueError(kind)
