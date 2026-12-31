"""Scoring side. This is the only module that opens data/sealed/, and the search never imports it."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data import DATA, raw, prepare
from search import in_transit, P_MIN, P_MAX
from vet import TESTS
from run import load, matches

SEALED = DATA / "sealed"
SNR_KEPLER = 7.1  # the Kepler mission's own detection line, used here as the simple rule
# columns a model may look at: all measured from the light curve and the star's size
MODEL_FEATS = ["snr", "sde", "period", "depth", "n_events", "top_event_share", "odd_even_sigma", "secondary_excess",
               "secondary_ratio", "flatness", "rp_earth", "duration_ratio", "wave_ratio", "rot_mismatch", "rot_amp", "centroid_ratio", "repeats"]

ALL_TESTS = dict(TESTS)
ALL_TESTS["same period comes back after cutting it out"] = lambda f: f["repeats"] > 0
ALL_TESTS["matches the star's own ripple"] = lambda f: f["rot_mismatch"] < 0.02 and f["rot_amp"] > 5 * f["depth"]


def labels():
    return pd.read_csv(SEALED / "labels.csv")


def catalogue(name):
    return pd.read_csv(SEALED / f"{name}.csv")


def signals(kind):
    """Every signal of one kind, with a flag for periods that return after being cut out."""
    d = load(kind)
    key = ["kepid", "k"] if "k" in d else ["kepid"]
    rep = np.zeros(len(d), int)
    for _, g in d.groupby(key):
        p = g.period.to_numpy()
        for pos, x in zip(g.index, p):
            rep[d.index.get_loc(pos)] = int((np.abs(p / x - 1) < 0.01).sum() - 1)
    d["repeats"] = rep
    return d


def reasons(row, use=None):
    return [n for n, test in ALL_TESTS.items() if (use is None or n in use) and test(row)]


def add_verdict(d, snr_min, sde_min, use):
    d = d.copy()
    d["strong"] = (d.snr >= snr_min) & (d.sde >= sde_min)
    d["why"] = [", ".join(reasons(r, use)) for r in d.to_dict("records")]
    d["kept"] = d.strong & (d.why == "")
    return d


def known_planets(kepids, disposition="CONFIRMED"):
    k = catalogue("koi")
    k = k[k.kepid.isin(kepids) & (k.koi_disposition == disposition) & k.koi_period.between(P_MIN, P_MAX)]
    return k.reset_index(drop=True)


def match_catalogue(planets, sig):
    """For each listed planet, the signal that matches it in period and timing, if the search produced one."""
    out = []
    by_star = dict(tuple(sig.groupby("kepid")))
    for r in planets.to_dict("records"):
        truth = {"period": r["koi_period"], "t0": r["koi_time0bk"]}
        g = by_star.get(r["kepid"])
        hit = None
        if g is not None:
            hit = next((s for s in g.sort_values("rank").to_dict("records") if matches(s, truth)), None)
        out.append({**r, **{f"found_{a}": b for a, b in (hit or {}).items() if a != "kepid"}, "found": hit is not None})
    out = pd.DataFrame(out)
    for c in ["found_" + n for n in ("snr", "sde", "period", "t0", "duration", "depth", "rp_earth", "rank", "kept", "strong", "why")]:
        if c not in out:
            out[c] = np.nan
    return out


def detected(m):
    return m.found & (m.found_kept == True)  # noqa: E712  (column can hold missing values)


def boot_range(values_by_star, stat, n=1000, seed=0):
    """95% range from redrawing whole stars, because signals on one star rise and fall together."""
    rng = np.random.default_rng(seed)
    ids = np.arange(len(values_by_star))
    draws = [stat([values_by_star[i] for i in rng.choice(ids, len(ids))]) for _ in range(n)]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def folded(ax, kepid, s, width=3.0, nbins=60, color="C0", series=None):
    """Brightness folded on the period, zoomed to the dip: grey points, dark averages."""
    d = series if series is not None else prepare(raw(int(kepid)))
    dt = ((d["t"] - s["t0"] + s["period"] / 2) % s["period"] - s["period"] / 2)
    half = width * s["duration"] / 2
    m = np.abs(dt) < half
    x, y = dt[m] * 24, d["y"][m] * 1e6
    ax.plot(x, y, ".", ms=1, color=".7")
    edges = np.linspace(-half * 24, half * 24, nbins + 1)
    i = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    n = np.bincount(i, minlength=nbins)
    mean = np.bincount(i, y, minlength=nbins) / np.maximum(n, 1)
    ax.plot(((edges[:-1] + edges[1:]) / 2)[n > 0], mean[n > 0], "o", ms=3, color=color)
    lo = min(-s["depth"] * 1e6, np.min(mean[n > 0]) if n.any() else 0)
    pad = max(abs(lo), 3 * np.std(y) / np.sqrt(max(len(y) / nbins, 1)))
    ax.set_ylim(lo - 0.6 * pad, 0.8 * pad)
    ax.set_xlim(-half * 24, half * 24)


def grid(n, cols=3, w=4.0, h=2.6):
    rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols * w, rows * h), squeeze=False)
    for a in ax.ravel()[n:]:
        a.axis("off")
    return fig, ax.ravel()


class Bench:
    """Everything needed to score one rule on one half of the stars (development or exam)."""

    def __init__(self, split):
        lab = labels()
        lab = lab[lab.split == split]
        self.hosts = set(lab.kepid[lab.group == "planet host"])
        self.false = set(lab.kepid[lab.group == "false positive only"])
        self.empty = set(lab.kepid[lab.group == "nothing listed"])
        real, inv, inj = signals("real"), signals("inverted"), signals("injected")
        self.real = real[real.kepid.isin(set(lab.kepid))].reset_index(drop=True)
        self.inverted = inv[inv.kepid.isin(self.empty)].reset_index(drop=True)
        self.injected = inj[inj.kepid.isin(self.empty)].reset_index(drop=True)
        self.planets = known_planets(self.hosts)
        self.false_list = known_planets(self.false, "FALSE POSITIVE")
        hit = lambda r: matches(r, {"period": r["true_period"], "t0": r["true_t0"]})
        self.injected["is_planted"] = [hit(r) for r in self.injected.to_dict("records")]
        self.n_planted = len(self.injected[["kepid", "k"]].drop_duplicates())

    def table(self, snr_min=SNR_KEPLER):
        """Strong signals whose truth we know: 1 = a listed or planted planet, 0 = invented or a listed false positive."""
        parts = []
        m = match_catalogue(self.planets, self.real)
        good = self.real.merge(m[m.found][["kepid", "found_rank"]].rename(columns={"found_rank": "rank"}), on=["kepid", "rank"])
        parts.append(good.assign(label=1, source="listed planet"))
        parts.append(self.injected[self.injected.is_planted].assign(label=1, source="planted planet"))
        f = match_catalogue(self.false_list, self.real)
        bad = self.real.merge(f[f.found][["kepid", "found_rank"]].rename(columns={"found_rank": "rank"}).drop_duplicates(), on=["kepid", "rank"])
        parts.append(bad.assign(label=0, source="listed false positive"))
        parts.append(self.inverted.assign(label=0, source="flipped light curve"))
        t = pd.concat(parts, ignore_index=True)
        return t[t.snr >= snr_min].reset_index(drop=True)

    def score(self, judge):
        """judge takes a table of signals and returns True for the ones to claim."""
        real = self.real.assign(kept=np.asarray(judge(self.real), bool))
        inv = self.inverted.assign(kept=np.asarray(judge(self.inverted), bool))
        inj = self.injected.assign(kept=np.asarray(judge(self.injected), bool))
        m = match_catalogue(self.planets, real)
        f = match_catalogue(self.false_list, real)
        planted = (inj.kept & inj.is_planted).sum() / max(self.n_planted, 1)
        return {"listed planets recovered": float(detected(m).mean()) if len(m) else np.nan,
                "planted planets recovered": float(planted),
                "listed false positives claimed": float(detected(f).mean()) if len(f) else np.nan,
                "invented per 100 flipped stars": 100 * float(inv.kept.sum()) / max(len(self.empty), 1)}


def rule(snr_min, sde_min, use):
    """A judge made of the two strength lines and a set of vetting tests."""
    def judge(d):
        v = add_verdict(d, snr_min, sde_min, use)
        return v.kept.to_numpy()
    return judge


def model_judge(model, thr, snr_min=SNR_KEPLER, sde_min=0.0):
    def judge(d):
        p = model.predict_proba(d[MODEL_FEATS])[:, 1]
        return (d.snr >= snr_min) & (d.sde >= sde_min) & (p >= thr)
    return judge


def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    squash = FunctionTransformer(lambda X: np.sign(X) * np.log1p(np.abs(X)), feature_names_out="one-to-one")  # tames scores spanning 0 to 100,000
    return make_pipeline(squash, StandardScaler(), LogisticRegression(C=0.3, max_iter=5000))


def forest():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=0, n_jobs=1)


def expected_snr(period, rp, radius, mass, noise, n_points):
    """Back of the envelope strength of a planet: depth over one point's noise, times root of the points inside transit.
    0.89 is the average length of the crossing path compared with a central one."""
    from inject import a_over_rstar, R_SUN_IN_EARTH
    share = np.arcsin(np.minimum(1 / a_over_rstar(period, mass, radius), 1)) / np.pi * 0.89
    return (rp / (R_SUN_IN_EARTH * radius)) ** 2 / noise * np.sqrt(n_points * share)


def final_judge(res):
    """The rule notebook 02 froze, rebuilt from reports/results.json."""
    a, b = res["chosen SNR line"], res["chosen SDE line"]
    use = res["vetting tests kept"].split("; ")
    name = res["final rule"]
    if name == "lines and tests":
        return rule(a, b, use)
    if name == "SNR 7.1 line":
        return rule(SNR_KEPLER, 0, [])
    if name == "best lines, no tests":
        return rule(a, b, [])
    dev = Bench("development").table()
    make = logistic if name == "logistic regression" else forest
    return model_judge(make().fit(dev[MODEL_FEATS], dev.label), res["model threshold"])


def sky_match(ra, dec, table, radius_arcsec=10):
    """Rows of a catalogue within a few arcseconds of a position."""
    d = np.hypot((table.ra - ra) * np.cos(np.radians(dec)), table.dec - dec) * 3600
    return table[d < radius_arcsec]


def cross_check(row, star):
    """Everything public lists already say about this star and period."""
    same = lambda p: np.isfinite(p) & ((np.abs(p / row["period"] - 1) < 0.01) | (np.abs(p / row["period"] / 2 - 1) < 0.01) | (np.abs(p / row["period"] * 2 - 1) < 0.01))
    k = catalogue("koi"); t = catalogue("tce"); e = catalogue("eb")
    conf = sky_match(star["ra"], star["dec"], catalogue("confirmed")); toi = sky_match(star["ra"], star["dec"], catalogue("toi"))
    k, t, e = k[k.kepid == row["kepid"]], t[t.kepid == row["kepid"]], e[e.KIC == row["kepid"]]
    return {"KOI list": f"{len(k)} on this star", "confirmed planets": f"{len(conf)} within 10 arcsec", "TOI list": f"{len(toi)} within 10 arcsec",
            "eclipsing binaries": "listed" if len(e) else "not listed",
            "Kepler pipeline detections": "same period" if same(t.tce_period.to_numpy(float)).any() else (f"{len(t)} at other periods" if len(t) else "none"),
            "listed anywhere": bool(len(conf) or len(e) or same(toi.pl_orbper.to_numpy(float)).any() or same(k.koi_period.to_numpy(float)).any())}
