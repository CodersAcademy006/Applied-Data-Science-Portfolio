"""Data, anomaly detectors, honest simulated worlds and planted tampering. Everything works on plain arrays.

turnout = ballots found in the boxes (valid + invalid) / registered voters
share   = leading candidate's votes / ballots found in the boxes
"""
import hashlib, pathlib, sys
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
SEED = 42
CANDS = ["putin", "grudinin", "zhirinovsky", "sobchak", "yavlinsky", "titov", "suraykin", "baburin"]


def paths(here):
    return here.parent if here.name == "notebooks" else here


def raw():
    return pd.read_parquet(ROOT / "data" / "elections.pq")


def clean(d=None):
    """Keep stations where the two ratios make sense. Returns the clean table and the count removed by each rule."""
    d = raw() if d is None else d
    d = d.copy()
    d["ballots"] = d.valid_ballots + d.invalid_ballots
    rules = {"no registered voters": d.registered_voters <= 0, "no ballots in the boxes": d.ballots <= 0,
             "more ballots than registered voters": d.ballots > d.registered_voters,
             "candidate votes do not add to valid ballots": d[CANDS].sum(axis=1) != d.valid_ballots}
    bad = np.zeros(len(d), bool)
    log = {}
    for k, m in rules.items():
        log[k] = int((m.values & ~bad).sum())
        bad |= m.values
    d = d[~bad].reset_index(drop=True)
    d["turnout"] = d.ballots / d.registered_voters
    d["share"] = d.putin / d.ballots
    return d, log


def is_exam(block):
    """About 30% of regions are sealed for the final exam. The choice depends only on the block number."""
    return int(hashlib.md5(f"block {block}".encode()).hexdigest(), 16) % 10 < 3


def blocks(d):
    """The source file lost every Cyrillic letter, so region and commission names are mostly blank or repeated.
    Local commissions are numbered 1, 2, 3, ... inside each region, so a new region starts where the number drops
    (or where what is left of the region name changes). The result is checked against published totals by region_check. Returns (commission id, region block id) per station."""
    key = d.region_name + "|" + d.tik_name
    tik = (key != key.shift()).cumsum() - 1
    first = d.groupby(tik).agg(name=("region_name", "first"), tik_name=("tik_name", "first"))
    no = first.tik_name.str.extract(r"(\d+)")[0].astype(float)
    new = (first["name"] != first["name"].shift()) | (no < no.shift())
    block = new.cumsum() - 1
    abroad = first["name"].str.strip() == "99"   # voting abroad sits in two places in the file; it is one unit in the official results
    if abroad.any():
        block[abroad] = block[abroad].iloc[0]
        block = pd.Series(pd.factorize(block)[0])
    return tik.values, block.values[tik.values]


def region_check(d):
    """For each rebuilt region, the closest published region (region_totals.csv) and how far off its vote totals are."""
    official = pd.read_csv(ROOT / "region_totals.csv", comment="#")[CANDS].values
    mine = d.assign(b=blocks(d)[1]).groupby("b")[CANDS].sum().values
    dist = np.abs(mine[:, None, :] - official[None, :, :]).sum(2)
    return pd.DataFrame({"match": dist.argmin(1), "diff": dist.min(1) / mine.sum(1),
                         "next": np.sort(dist, 1)[:, 1] / mine.sum(1)})


def load():
    d, _ = clean()
    d["tik"], blk = blocks(d)
    d["exam"] = [is_exam(b) for b in blk]
    order = sorted(np.unique(blk), key=lambda i: hashlib.sha1(f"r{i}".encode()).hexdigest())
    d["g"] = pd.Series(blk).map({b: i for i, b in enumerate(order)}).values        # anonymous region number
    return d


def logit(p):
    p = np.clip(p, .005, .995)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def rates(ballots, lead, reg):
    return ballots / reg, lead / np.maximum(ballots, 1)


# ---------------------------------------------------------------- detectors

def hit(k, n, width=.05):
    """True where 100*k/n lies within `width` percentage points of a whole number."""
    x = 100 * k / np.maximum(n, 1)
    return (np.abs(x - np.round(x)) <= width + 1e-9) & (n > 0)


def mc_expect(rng, reg, ballots, lead, K=10):
    """Per station: how many of its two ratios (turnout, share) should land on a whole percentage if the station's own
    rates are true and only counting is random. Returns the mean and the variance over K simulated draws. The variance
    is the unbiased one (divide by K - 1) and is taken on the sum, so it includes how the two hits move together."""
    t, s = rates(ballots, lead, reg)
    s1, s2 = np.zeros(len(reg)), np.zeros(len(reg))
    for _ in range(K):
        b = rng.binomial(reg, t)
        v = rng.binomial(b, s)
        h = hit(b, reg).astype(float) + hit(v, b)
        s1 += h
        s2 += h * h
    mean = s1 / K
    return mean, (s2 - K * mean ** 2) / (K - 1)


def _tab(g, G, x, m):
    """Counts of x (0..m-1) inside each group: array (G, m)."""
    return np.bincount(g * m + x, minlength=G * m).reshape(G, m).astype(float)


BENF2 = np.array([sum(np.log10(1 + 1 / (10 * d1 + d2)) for d1 in range(1, 10)) for d2 in range(10)])


def chi2(tab, p):
    n = tab.sum(1, keepdims=True)
    e = np.maximum(n * p, 1e-9)
    return np.where(n[:, 0] >= 50, ((tab - e) ** 2 / e).sum(1), 0.0)


def shpilkin(g, G, turnout, lead, other, nb=40):
    """Shpilkin style excess: rescale the other candidates' turnout histogram onto the leader's at low turnout,
    then count the leader votes above it at higher turnout. Returns excess as a share of leader votes."""
    b = np.minimum((turnout * nb).astype(int), nb - 1)
    L = np.bincount(g * nb + b, weights=lead, minlength=G * nb).reshape(G, nb)
    O = np.bincount(g * nb + b, weights=other, minlength=G * nb).reshape(G, nb)
    mode = O.argmax(1)
    low = np.arange(nb)[None, :] <= mode[:, None]
    k = (L * low).sum(1) / np.maximum((O * low).sum(1), 1)
    return (np.maximum(L - k[:, None] * O, 0) * ~low).sum(1) / np.maximum(L.sum(1), 1)


# name: (plain label, textbook threshold; the check "fires" when the statistic is above it)
DETECTORS = {
    "int_naive": ("integer peaks, 10% chance rule (z)", 1.645),
    "int_mc": ("integer peaks, Monte Carlo rule (z)", 1.645),
    "round5": ("spikes at multiples of five (z)", 2.326),
    "corner": ("fingerprint corner excess", .02),
    "corr": ("turnout and share move together (z)", 1.645),
    "shpilkin": ("Shpilkin excess share", .05),
    "last_digit": ("last digit chi-square", 16.92),
    "digit2": ("second digit Benford chi-square", 16.92),
}
NAMES = list(DETECTORS)


def detect(rng, reg, ballots, lead, g=None, G=1, K=10):
    """All detector statistics for each group of stations. Returns a table with one row per group."""
    reg, ballots, lead = (np.asarray(a, np.int64) for a in (reg, ballots, lead))
    g = np.zeros(len(reg), np.int64) if g is None else np.asarray(g, np.int64)
    bc = lambda w=None: np.bincount(g, weights=w, minlength=G)
    n = np.maximum(bc(), 1)
    t, s = rates(ballots, lead, reg)
    out = {}
    obs = hit(ballots, reg).astype(float) + hit(lead, ballots)
    out["int_naive"] = (bc(obs) - .2 * n) / np.sqrt(.18 * n)          # two ratios per station, 10% chance each
    mean, station_var = mc_expect(rng, reg, ballots, lead, K)
    var = bc(station_var) * (1 + 1 / K) + 1e-9          # (1 + 1/K): the baseline is itself estimated from K draws
    out["int_mc"] = (bc(obs) - bc(mean)) / np.sqrt(var)
    near, side = np.zeros(G), np.zeros(G)
    for x in (100 * t, 100 * s):
        dist = np.abs(x - 5 * np.round(x / 5))
        inside = (x >= 52.5) & (x <= 97.5)
        near += bc(((dist <= .25) & inside).astype(float))
        side += bc(((dist > .25) & (dist <= .75) & inside).astype(float))
    out["round5"] = (near - side / 2) / np.sqrt(.75 * side + 1)
    # corner: stations above 80/80, minus what two separate bell curves (on the log-odds scale) would put there
    frac = bc(((t > .8) & (s > .8)).astype(float)) / n
    pred = np.ones(G)
    for x in (logit(t), logit(s)):
        med = pd.Series(x).groupby(g).median().reindex(range(G)).fillna(0).values
        mad = pd.Series(np.abs(x - med[g])).groupby(g).median().reindex(range(G)).fillna(1).values * 1.4826
        from scipy.stats import norm
        pred *= norm.sf((logit(.8) - med) / np.maximum(mad, .05))
    out["corner"] = frac - pred
    mt, ms = bc(t) / n, bc(s) / n
    dt, ds = t - mt[g], s - ms[g]
    r = bc(dt * ds) / np.sqrt(bc(dt * dt) * bc(ds * ds) + 1e-12)
    out["corr"] = r * np.sqrt(np.maximum(n - 2, 1))
    out["shpilkin"] = shpilkin(g, G, t, lead, ballots - lead)
    m = lead >= 100
    out["last_digit"] = chi2(_tab(g[m], G, lead[m] % 10, 10), np.full(10, .1))
    m = lead >= 10
    v = lead[m]
    d2 = (v // 10 ** (np.floor(np.log10(v)).astype(int) - 1)) % 10
    out["digit2"] = chi2(_tab(g[m], G, d2, 10), BENF2)
    return pd.DataFrame(out)


def fires(tab):
    return pd.DataFrame({k: tab[k] > thr for k, (_, thr) in DETECTORS.items()})


# ---------------------------------------------------------------- honest worlds

def _mad(x, key):
    med = x.groupby(key).transform("median")
    return (x - med).abs().groupby(key).transform("median") * 1.4826


class Worlds:
    """Honest elections of growing realism, with parameters read from the real table using medians so that
    a minority of odd stations has little pull. Registered voters per station stay exactly as recorded."""
    LABELS = {"W0": "one coin for the whole country", "W1": "stations vary around one national level",
              "W2": "regions differ", "W3": "local areas differ, turnout and share linked",
              "WX": "regions differ plus closed places"}

    def __init__(self, d):
        self.reg = d.registered_voters.values.astype(np.int64)
        self.g, self.tik = d.g.values, d.tik.values
        t, s = rates(d.ballots.values, d.putin.values, self.reg)
        self.lt, self.ls = pd.Series(logit(t)), pd.Series(logit(s))
        self.nat = (np.median(self.lt), _mad(self.lt, np.zeros(len(d))).iloc[0],
                    np.median(self.ls), _mad(self.ls, np.zeros(len(d))).iloc[0])
        self.p0 = (d.ballots.sum() / self.reg.sum(), d.putin.sum() / d.ballots.sum())
        self.parts = {}
        for name, key in (("W2", self.g), ("W3", self.tik)):
            mt = self.lt.groupby(key).transform("median").values
            ms = self.ls.groupby(key).transform("median").values
            sdt = _mad(self.lt, key).clip(.05, 2).values
            sds = _mad(self.ls, key).clip(.05, 2).values
            zt, zs = (self.lt.values - mt) / sdt, (self.ls.values - ms) / sds
            rho = float(np.corrcoef(np.clip(zt, -2.5, 2.5), np.clip(zs, -2.5, 2.5))[0, 1])
            self.parts[name] = (mt, sdt, ms, sds, rho)

    def probs(self, rng, name):
        n = len(self.reg)
        if name == "W0":
            return np.full(n, self.p0[0]), np.full(n, self.p0[1])
        z1, z2 = rng.standard_normal((2, n))
        if name == "W1":
            mt, st, ms, ss = self.nat
            return expit(mt + st * z1), expit(ms + ss * z2)
        mt, sdt, ms, sds, rho = self.parts["W3" if name == "W3" else "W2"]
        if name == "W3":
            z2 = rho * z1 + np.sqrt(1 - rho ** 2) * z2
        t, s = expit(mt + sdt * z1), expit(ms + sds * z2)
        if name == "WX":                       # 6% hospitals, ships, army units: nearly everyone votes, a bit more for the leader
            c = rng.random(n) < .06
            t = np.where(c, rng.uniform(.9, .995, n), t)
            s = np.where(c, expit(logit(s) + .8), s)
        return t, s

    def sample(self, rng, name):
        t, s = self.probs(rng, name)
        b = rng.binomial(self.reg, t)
        return b, rng.binomial(b, s)


# ---------------------------------------------------------------- planted tampering

TAMPERS = {"stuff": "extra ballots for the leader", "switch": "votes moved to the leader",
           "round": "results written up to round targets", "careful": "small stuffing plus small moves, no targets"}
ROUND = np.array([.70, .75, .80, .85, .90, .95])


def tamper(rng, kind, reg, ballots, lead, pick):
    """Change the stations where `pick` is True. Counts stay whole numbers and never exceed the voter roll."""
    ballots, lead = ballots.copy(), lead.copy()
    i = np.flatnonzero(pick)
    r, b, v = reg[i], ballots[i], lead[i]
    u = lambda lo, hi: rng.uniform(lo, hi, len(i))
    if kind == "stuff":
        add = np.minimum((u(.1, .3) * r).astype(np.int64), r - b)
        b, v = b + add, v + add
    elif kind == "switch":
        v = v + (u(.2, .5) * (b - v)).astype(np.int64)
    elif kind == "careful":
        add = np.minimum((u(.03, .12) * r).astype(np.int64), r - b)
        b, v = b + add, v + add
        v = v + (u(0, .2) * (b - v)).astype(np.int64)
    elif kind == "round":
        def target(x):
            k = np.minimum(np.searchsorted(ROUND, x) + rng.integers(0, 3, len(i)), len(ROUND) - 1)
            return ROUND[k]
        nb = np.maximum(np.round(r * target(b / r)).astype(np.int64), b)
        nb = np.minimum(nb, r)
        v = np.maximum(np.round(nb * target(v / np.maximum(b, 1))).astype(np.int64), v)
        b, v = nb, np.minimum(v, nb)
    else:
        raise ValueError(kind)
    ballots[i], lead[i] = b, v
    return ballots, lead


def region_examples(worlds, rng, world_names, kinds, n_elections, regions, K=5):
    """Simulate whole elections; in each, about half the regions get one kind of tampering on a random fraction of stations.
    One row per (election, region): detector statistics, label and how it was made. Only `regions` are kept."""
    G = worlds.g.max() + 1
    rows = []
    for e in range(n_elections):
        w = world_names[e % len(world_names)]
        b, v = worlds.sample(rng, w)
        kind = np.where(rng.random(G) < .5, rng.choice(kinds, G), "none")
        f = np.where(kind == "none", 0.0, rng.uniform(.05, .5, G))
        chosen = rng.random(len(b)) < f[worlds.g]
        b0, v0 = b.copy(), v.copy()
        for k in kinds:
            b, v = tamper(rng, k, worlds.reg, b, v, chosen & (kind[worlds.g] == k))
        # the label and the share come from what really changed: a small region can have no station picked,
        # and a picked station can already sit at the ceiling
        changed = np.bincount(worlds.g, weights=((b != b0) | (v != v0)).astype(float), minlength=G)
        kind = np.where(changed > 0, kind, "none")
        f = changed / np.maximum(np.bincount(worlds.g, minlength=G), 1)
        tab = detect(rng, worlds.reg, b, v, worlds.g, G, K)
        tab = tab.assign(region=np.arange(G), election=e, world=w, kind=kind, frac=f,
                         stations=np.bincount(worlds.g, minlength=G),
                         size=pd.Series(worlds.reg).groupby(worlds.g).median().values)
        rows.append(tab[tab.region.isin(regions)])
    out = pd.concat(rows, ignore_index=True)
    out["tampered"] = (out.kind != "none").astype(int)
    return out


FEATURES = NAMES + ["stations", "size"]
