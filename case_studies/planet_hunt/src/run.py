"""The heavy part, resumable: every star and every planted planet writes its own small file under data/runs/.

  python src/run.py                 do everything still missing
  python src/run.py --seconds 480   work for about eight minutes, exit code 3 if anything is left
Three jobs, all through the same code: real light curves, the same curves flipped upside down (the control),
and curves with a planted planet. Nothing here opens data/sealed/."""
import json, sys, time, zlib
import numpy as np
import pandas as pd
from data import DATA, stars, raw, prepare, bin_series, scale
from search import best_signal, in_transit, P_MIN, P_MAX
from vet import features, rotation
from inject import model

RUNS = DATA / "runs"
INJECT_PER_STAR = 3
MORE_IF_SNR = 9.0  # search again, with the found dips cut out, while the last find was at least this strong


def search_star(d_raw, star, invert=False, max_signals=3, stop=None, method="median", window=2.0):
    d = prepare(d_raw, method, window, invert=invert)
    rot = rotation(d_raw)
    t, y, w = bin_series(d["t"], d["y"], d["w"])
    noise = scale(y)
    live = np.ones(len(t), bool)
    signals, curve = [], None
    for k in range(max_signals):
        s = best_signal(t[live], y[live], w[live], keep_curve=(k == 0))
        curve = s.pop("curve", curve)
        s = {key: float(v) for key, v in s.items()}
        s.update(features(d, d_raw, s, star, rot))
        signals.append(s)
        if s["snr"] < MORE_IF_SNR or (stop and stop(s)):
            break
        live &= ~in_transit(t, s["period"], s["t0"], s["duration"], 2.0)
    return {"signals": signals, "noise": float(noise), "n_points": int(len(t)), "baseline": float(t[-1] - t[0])}, curve


def matches(s, truth):
    """Same period (within 0.5%) and a transit middle within one transit length."""
    off = (s["t0"] - truth["t0"] + truth["period"] / 2) % truth["period"] - truth["period"] / 2
    return abs(s["period"] / truth["period"] - 1) < 0.005 and abs(off) < max(s["duration"], 0.1)


def injection(kepid, k, star, method="median", window=2.0, max_signals=3):
    rng = np.random.default_rng([kepid, k])
    d = raw(kepid)
    truth = {"period": float(np.exp(rng.uniform(np.log(P_MIN), np.log(P_MAX)))),
             "rp": float(np.exp(rng.uniform(np.log(0.6), np.log(6.0)))), "b": float(rng.uniform(0, 0.9))}
    truth["t0"] = float(d["t"][0] + rng.uniform(0, truth["period"]))
    dip = model(d["t"], truth["period"], truth["t0"], truth["rp"], truth["b"], star["mass"], star["radius"])
    d["flux"] = (1 + d["flux"]) * (1 + dip) - 1

    out, _ = search_star(d, star, max_signals=max_signals, stop=lambda s: matches(s, truth), method=method, window=window)
    truth.update(true_depth=float(-dip.min()), points_in=int((dip < 0).sum()))
    hit = [i for i, s in enumerate(out["signals"]) if matches(s, truth)]
    return {"kepid": kepid, "k": k, "truth": truth, "found_at": hit[0] if hit else None, **out}


# other ways of removing slow changes, tried on the first planted planet of some development stars
DETRENDERS = [("none", 0.0), ("median", 1.0), ("median", 4.0), ("spline", 1.5)]
DETREND_STARS = 40


def jobs():
    table = stars().set_index("kepid")
    hosts = pd.read_csv(DATA / "inject_hosts.csv")
    out = [("real", int(k), 0) for k in table.index]
    out += [("inverted", int(k), 0) for k in hosts.kepid]
    out += [("injected", int(k), i) for i in range(INJECT_PER_STAR) for k in hosts.kepid]
    dev = sorted(hosts.kepid[hosts.split == "development"])[:DETREND_STARS]
    out += [("detrend", int(k), i) for i in range(len(DETRENDERS)) for k in dev]
    # spread the jobs evenly so a partial run is already usable
    out.sort(key=lambda j: zlib.crc32(f"{j[0]} {j[1]} {j[2]}".encode()))
    return table, out


def path(kind, kepid, k):
    return RUNS / kind / (f"{kepid}_{k}.json" if kind in ("injected", "detrend") else f"{kepid}.json")


def run(seconds=None, verbose=True):
    table, todo = jobs()
    for kind in ("real", "inverted", "injected", "detrend"):
        (RUNS / kind).mkdir(parents=True, exist_ok=True)
    todo = [j for j in todo if not path(*j).exists()]
    ready = [j for j in todo if (DATA / "lc" / f"{j[1]}.npz").exists()]
    waiting, todo = len(todo) - len(ready), ready  # still downloading
    start, done = time.time(), 0
    for kind, kepid, k in todo:
        if seconds and time.time() - start > seconds:
            break
        star = table.loc[kepid].to_dict()
        if kind == "injected":
            res = injection(kepid, k, star)
        elif kind == "detrend":
            method, window = DETRENDERS[k]
            res = injection(kepid, 0, star, method, window, max_signals=1)
            res.update(k=k, method=method, window=window)
        else:
            res, curve = search_star(raw(kepid), star, invert=(kind == "inverted"))
            res["kepid"] = kepid
            if kind == "real":
                np.savez_compressed(RUNS / kind / f"{kepid}_curve.npz", period=curve[0], snr=curve[1])
        p = path(kind, kepid, k)
        p.with_suffix(".tmp").write_text(json.dumps(res))
        p.with_suffix(".tmp").rename(p)
        done += 1
    left = len(todo) - done + waiting
    if verbose:
        print(f"{done} jobs in {time.time()-start:.0f} s, {left} left", flush=True)
    return left


def load(kind):
    """All finished results of one kind, one row per signal."""
    rows = []
    for p in sorted((RUNS / kind).glob("*.json")):
        r = json.loads(p.read_text())
        meta = {"kepid": r["kepid"], "noise": r["noise"], "n_points": r["n_points"], "baseline": r["baseline"]}
        if kind == "detrend":
            meta.update(method=r["method"], window=r["window"])
        if kind in ("injected", "detrend"):
            meta.update(k=r["k"], found_at=r["found_at"], **{"true_" + a if not a.startswith("true_") else a: b for a, b in r["truth"].items()})
        for i, s in enumerate(r["signals"]):
            rows.append({**meta, "rank": i, **s})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sec = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else None
    sys.exit(3 if run(sec) else 0)
