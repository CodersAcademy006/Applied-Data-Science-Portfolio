"""How far do the headline model numbers move when only the random seeds change? Writes reports/seeds.json.
Repeats the simulation, training, alarm level and exam of notebooks 02 and 03 five times with new seeds."""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "src")]
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from evalkit import threshold
from lib import FEATURES, Worlds, detect, load, region_examples

d = load(); W = Worlds(d); G = d.g.max() + 1
dev_regions, exam_regions = sorted(d.g[~d.exam].unique()), sorted(d.g[d.exam].unique())
runs = []
for seed in range(1, 6):
    dev = region_examples(W, np.random.default_rng(100 + seed), ["W0", "W1", "W2", "W3"], ["stuff", "switch", "round"], 96, dev_regions)
    ex = region_examples(W, np.random.default_rng(200 + seed), ["W0", "W1", "W2", "W3", "WX"], ["stuff", "switch", "round", "careful"], 100, exam_regions)
    forest = lambda: RandomForestClassifier(150, min_samples_leaf=5, n_jobs=1, random_state=seed)

    def alarm(t):
        p = np.zeros(len(t))
        for tr, te in GroupKFold(3).split(t, t.tampered, t.region):
            p[te] = forest().fit(t[FEATURES].iloc[tr], t.tampered.iloc[tr]).predict_proba(t[FEATURES].iloc[te])[:, 1]
        return threshold(t.tampered, p)

    T, model = alarm(dev), forest().fit(dev[FEATURES], dev.tampered)
    flag = model.predict_proba(ex[FEATURES])[:, 1] > T
    real = detect(np.random.default_rng(300 + seed), W.reg, d.ballots.values, d.putin.values, W.g, G, K=40)
    real["stations"] = np.bincount(d.g, minlength=G); real["size"] = d.groupby("g").registered_voters.median().values
    rest = dev[dev.world != "W3"].reset_index(drop=True); w3 = dev[(dev.world == "W3") & (dev.tampered == 0)]
    left_out = forest().fit(rest[FEATURES], rest.tampered).predict_proba(w3[FEATURES])[:, 1] > alarm(rest)
    runs.append({"seed": seed,
                 "exam detection": float(flag[ex.tampered == 1].mean()),
                 "exam false alarm": float(flag[ex.tampered == 0].mean()),
                 "false alarm in unseen world WX": float(flag[(ex.world == "WX").values & (ex.tampered == 0).values].mean()),
                 "false alarm on W3 when trained without it": float(left_out.mean()),
                 "real regions above alarm level": int((model.predict_proba(real[FEATURES])[:, 1] > T).sum())})
    print(runs[-1], flush=True)
    (HERE / "reports" / "seeds.json").write_text(json.dumps(runs, indent=1))
