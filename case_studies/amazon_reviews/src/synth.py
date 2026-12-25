"""Tiny made-up review table with the same columns and the same quirks as Amazon Fine Food Reviews.
Used only for smoke runs on the Mac (the real file is 300 MB and is read on Kaggle). Quirks built in:
skewed stars, one review posted under several products, heavy users with their own phrases, star drift over years,
sarcastic and mixed reviews, html tags, votes that grow with age."""
import numpy as np
import pandas as pd

POS = "great love loved delicious perfect excellent amazing tasty fresh wonderful best favorite yummy good nice".split()
NEG = "terrible awful disgusting worst stale horrible bland bitter waste gross rancid bad disappointed spoiled".split()
NEUT = "box bag coffee tea chips sauce taste flavor price shipping order package dog treats snack cereal bought arrived store day time one".split()
FLIP = ["would not buy again", "do not recommend", "waste of money", "never again"]


def make(n=20000, seed=0):
    r = np.random.default_rng(seed)
    n_users, n_prod = max(n // 4, 50), max(n // 20, 20)
    user_w = r.pareto(1.2, n_users) + 1; user_w /= user_w.sum()
    user_bias = r.normal(0, .6, n_users)
    user_sig = [" ".join(r.choice(NEUT, 2)) + f" u{u}" for u in range(n_users)]
    t0, t1 = pd.Timestamp("2004-01-01"), pd.Timestamp("2012-10-01")
    rows = []
    while len(rows) < n:
        u = int(r.choice(n_users, p=user_w)); d = t0 + (t1 - t0) * float(r.beta(3, 1.2))
        year_shift = (d.year - 2004) * .08
        z = r.normal(1.3 + user_bias[u] + year_shift, 1.2)
        star = int(np.clip(np.round(z + 1.8), 1, 5)) if r.random() < .8 else int(r.choice([1, 2, 3, 4, 5], p=[.2, .08, .08, .14, .5]))
        pos_p = {1: .08, 2: .2, 3: .5, 4: .75, 5: .9}[star]
        k = int(np.clip(r.lognormal(3.5, .7), 6, 300))
        words = [str(r.choice(POS)) if r.random() < .12 and r.random() < pos_p else str(r.choice(NEG)) if r.random() < .12 else str(r.choice(NEUT)) for _ in range(k)]
        if star <= 2 and r.random() < .15: words[:0] = ["great", "idea", "but"]          # sarcastic or mixed
        if star <= 2 and r.random() < .2: words += list(r.choice(FLIP).split())            # flip phrase
        if r.random() < .5: words.insert(int(r.integers(0, len(words))), user_sig[u])      # user signature
        text = " ".join(words).capitalize() + ("!" * int(r.integers(1, 4)) if r.random() < .15 + .08 * (star == 5) else ".")
        if r.random() < .1: text = text.replace(" ", "<br />", 1)
        if r.random() < .03: text = text.upper()
        age = (t1 - d).days
        den = int(r.poisson(max(0.0, .3 + age / 900 + k / 120))) if r.random() < .5 else 0
        num = int(r.binomial(den, np.clip(.45 + .1 * np.log1p(k) / 3 + r.normal(0, .08), .05, .95))) if den else 0
        summ = " ".join(r.choice(POS if star >= 4 else NEG, 2))
        prods = r.choice(n_prod, 1 + (3 if r.random() < .1 else 0), replace=False)       # same review under several products
        for p in prods:
            rows.append((f"B{int(p):06d}", f"U{u:06d}", num, den, star, int(d.timestamp()), summ, text))
    df = pd.DataFrame(rows[:n], columns=["item", "user", "h_num", "h_den", "score", "time", "summary", "text"])
    df.insert(0, "id", np.arange(1, len(df) + 1))
    return df
