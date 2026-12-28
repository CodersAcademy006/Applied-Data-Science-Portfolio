"""Scripted attacker for the red team versus blue team loop.

The attacker sees only the filter's spam score (it can ask for the score of any text). It rewrites a spam message one small edit at a time,
always keeping the edit that lowers the score most, and stops when the score is under the flag threshold or the edit budget is used up.

Rule that keeps the message a working spam: phone numbers, short codes and links are never deleted, only spaced out.
"""
import re
import numpy as np

SYN = {"free": ["complimentary", "gratis", "no charge"], "claim": ["collect", "redeem"], "prize": ["gift", "reward"], "win": ["get", "earn"], "won": ["earned", "received"],
       "urgent": ["important", "time sensitive"], "call": ["ring", "dial", "phone"], "text": ["message", "send"], "txt": ["msg", "send"], "reply": ["respond", "answer"],
       "cash": ["money", "funds"], "offer": ["deal", "special"], "congratulations": ["well done", "great news"], "mobile": ["phone", "cell"], "stop": ["end", "quit"],
       "now": ["today", "soon"], "customer": ["client"], "service": ["support"], "awarded": ["given", "granted"], "selected": ["chosen", "picked"], "holiday": ["trip", "break"]}
VOW = "aeiou"
OPS = ["swap", "leet", "dot", "stretch", "space letters", "space digits", "delete", "filler"]


def _tok_core(t):
    m = re.match(r"^(\W*)(.*?)(\W*)$", t, re.S); return m.group(1), m.group(2), m.group(3)


def edits_for(tokens, i, fillers, rs):
    """All single edits of token i as (op, new_token_list)."""
    out = []; pre, core, post = _tok_core(tokens[i]); low = core.lower()
    def put(op, new):
        out.append((op, tokens[:i] + [pre + new + post] + tokens[i + 1:]))
    if low in SYN:
        for s in SYN[low]: put("swap", s)
    if core.isalpha() and len(core) >= 3:
        v = [j for j, c in enumerate(core) if c.lower() in VOW]
        if v:
            j = v[rs.randint(len(v))]; put("leet", core[:j] + {"a": "4", "e": "3", "i": "1", "o": "0", "u": "v"}[core[j].lower()] + core[j + 1:])
        put("dot", core[:len(core) // 2] + "." + core[len(core) // 2:]); put("stretch", core + core[-1] * 2)
        put("space letters", " ".join(core))
        out.append(("delete", tokens[:i] + tokens[i + 1:]))
    if re.search(r"\d{5,}", core):
        put("space digits", re.sub(r"\d", lambda m: m.group(0) + " ", core).strip())
    return out


def attack(texts, score_fn, thr, fillers, max_edits=6, n_cand=30, seed=0):
    """Greedy attack on a list of spam texts. Returns a list of dicts: text, success, n_edits, ops, scores (trajectory)."""
    rs = np.random.RandomState(seed)
    cur = [t.split() for t in texts]; ops = [[] for _ in texts]
    sc = [list(score_fn(texts))]; scores = [[s] for s in sc[0]]
    done = [s < thr for s in sc[0]]; best_s = list(sc[0])
    for step in range(max_edits):
        cand, owner, cop = [], [], []
        for i, tok in enumerate(cur):
            if done[i] or not tok: continue
            pool = []
            for p in range(len(tok)): pool += edits_for(tok, p, fillers, rs)
            for f in fillers[:12]: pool.append(("filler", tok + [f]))
            if len(pool) > n_cand: pool = [pool[j] for j in rs.choice(len(pool), n_cand, replace=False)]
            for op, new in pool: cand.append(" ".join(new)); owner.append(i); cop.append((op, new))
        if not cand: break
        cs = np.asarray(score_fn(cand)); owner = np.array(owner)
        for i in np.unique(owner):
            m = np.where(owner == i)[0]; j = m[cs[m].argmin()]
            if cs[j] < best_s[i] - 1e-9:
                cur[i] = cop[j][1]; ops[i].append(cop[j][0]); best_s[i] = float(cs[j])
            else:
                done[i] = True
            scores[i].append(best_s[i])
            if best_s[i] < thr: done[i] = True
    return [dict(text=" ".join(cur[i]), success=bool(best_s[i] < thr), n_edits=len(ops[i]), ops=ops[i], scores=scores[i]) for i in range(len(texts))]


def random_edits(texts, n_edits, fillers, seed=0):
    """Control: the same number of edits, picked at random (no score feedback)."""
    rs = np.random.RandomState(seed); out = []
    for t, n in zip(texts, n_edits):
        tok = t.split()
        for _ in range(int(n)):
            if not tok: break
            p = rs.randint(len(tok)); e = edits_for(tok, p, fillers, rs)
            if e and rs.rand() < .8: tok = e[rs.randint(len(e))][1]
            else: tok = tok + [fillers[rs.randint(len(fillers))]]
        out.append(" ".join(tok))
    return out
