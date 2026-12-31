# %% [markdown]
# # SMS spam, part 4: red team against blue team
#
# The usual spam notebook trains a filter once and reports one score. Real spammers see which messages get through and change their wording. So here a scripted **red team** (the attacker) and a **blue team** (the filter) play several rounds:
# 1. **Red.** For each spam message the attacker tries small edits, always keeping the edit that lowers the filter's spam score most, until the message slips under the flag threshold or the edit budget (6 edits) is used up. The attacker only sees the score, never the model inside.
# 2. **Blue.** The filter is retrained on the original training data plus the rewritten spam from the attacker, and the flag threshold is reset so that real messages are still blocked about 1% of the time.
# 3. Repeat for 5 rounds and track: how often the attack succeeds, how many edits it needs, how many real messages get blocked, and how much clean spam is still caught.
#
# **Edits the attacker may use** (all keep the message readable to a human): swap a spam word for a synonym ('free' to 'complimentary'), swap a vowel for a digit, put a dot inside a word, stretch a word ('freeee'), space out the letters of a word, space out the digits of a phone number, delete a harmless word, or add a friendly filler word (taken from the most common real-message words). **The attacker may not delete phone numbers, short codes or links, because a spam message without them no longer works.**
#
# **Control.** A second filter is retrained on the same number of edits made at random, with no feedback from the score. If the red-team loop helps more than random edits, the feedback matters.
#
# **Fair test.** Everything here uses practice data only (the sealed exam stays sealed for part 3). Practice clusters are split four ways: *train* (60%), *cal* (15%, sets the threshold from real messages only), *pool* (10%, the spam the attacker rewrites to feed the blue team) and *fresh* (15%, spam the blue team never sees in any form; the attacker attacks it every round to measure success). The 48 hand-written attack messages from part 3 are also scored every round and are never used for training.
#
# Glossary: **Attack success** = share of fresh spam that ends below the flag threshold after the attacker has tried (including messages that were already below it). **Edit budget** = most edits per message. **Filler word** = a common word from real messages added to dilute spam words.

# %%
import sys, pathlib, warnings, re
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.base import clone
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, wilson, Results, NJOBS
import models as M, attack as A, redteam as RT
from data import load, split_exam, prep, pct, SEED
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
HAM, SPAM = "#5c7c8a", "#c0504d"; ARMC = {"red-team retraining": "#c0504d", "random-edit retraining": "#8a8a8a"}
d = load(); dev_i, _never = split_exam(d); dv = d.iloc[dev_i].reset_index(drop=True); del _never
rs = np.random.RandomState(SEED + 1); role_of = rs.choice(["train", "cal", "pool", "fresh"], size=dv.cluster.max() + 1, p=[.6, .15, .1, .15]); dv["role"] = role_of[dv.cluster]
tr, ca = dv[dv.role == "train"], dv[dv.role == "cal"]; pool = dv[(dv.role == "pool") & (dv.y == 1)].text.tolist()
fr_s = dv[(dv.role == "fresh") & (dv.y == 1)].text.tolist(); fr_h = dv[(dv.role == "fresh") & (dv.y == 0)].text.tolist()
hw = pd.DataFrame(A.handwritten(), columns=["habit", "y", "text"])
if SMOKE: pool, fr_s = pool[:20], fr_s[:25]
BUDGET, EDITS, ROUNDS, NC = .01, 6, 5, 30
main = R.get("main model", "Logistic regression (letters)")
BLUES = list(dict.fromkeys([main, "Logistic regression"]))
zoo = M.zoo(NJOBS)
# filler words: the most ham-leaning plain words in the training split
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(binary=True, min_df=15, token_pattern=r"[a-z]{3,}", lowercase=True); Bm = cv.fit_transform(tr.text); vv = np.array(cv.get_feature_names_out())
a_ = np.asarray(Bm[(tr.y == 1).values].sum(0)).ravel(); b_ = np.asarray(Bm[(tr.y == 0).values].sum(0)).ravel()
lo = np.log((b_ + .5) / ((tr.y == 0).sum() + 1)) - np.log((a_ + .5) / ((tr.y == 1).sum() + 1)); FILL = [w for w in vv[np.argsort(-lo)] if w not in ("the",)][:15]
R["red team: filler words"] = FILL; R["red team: split sizes (train, cal, pool spam, fresh spam, fresh real)"] = [len(tr), len(ca), len(pool), len(fr_s), len(fr_h)]
print("smoke run" if SMOKE else "full run", "| train", len(tr), "| pool spam", len(pool), "| fresh spam", len(fr_s), "| fresh real", len(fr_h), "| blues", BLUES, "| fillers", FILL[:6])

# %% [markdown]
# ## 1. The attacker's tool box
# One real spam message from the fresh set, with each kind of edit applied to one word, so you can see what the attacker can do.

# %%
ex_msg = next((t for t in fr_s + pool if re.search(r"\d{5,}", t) and re.search(r"(?i)\b(free|call|claim|prize|win)\b", t)), fr_s[0])
tok = ex_msg.split(); rows = []; rs0 = np.random.RandomState(0)
for op in RT.OPS:
    for i in range(len(tok)):
        hit = [new for o, new in (RT.edits_for(tok, i, FILL, rs0) if op != "filler" else [("filler", tok + [FILL[0]])]) if o == op]
        if hit: rows.append((op, " ".join(tok)[:60], " ".join(hit[0])[:60] if op != "filler" else " ".join(hit[0])[-60:])); break
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off")
t_ = ax.table(cellText=[[a, b + "...", c + ("" if op == "filler" else "...")] for (a, b, c), op in zip(rows, [r[0] for r in rows])], colLabels=["edit", "message start before", "message (or its end for filler) after"], loc="center", cellLoc="left", colWidths=[.12, .44, .44]); t_.auto_set_font_size(False); t_.set_fontsize(7); t_.scale(1, 1.35)
rep.fig(fig, "attack_toolbox", f"The {len(rows)} kinds of single edit the attacker can try, shown on one real spam message. The attacker tries up to {NC} random candidate edits per step and keeps the one that lowers the filter's score the most.", "9. Red team vs blue team")

# %% [markdown]
# ## 2. Round 0: one attack, step by step
# The blue team at round 0 is trained on the training split only. Each line below is one fresh spam message; the y axis is the filter's spam score after each edit, and the dashed line is the flag threshold.

# %%
def make_blue(name, extra=()):
    X = pd.concat([tr.text, pd.Series(list(extra), dtype=object)], ignore_index=True); y = np.r_[tr.y.values, np.ones(len(extra), int)]
    m = clone(zoo[name]).fit(X, y); pc = M.score(m, ca.text); thr = M.threshold_for_block_rate(ca.y.values, pc, BUDGET); return m, thr
def sf(m): return lambda x: M.score(m, list(x))
b0 = {n: make_blue(n) for n in BLUES}; m0, th0 = b0[main]
res0 = {n: RT.attack(fr_s, sf(b0[n][0]), b0[n][1], FILL, EDITS, NC, seed=1) for n in BLUES}
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for r_ in res0[main][:14]: ax.plot(range(len(r_["scores"])), r_["scores"], color=SPAM if r_["success"] else "#9aa5ab", alpha=.8)
ax.axhline(th0, color="k", ls="--"); ax.set_xlabel("edits made"); ax.set_ylabel("spam score of the message"); ax.set_ylim(0, 1.02)
s0 = {n: np.mean([r_["success"] for r_ in res0[n]]) for n in BLUES}; R["round 0: attack success"] = {n: float(v) for n, v in s0.items()}
rep.fig(fig, "attack_paths", f"Score of 14 fresh spam messages after each edit against {main} at round 0 (red lines end under the threshold {th0:.2f}; grey lines never got there). Over all {len(fr_s)} fresh spam messages the attacker succeeds on {pct(s0[main])}.", "9. Red team vs blue team")

# %%
def success_at(res, k): return np.mean([min(r_["scores"][:k + 1]) < thr_ for r_, thr_ in res])
fig, ax = plt.subplots(figsize=(7.5, 4))
for n in BLUES:
    ax.plot(range(EDITS + 1), [np.mean([min(r_["scores"][:k + 1]) < b0[n][1] for r_ in res0[n]]) for k in range(EDITS + 1)], "o-", label=n)
ax.set_xlabel("edit budget (most edits allowed per message)"); ax.set_ylabel("fresh spam that gets through"); ax.legend(fontsize=8); ax.set_ylim(0, 1.02)
s_by = {n: [float(np.mean([min(r_["scores"][:k + 1]) < b0[n][1] for r_ in res0[n]])) for k in range(EDITS + 1)] for n in BLUES}; R["round 0: success by edit budget"] = s_by
rep.fig(fig, "success_by_budget", f"Share of fresh spam that gets through the round-0 filter as the attacker is allowed more edits. With no edits {pct(s_by[main][0])} gets through ({main}); with {EDITS} edits {pct(s_by[main][-1])}.", "9. Red team vs blue team")

# %% [markdown]
# ## 3. The loop
# Each round: measure (attack the fresh spam, score clean fresh messages, score the 48 hand-written attack messages), then let the red team rewrite the pool spam against the current filter and retrain. The control arm gets the same number of edits per message but chosen at random.

# %%
def measure(m, thr, seed):
    r = RT.attack(fr_s, sf(m), thr, FILL, EDITS, NC, seed=seed)
    pf = M.score(m, fr_h); ph = M.score(m, hw.text); sp_ = hw.y.values == 1
    ops = [o for x in r for o in x["ops"]] if r else []
    return dict(success=np.mean([x["success"] for x in r]), edits=np.mean([x["n_edits"] for x in r if x["success"] and x["n_edits"] > 0] or [np.nan]),
                easy=np.mean([x["success"] and x["n_edits"] <= 2 for x in r]), clean_catch=float((M.score(m, fr_s) >= thr).mean()), fresh_block=float((pf >= thr).mean()),
                hand_catch=float((ph[sp_] >= thr).mean()), hard_block=float((ph[~sp_] >= thr).mean()), thr=thr, ops={o: ops.count(o) for o in RT.OPS},
                cost=1000 * (10 * (pf >= thr).sum() + 1 * np.mean([x["success"] for x in r]) * len(fr_s)) / (len(fr_s) + len(fr_h)))
LOG = {}; FINAL = {}
with stage("red vs blue loop", 1500):
    for n in BLUES:
        for arm in ARMC:
            LOG[(n, arm)] = []
        extra = {arm: [] for arm in ARMC}; models = {arm: b0[n] for arm in ARMC}
        for r in range(ROUNDS + 1):
            for arm in ARMC: LOG[(n, arm)].append(measure(models[arm][0], models[arm][1], seed=100 + r))
            if r == ROUNDS: break
            adv = RT.attack(pool, sf(models["red-team retraining"][0]), models["red-team retraining"][1], FILL, EDITS, NC, seed=200 + r)
            extra["red-team retraining"] += [x["text"] for x in adv]
            extra["random-edit retraining"] += RT.random_edits(pool, [x["n_edits"] for x in adv], FILL, seed=300 + r)
            for arm in ARMC: models[arm] = make_blue(n, extra[arm])
        FINAL[n] = {arm: models[arm][0] for arm in ARMC}; FINAL[(n, "adv_examples")] = adv
R["red team: rounds"] = ROUNDS; R["red team: edit budget"] = EDITS
for (n, arm), L_ in LOG.items(): R[f"red team: {n} | {arm}"] = {k: [float(x[k]) for x in L_] for k in ("success", "edits", "easy", "clean_catch", "fresh_block", "hand_catch", "hard_block", "thr", "cost")}

# %%
rd = list(range(ROUNDS + 1))
def lines(key, ylab, name, cap, sec, ylim=None):
    fig, axs = plt.subplots(1, len(BLUES), figsize=(5.8 * len(BLUES), 3.8), sharey=True); axs = np.atleast_1d(axs)
    for ax, n in zip(axs, BLUES):
        for arm, c in ARMC.items(): ax.plot(rd, [x[key] for x in LOG[(n, arm)]], "o-", color=c, label=arm)
        ax.set_title(n, fontsize=9); ax.set_xlabel("round (0 = filter before any attack)"); ax.set_xticks(rd)
        if ylim: ax.set_ylim(*ylim)
    axs[0].set_ylabel(ylab); axs[0].legend(fontsize=8); return fig
fig = lines("success", "fresh spam that gets through after attack", "success", "", "", (0, 1.02))
a = {n: [x["success"] for x in LOG[(n, "red-team retraining")]] for n in BLUES}; b = {n: [x["success"] for x in LOG[(n, "random-edit retraining")]] for n in BLUES}
rep.fig(fig, "success_by_round", f"Attack success per round on fresh spam. {main}: {pct(a[main][0])} at round 0 to {pct(a[main][-1])} at round {ROUNDS} with red-team retraining, and to {pct(b[main][-1])} with random-edit retraining.", "9. Red team vs blue team")
better = {n: b[n][-1] - a[n][-1] for n in BLUES}
verdict("retraining on the attacker's own rewrites cuts attack success more than retraining on random edits", all(v > .05 for v in better.values()), "round-%d success, random minus red-team: " % ROUNDS + ", ".join(f"{n} {100*v:+.1f} points" for n, v in better.items()) + ".")

# %%
fig = lines("fresh_block", "fresh real messages blocked", "", "", "")
fb = {n: [x["fresh_block"] for x in LOG[(n, "red-team retraining")]] for n in BLUES}
rep.fig(fig, "false_blocks_by_round", f"Real messages blocked per round (fresh real messages, threshold reset each round for a 1% budget on the cal split). {main}: {pct(fb[main][0])} at round 0 and {pct(fb[main][-1])} at round {ROUNDS}.", "9. Red team vs blue team")

# %%
fig = lines("hard_block", "hard hand-written real messages blocked", "", "", "")
hb = {n: [x["hard_block"] for x in LOG[(n, "red-team retraining")]] for n in BLUES}
rep.fig(fig, "hard_real_by_round", f"The 28 hard hand-written real messages (friend's phone number, shouting, bank texts) blocked per round. {main}: {int(round(hb[main][0]*28))} of 28 at round 0 and {int(round(hb[main][-1]*28))} of 28 at round {ROUNDS}. Each message is 3.6 points.", "9. Red team vs blue team")

# %%
fig = lines("clean_catch", "clean fresh spam caught (no attack)", "", "", "", (0, 1.02))
cc = {n: [x["clean_catch"] for x in LOG[(n, "red-team retraining")]] for n in BLUES}
rep.fig(fig, "clean_catch_by_round", f"Catch rate on fresh spam with no rewriting. {main}: {pct(cc[main][0])} at round 0 and {pct(cc[main][-1])} at round {ROUNDS}. This is the price check: hardening is no use if clean spam starts slipping through.", "9. Red team vs blue team")

# %%
fig = lines("hand_catch", "hand-written attack spam caught", "", "", "", (0, 1.02))
hc = {n: [x["hand_catch"] for x in LOG[(n, "red-team retraining")]] for n in BLUES}; hcr = {n: [x["hand_catch"] for x in LOG[(n, "random-edit retraining")]] for n in BLUES}
rep.fig(fig, "hand_written_by_round", f"The 48 hand-written attack messages, never used in training or by the attacker's search. {main}: {pct(hc[main][0])} caught at round 0, {pct(hc[main][-1])} at round {ROUNDS} (random-edit control {pct(hcr[main][-1])}). A rise here means the loop learned something that carries over to wording the attacker never tried.", "9. Red team vs blue team")

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for n in BLUES:
    axs[0].plot(rd, [x["edits"] for x in LOG[(n, "red-team retraining")]], "o-", label=n); axs[1].plot(rd, [x["easy"] for x in LOG[(n, "red-team retraining")]], "o-", label=n)
axs[0].set_ylabel("mean edits needed (messages the attacker beat)"); axs[1].set_ylabel("fresh spam beaten with 2 edits or fewer"); axs[0].legend(fontsize=8)
for ax in axs: ax.set_xlabel("round"); ax.set_xticks(rd)
ed = {n: [x["edits"] for x in LOG[(n, "red-team retraining")]] for n in BLUES}
rep.fig(fig, "edits_needed", f"How hard the attacker has to work. {main}: {np.nan_to_num(ed[main][0]):.1f} edits on average at round 0 against {np.nan_to_num(ed[main][-1]):.1f} at round {ROUNDS} (a blank point means the attacker won on no message). Right: share of fresh spam beaten cheaply.", "9. Red team vs blue team")

# %%
fig, axs = plt.subplots(1, len(BLUES), figsize=(5.8 * len(BLUES), 3.9), sharey=True); axs = np.atleast_1d(axs); bot = None
for ax, n in zip(axs, BLUES):
    M_ = np.array([[x["ops"][o] for o in RT.OPS] for x in LOG[(n, "red-team retraining")]], float); sh = M_ / np.maximum(M_.sum(1, keepdims=True), 1); bot = np.zeros(len(rd))
    for j, o in enumerate(RT.OPS): ax.bar(rd, sh[:, j], bottom=bot, label=o); bot += sh[:, j]
    ax.set_title(n, fontsize=9); ax.set_xlabel("round"); ax.set_xticks(rd)
axs[0].set_ylabel("share of the attacker's chosen edits"); axs[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
top_ops = {n: [dict(zip(RT.OPS, x["ops"].values())) for x in LOG[(n, "red-team retraining")]] for n in BLUES}
f_ = lambda o, r_: top_ops[main][r_][o] / max(sum(top_ops[main][r_].values()), 1)
big0 = max(RT.OPS, key=lambda o: f_(o, 0)); bigL = max(RT.OPS, key=lambda o: f_(o, ROUNDS))
R["red team: most used edit at round 0 and last round"] = [big0, bigL]
rep.fig(fig, "edit_mix_by_round", f"Which edits the attacker picks (all attacked messages, edits used). For {main} the most used edit is '{big0}' ({pct(f_(big0,0))}) at round 0 and '{bigL}' ({pct(f_(bigL,ROUNDS))}) at round {ROUNDS}" + ("; the attacker's favourite edit changed between the first and last round." if big0 != bigL else "; the attacker's favourite edit stayed the same."), "9. Red team vs blue team")

# %%
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained"); w = .38; k_ = [("success", "attack success (lower is better)"), ("clean_catch", "clean spam caught"), ("hand_catch", "hand-written spam caught"), ("fresh_block", "real messages blocked")]
for ax, (k, t) in zip(axs, k_):
    for j, (arm, c) in enumerate(ARMC.items()): ax.bar([0 + (j - .5) * w, 1 + (j - .5) * w], [LOG[(main, arm)][0][k], LOG[(main, arm)][-1][k]], w, color=c, label=arm)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["round 0", f"round {ROUNDS}"]); ax.set_title(t, fontsize=8)
axs[0].legend(fontsize=7)
Lm, Lc = LOG[(main, "red-team retraining")], LOG[(main, "random-edit retraining")]
R["red team: scoreboard (main blue, round 0 / last round)"] = {"red-team": {k: [float(Lm[0][k]), float(Lm[-1][k])] for k, _ in k_}, "random edits": {k: [float(Lc[0][k]), float(Lc[-1][k])] for k, _ in k_}}
rep.fig(fig, "loop_scoreboard", f"Round 0 against round {ROUNDS} for {main}. Red-team retraining: attack success {pct(Lm[0]['success'])} to {pct(Lm[-1]['success'])}, clean catch {pct(Lm[0]['clean_catch'])} to {pct(Lm[-1]['clean_catch'])}, real blocked {pct(Lm[0]['fresh_block'])} to {pct(Lm[-1]['fresh_block'])}.", "9. Red team vs blue team")

# %% [markdown]
# ## 4. What did the blue team learn?
# For the word-based logistic regression I compare the weights of each word before the loop (round 0) and after it (round 5). A word whose weight rose is a word the attacker's rewrites taught the filter to treat as spam.

# %%
nm = "Logistic regression"; v0, c0 = b0[nm][0][0], b0[nm][0][1]; v1, c1 = FINAL[nm]["red-team retraining"][0], FINAL[nm]["red-team retraining"][1]
f0 = dict(zip(v0.get_feature_names_out(), c0.coef_[0])); f1 = dict(zip(v1.get_feature_names_out(), c1.coef_[0]))
com = [w for w in f0 if w in f1]; dl = pd.Series({w: f1[w] - f0[w] for w in com}).sort_values()
pick = list(dl.index[:10]) + list(dl.index[-10:])
fig, ax = plt.subplots(figsize=(8, 5.5)); ax.barh(pick, dl[pick], color=[HAM] * 10 + [SPAM] * 10); ax.set_xlabel("change in weight from round 0 to the last round (right = leans more spam)"); ax.tick_params(axis="y", labelsize=8)
n_fill = sum(any(f in w.split() for f in FILL) for w in dl.index[-10:]); R["red team: top-10 gains containing a filler word"] = int(n_fill)
R["red team: words with the biggest weight gain"] = list(dl.index[-8:][::-1]); R["red team: words with the biggest weight loss"] = list(dl.index[:8])
rep.fig(fig, "words_learned", f"Words the word-based logistic regression learned from the attacker's rewrites. Biggest gains: {', '.join(dl.index[-6:][::-1])}. Biggest losses: {', '.join(dl.index[:6])}. {n_fill} of the 10 biggest gains contain one of the attacker's filler words ({', '.join(FILL[:6])} ...), which the red team added to spam messages and which the filter therefore started to read as spam words.", "10. What blue learned")

# %%
adv = FINAL[main, "adv_examples"]; ok = [(o, x) for o, x in zip(pool, adv) if x["n_edits"] >= 3][:7]
fig, ax = plt.subplots(figsize=(11.5, 4)); ax.axis("off")
t_ = ax.table(cellText=[[o[:52] + "...", x["text"][:52] + "...", ", ".join(x["ops"][:4]), f"{x['scores'][0]:.2f} to {x['scores'][-1]:.2f}"] for o, x in ok], colLabels=["original", "after the attacker (last round)", "first edits", "score"], loc="center", cellLoc="left", colWidths=[.34, .36, .2, .1])
t_.auto_set_font_size(False); t_.set_fontsize(6.5); t_.scale(1, 1.5)
rep.fig(fig, "rewritten_examples", f"Pool spam as the attacker rewrote it in the last round against the {main} filter of that round, with the score before and after. These rewrites are what the blue team trains on next.", "10. What blue learned")

# %% [markdown]
# ## 5. Limits of this loop
# * **A scripted attacker.** It only tries the eight edit kinds above and sees scores, which a real spammer can approximate by sending test messages. A human spammer is more inventive, and a model that beats this attacker may still lose to a new trick.
# * **The attacker budget is small** (6 edits, 30 candidate edits per step). A larger budget would raise success at every round.
# * **Edits keep a message readable to a person only by my assumption.** I did not test whether a real recipient would still read the rewritten message as intended.
# * **Small sets.** The fresh spam set holds only a few dozen messages, so one message moves a rate by a few points. Use the trend over rounds, not a single point.
# * **The threshold is reset every round** from real messages only, which keeps real-message blocking near 1% by design; the false-block figures show how stable that is on separate fresh real messages.
R["nb04 figures cumulative"] = rep.count()
