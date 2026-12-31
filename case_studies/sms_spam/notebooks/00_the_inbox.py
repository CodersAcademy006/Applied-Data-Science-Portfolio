# %% [markdown]
# # SMS spam, part 0: the inbox. What is actually in this file?
#
# **The job.** A phone company or a messaging app sees each text message and has to choose: deliver it, or hold it back as spam. There are two ways to be wrong. A **missed spam** lands in the inbox and annoys someone. A **blocked real message** (a friend's text, a bank code) may never be read, which is usually worse. This study is built around that gap, and it asks four questions:
# 1. How many spam messages can a filter catch while it blocks almost no real messages?
# 2. What does each kind of mistake cost, and how does the best setting move when the prices change?
# 3. How does the filter hold up when spammers change their wording? For this I wrote a separate **attack set** by hand, after reading the data's own spam patterns, and it is never used for training or tuning.
# 4. Which words does each model lean on first?
#
# **The data.** The UCI SMS Spam Collection (5,574 messages, CC BY 4.0, 0.5 MB): a label (`ham` means a real message, `spam` means junk) and the raw text. Nothing is modelled in this notebook. I only look, count, and write down what looks odd.
#
# Plain-word glossary: **ham** = a real, wanted message. **Spam** = unwanted junk. **Exact repeat** = the same text twice. **Near copy** = two messages that differ only in a few words or digits (spammers send templates).

# %%
import sys, pathlib, warnings, re
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict
from data import load_raw, load, pct
PROJ, OUT = paths(HERE)
rep = Report(OUT)
HAM, SPAM = "#5c7c8a", "#c0504d"
raw = load_raw()
print("smoke run" if SMOKE else "full run", "| raw rows", len(raw))

# %% [markdown]
# ## 1. First look: five rows of each kind, as they sit in the file
# **Why:** before any chart I want to read real rows, because charts hide strange text.

# %%
pd.set_option("display.max_colwidth", 90, "display.width", 200)
show = raw.groupby("label").sample(5, random_state=3)[["label", "text"]]
show

# %%
n_rows = len(raw)
rep.result("raw rows", n_rows)
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axis("off")
t = ax.table(cellText=[[a, b[:105] + ("..." if len(b) > 105 else "")] for a, b in show.values], colLabels=["label", "text (cut at 105 characters)"], loc="center", cellLoc="left", colWidths=[.06, .94])
t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1, 1.3)
rep.fig(fig, "raw_rows", f"Ten raw rows, five per label. The file has {n_rows:,} rows and two columns. Read them before trusting any chart: the label alone does not tell you what a message looks like.", "0. What we have")

# %% [markdown]
# ## 2. How many of each kind, and is that a realistic mix?
# **Guess written before looking:** about 1 message in 8 is spam (the file's own readme says 13.4%).

# %%
vc = raw.label.value_counts(); share = vc["spam"] / n_rows
rep.result("spam share in file", share); rep.result("spam rows", int(vc["spam"])); rep.result("ham rows", int(vc["ham"]))
fig, ax = plt.subplots(figsize=(6, 3.3))
ax.barh(["real (ham)", "spam"], [vc["ham"], vc["spam"]], color=[HAM, SPAM])
for i, v in enumerate([vc["ham"], vc["spam"]]): ax.text(v + 40, i, f"{v:,} ({pct(v/n_rows)})", va="center")
ax.set_xlim(0, vc.max() * 1.3); ax.set_xlabel("messages"); ax.invert_yaxis()
rep.fig(fig, "class_balance", f"{pct(share)} of the {n_rows:,} messages are spam, so 'let everything through' is already {pct(1-share)} accurate. Accuracy alone says nothing here; the two mistake types have to be counted apart.", "0. What we have")
verdict("about 1 in 8 messages is spam", abs(share - 0.134) < 0.01, f"spam share is {pct(share)}, which matches the readme's 13.4%.")

# %% [markdown]
# ## 3. Where did the messages come from?
# **Why it matters:** if spam and real messages were collected from different places, a model can learn the place (country, slang, spelling) and look clever without learning anything about spam. The readme lists the sources. I checked the totals against the file.

# %%
src_spam = {"Grumbletext forum (UK)": 425, "SMS Spam Corpus v0.1 Big": 322}
src_ham = {"NUS SMS Corpus (Singapore students)": 3375, "SMS Spam Corpus v0.1 Big": 1002, "Caroline Tagg thesis (UK)": 450}
assert sum(src_spam.values()) == vc["spam"] and sum(src_ham.values()) == vc["ham"], "readme source counts do not add up to the file"
fig, ax = plt.subplots(figsize=(8.5, 3.2))
cols = {"Grumbletext forum (UK)": "#a33a37", "SMS Spam Corpus v0.1 Big": "#8a8a8a", "NUS SMS Corpus (Singapore students)": "#3d5a66", "Caroline Tagg thesis (UK)": "#7fa3b3"}
for row, d_ in zip(["spam", "real (ham)"], [src_spam, src_ham]):
    left = 0
    for k, v in d_.items():
        ax.barh(row, v, left=left, color=cols[k], edgecolor="white", label=k if k not in ax.get_legend_handles_labels()[1] else None); left += v
ax.set_xlabel("messages (counts from the dataset readme; totals match the file)"); ax.legend(fontsize=7, loc="upper right"); ax.invert_yaxis()
nus = src_ham["NUS SMS Corpus (Singapore students)"] / vc["ham"]
rep.result("share of ham from NUS corpus", nus)
rep.fig(fig, "sources", f"{pct(nus)} of the real messages come from one Singapore student corpus, while most spam comes from a UK forum. A model may pick up that dialect gap, so notebook 2 tests how much it leans on slang.", "0. What we have")

# %% [markdown]
# ## 4. How long are the messages?
# **Guess:** spam is longer, because it has to fit a price, a number and a rule ('reply STOP') into one text.

# %%
raw["chars"] = raw.text.str.len(); raw["words"] = raw.text.str.split().str.len()
med = raw.groupby("label").chars.median()
fig, ax = plt.subplots(figsize=(7.5, 3.8))
bins = np.arange(0, 400, 10)
for lab, c, nm in [("ham", HAM, "real"), ("spam", SPAM, "spam")]:
    ax.hist(raw.chars[raw.label == lab].clip(upper=399), bins=bins, color=c, alpha=.6, density=True, label=f"{nm} (median {med[lab]:.0f})")
ax.set_xlabel("characters in the message (longer ones are lumped at 400)"); ax.set_ylabel("share of that class per 10-character bin"); ax.legend()
rep.result("median chars ham", float(med["ham"])); rep.result("median chars spam", float(med["spam"]))
_h, _e = np.histogram(raw.chars[raw.label == "spam"].clip(upper=399), bins=bins); peak = int(_e[_h.argmax()])
rep.result("spam length peak bin start", peak)
rep.fig(fig, "length_hist", f"Median length is {med['spam']:.0f} characters for spam and {med['ham']:.0f} for real messages. The spam histogram peaks in the {peak} to {peak+10} character bin; a single text holds at most 160 characters.", "0. What we have")
verdict("spam is longer than real messages", med["spam"] > med["ham"], f"median {med['spam']:.0f} against {med['ham']:.0f} characters.")

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
for lab, c, nm in [("ham", HAM, "real"), ("spam", SPAM, "spam")]:
    v = np.sort(raw.chars[raw.label == lab].values); ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, lw=2, label=nm)
ax.set_xlim(0, 400); ax.set_xlabel("characters"); ax.set_ylabel("share of messages up to this length"); ax.legend()
short_ham = (raw.chars[raw.label == "ham"] <= 40).mean(); short_spam = (raw.chars[raw.label == "spam"] <= 40).mean()
rep.result("share of ham at most 40 chars", short_ham); rep.result("share of spam at most 40 chars", short_spam)
rep.fig(fig, "length_ecdf", f"{pct(short_ham)} of real messages and {pct(short_spam)} of spam are 40 characters or shorter. Short texts are where the two classes overlap, which is where a filter will find it hardest.", "0. What we have")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.boxplot([raw.words[raw.label == "ham"], raw.words[raw.label == "spam"]], tick_labels=["real", "spam"], showfliers=False, patch_artist=True,
           boxprops=dict(facecolor="#dddddd"), medianprops=dict(color="black"))
ax.set_ylabel("words per message (outliers hidden)")
mw = raw.groupby("label").words.median(); q1s = raw.words[raw.label == "spam"].quantile(.25); q3h = raw.words[raw.label == "ham"].quantile(.75)
rep.fig(fig, "words_box", f"Median words per message: spam {mw['spam']:.0f}, real {mw['ham']:.0f}. The lowest quarter of spam starts at {q1s:.0f} words, and the top quarter of real messages starts at {q3h:.0f}, so the middle halves {'overlap' if q1s < q3h else 'do not overlap'}.", "0. What we have")

# %% [markdown]
# ## 5. Odd characters and encoding damage
# **Why:** the file is an old export. If a character such as the pound sign was damaged on the way in, a model could learn a damaged symbol (for example '?1,000') as a spam marker, and it would not work on clean text.

# %%
checks = {
    "'?' directly before a digit": raw.text.str.contains(r"\?\d"),
    "pound sign (£)": raw.text.str.contains("£"),
    "HTML entity (&amp; &lt; &gt;)": raw.text.str.contains(r"&(?:amp|lt|gt);"),
    "any non-ASCII character": raw.text.map(lambda t: any(ord(c) > 127 for c in t)),
    "replacement character": raw.text.str.contains("\ufffd"),
    "leading or trailing space": raw.text.map(lambda t: t != t.strip()),
    "empty or one character": raw.chars <= 1,
}
tab = pd.DataFrame({k: [int((v & (raw.label == l)).sum()) for l in ("ham", "spam")] for k, v in checks.items()}, index=["real", "spam"]).T
fig, ax = plt.subplots(figsize=(8.5, 3.8)); y = np.arange(len(tab)); w = .38
ax.barh(y - w/2, tab["real"], w, color=HAM, label="real"); ax.barh(y + w/2, tab["spam"], w, color=SPAM, label="spam")
ax.set_yticks(y); ax.set_yticklabels(tab.index); ax.invert_yaxis(); ax.set_xlabel("messages"); ax.legend()
q = tab.loc["'?' directly before a digit"]; pd_ = tab.loc["pound sign (£)"]
for k in ("'?' directly before a digit", "pound sign (£)"): rep.result(f"rows with {k}", [int(x) for x in tab.loc[k]])
rep.fig(fig, "encoding_oddities", f"A '?' sits in front of a number in {q['spam']} spam rows and {q['real']} real rows, while a true pound sign appears in {pd_['spam']} spam rows. That is {q['spam']+q['real']} damaged rows in total, so the damage is small; the models still read '?' before a number as a money sign.", "0. What we have")

# %% [markdown]
# ## 6. Exact repeats
# **Guess:** spam is sent in bulk, so the same text shows up many times; real chat repeats only for tiny replies like 'Ok'.

# %%
dup = raw.duplicated("text", keep=False)
g = raw.groupby("text").agg(n=("label", "size"), labels=("label", "nunique"), label=("label", "first")).query("n > 1")
extra = raw.duplicated("text").sum()
extra_by = raw[raw.duplicated("text")].label.value_counts()
rep.result("rows removed as exact repeats", int(extra)); rep.result("texts with both labels", int((g.labels > 1).sum()))
rep_len = raw[raw.duplicated("text")].groupby("label").chars.median()
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]}, layout="constrained")
axs[0].bar(["real", "spam"], [extra_by.get("ham", 0), extra_by.get("spam", 0)], color=[HAM, SPAM]); axs[0].set_ylabel("extra copies (rows beyond the first)")
top = g.sort_values("n", ascending=False).head(10)
axs[1].barh([t[:46] + ("..." if len(t) > 46 else "") for t in top.index], top.n, color=[SPAM if l == "spam" else HAM for l in top.label]); axs[1].invert_yaxis(); axs[1].set_xlabel("times the text appears"); axs[1].tick_params(axis="y", labelsize=7)
rep.fig(fig, "exact_repeats", f"{extra} rows are exact repeats of an earlier row ({extra_by.get('ham',0)} real, {extra_by.get('spam',0)} spam), and {int((g.labels>1).sum())} repeated texts carry both labels. I keep the first copy of each text. The median repeated text is {rep_len['ham']:.0f} characters long for real messages and {rep_len['spam']:.0f} for spam.", "0. What we have")
verdict("spam repeats more than real chat", extra_by.get("spam", 0) / vc["spam"] > extra_by.get("ham", 0) / vc["ham"], f"{pct(extra_by.get('spam',0)/vc['spam'])} of spam rows are extra copies against {pct(extra_by.get('ham',0)/vc['ham'])} of real rows.")

# %% [markdown]
# ## 7. How big do repeat groups get?

# %%
sizes = g.n.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(sizes.index.astype(str), sizes.values, color="#8a8a8a"); ax.set_yscale("log")
ax.set_xlabel("times a text appears"); ax.set_ylabel("number of texts (log scale)")
rep.fig(fig, "repeat_sizes", f"Most repeated texts appear twice; the most repeated one appears {int(g.n.max())} times. The long tail is the reason I will group near copies before splitting the data.", "0. What we have")

# %% [markdown]
# ## What this part decided for the rest
# * Keep the first copy of each exact text (part 1 goes on to near copies).
# * Treat the damaged pound sign ('?' before a number) the same as a pound sign.
# * Spam share is about 13%, so I will price mistakes and track the catch rate at a fixed false-block rate; accuracy alone hides the answer.
# * The sources differ by place and style, so the models need a slang-reliance check (part 2).
rep.result("nb00 figures cumulative", rep.count())
