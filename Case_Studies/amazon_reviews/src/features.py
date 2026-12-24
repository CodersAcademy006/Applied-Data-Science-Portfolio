"""Hand-made text features (no word lists learned from data except the small fixed lexicons below)."""
import numpy as np
import pandas as pd

POS = "love loved great delicious perfect excellent amazing best wonderful favorite tasty fresh yummy awesome fantastic".split()
NEG = "terrible awful disgusting worst horrible stale bland waste gross rancid bad disappointed disappointing spoiled refund".split()
FLIP = ["not buy", "never buy", "do not recommend", "don't recommend", "waste of", "not worth", "not again", "never again", "would not", "wouldn't"]
NEGATIONS = r"\b(?:not|no|never|don't|doesn't|didn't|isn't|wasn't|won't|wouldn't|can't|couldn't)\b"
GROUPS = {
    "length": ["n_chars", "n_words", "n_sentences", "avg_word_len"],
    "punctuation": ["exclaim", "exclaim_per_100w", "question", "digit_share"],
    "caps": ["caps_share", "caps_words"],
    "lexicon": ["pos_words", "neg_words", "pos_minus_neg"],
    "negation and flips": ["negations", "flip_phrases", "has_but"],
}
FEATS = [c for g in GROUPS.values() for c in g]


def _count(s, words):
    return s.str.count(r"\b(?:" + "|".join(words) + r")\b")


def hand_features(text):
    t = text.fillna(""); low = t.str.lower(); words = t.str.split().str.len().clip(lower=1)
    letters = t.str.count(r"[A-Za-z]").clip(lower=1)
    f = pd.DataFrame(index=text.index)
    f["n_chars"] = t.str.len(); f["n_words"] = words
    f["n_sentences"] = t.str.count(r"[.!?]+").clip(lower=1); f["avg_word_len"] = f.n_chars / words
    f["exclaim"] = t.str.count("!"); f["exclaim_per_100w"] = 100 * f.exclaim / words
    f["question"] = t.str.count(r"\?"); f["digit_share"] = t.str.count(r"\d") / f.n_chars.clip(lower=1)
    f["caps_share"] = t.str.count(r"[A-Z]") / letters; f["caps_words"] = t.str.count(r"\b[A-Z]{3,}\b")
    f["pos_words"] = _count(low, POS); f["neg_words"] = _count(low, NEG); f["pos_minus_neg"] = f.pos_words - f.neg_words
    f["negations"] = low.str.count(NEGATIONS)
    f["flip_phrases"] = sum(low.str.count(p) for p in FLIP)
    f["has_but"] = low.str.contains(r"\b(?:but|however|although)\b").astype(int)
    return f[FEATS].astype("float32")
