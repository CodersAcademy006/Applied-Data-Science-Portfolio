"""Load the Genshin review table, parse the teacher label, build plain-word style features and the splits."""
import ast, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "reviews.csv"
SEED = 42
EXAM_SHARE = 0.20            # the latest 20% of reviews by time is the sealed exam

# Word lists. They are written by hand BEFORE any model is fitted (notebook 02 uses them as the "simple rule first").
POS_WORDS = ["love", "loved", "great", "best", "amazing", "good", "awesome", "beautiful", "fun", "enjoy", "enjoyable", "fantastic",
             "perfect", "wonderful", "nice", "favorite", "favourite", "excellent", "addicting", "masterpiece", "gorgeous", "recommend"]
NEG_WORDS = ["bad", "worst", "boring", "hate", "terrible", "trash", "greedy", "scam", "unfair", "expensive", "bug", "bugs", "lag",
             "crash", "disappointing", "disappointed", "annoying", "problem", "problems", "issue", "issues", "waste", "grind", "grindy",
             "stingy", "poor", "awful", "rude", "fix", "unplayable", "ridiculous", "pathetic", "greed", "forced"]
NEGATIONS = ["not", "no", "never", "cannot", "nothing", "without", "dont", "doesnt", "didnt", "isnt", "wasnt", "cant", "wont", "nor", "hardly"]
CONTRAST = ["but", "however", "although", "though", "yet", "except", "unfortunately", "still", "despite", "otherwise"]
GAME_WORDS = ["gacha", "pull", "pulls", "pity", "wish", "wishes", "primogem", "primogems", "rate", "rates", "resin", "grind", "event",
              "events", "update", "updates", "storage", "gb", "lag", "crash", "bug", "server", "ping", "download", "hoyoverse", "mihoyo",
              "hoyo", "artifact", "artifacts", "banner", "banners", "paywall", "pay", "money", "free", "f2p", "spend", "whale", "ar"]
# Phrases that often carry sarcasm or irony. This is only a rough proxy: there are no human sarcasm labels in the file.
SARCASM = [r"\bwow\b", r"\byeah\b", r"\bsure\b", r"\bgreat job\b", r"\bnice job\b", r"\bgood job\b", r"\bcongrat", r"\bbravo\b",
           r"\bthanks? for (nothing|making|ruining)\b", r"\bthank you (for|so much)\b", r"\bso much for\b", r"\bhaha\w*\b", r"\blol\b",
           r"\bas if\b", r"\boh\b", r"\bright\?", r"\bamazing(ly)? (bad|slow|boring)\b", r"\bgenius\b", r"\bclearly\b"]
SARC_RE = re.compile("|".join(SARCASM), re.I)
WORD_RE = re.compile(r"[a-z']+")
# Small stopword lists to guess the language: English from scikit-learn, four others typed in by hand (a rough heuristic).
OTHER_STOP = {
    "spanish": "de la que el en los se del las por un para con una su al es lo como mas pero muy juego".split(),
    "indonesian": "yang dan di ini itu tidak untuk dengan ada saya nya bisa sangat tapi banget aja".split(),
    "portuguese": "nao uma com para os que de muito jogo mas voce tem".split(),
    "tagalog": "ang ng sa na mga ay at ko ako yung naman lang po talaga".split(),
}


def tokens(s):
    return WORD_RE.findall(s.lower().replace("’", "'"))


def load_raw():
    return pd.read_csv(CSV)


def load():
    """One row per review. y=1 is POSITIVE (the teacher's label), y=0 NEGATIVE. Time sorted, with the style features added."""
    d = load_raw()
    res = d["result"].apply(lambda s: ast.literal_eval(s)[0])
    d["teacher_label"] = res.apply(lambda r: r["label"])
    d["teacher_conf"] = res.apply(lambda r: r["score"])
    d["y"] = (d["sentiment"] == "POSITIVE").astype(int)
    d["t"] = pd.to_datetime(d["at"], format="%d/%m/%Y %H:%M")
    d["version"] = d["appVersion"].str.split("_").str[0]
    d["text"] = d["content"].astype(str)
    d = d.sort_values("t").reset_index(drop=True)
    return add_style(d)


def add_style(d):
    toks = d.text.apply(tokens)
    d["n_chars"] = d.text.str.len()
    d["n_words"] = toks.str.len()
    d["n_sent"] = d.text.str.count(r"[.!?]+") + 1
    d["n_exclaim"] = d.text.str.count("!")
    d["n_question"] = d.text.str.count(r"\?")
    d["n_ellipsis"] = d.text.str.count(r"\.\.+")
    letters = d.text.str.count(r"[A-Za-z]").clip(lower=1)
    d["caps_ratio"] = d.text.str.count(r"[A-Z]") / letters
    d["n_allcaps"] = d.text.apply(lambda s: len(re.findall(r"\b[A-Z]{3,}\b", s)))
    d["n_emoji"] = d.text.apply(lambda s: sum(1 for c in s if ord(c) > 0x2000 and not c.isalpha()))
    d["n_stretch"] = d.text.str.count(r"(\w)\1{2,}")
    d["n_digits"] = d.text.str.count(r"\d")
    cnt = lambda words: toks.apply(lambda t: sum(w in set(words) for w in t))
    d["n_pos"], d["n_neg"] = cnt(POS_WORDS), cnt(NEG_WORDS)
    d["n_negation"] = toks.apply(lambda t: sum(w in NEGATIONS or w.endswith("n't") for w in t))
    d["n_contrast"] = cnt(CONTRAST)
    d["n_game"] = cnt(GAME_WORDS)
    d["n_lower_i"] = d.text.str.count(r"(?<![A-Za-z'])i(?![A-Za-z'])")
    d["starts_lower"] = d.text.str.match(r"\s*[a-z]").astype(int)
    d["informal"] = ((d.n_lower_i > 0) | (d.starts_lower == 1) | (d.n_stretch > 0) | (d.n_emoji > 0)).astype(int)
    d["has_sarcasm_cue"] = d.text.apply(lambda s: bool(SARC_RE.search(s))).astype(int)
    d["has_but"] = toks.apply(lambda t: "but" in t).astype(int)
    d["avg_word_len"] = d.text.str.len() / d.n_words.clip(lower=1)
    d["type_token"] = toks.apply(lambda t: len(set(t)) / max(len(t), 1))
    d["lang"], d["en_rate"] = zip(*toks.apply(guess_language))
    d["thumbs"] = d["thumbsUpCount"]
    d["has_reply"] = d["replyContent"].notna().astype(int)
    return d


def guess_language(t):
    """Returns (guess, share of tokens that are English stopwords). Guess is 'english', another language, 'non-latin' or 'unclear'."""
    if not t:
        return "unclear", 0.0
    en = np.mean([w in ENGLISH_STOP_WORDS for w in t])
    if en >= .25:
        return "english", float(en)
    sc = {k: np.mean([w in set(v) for w in t]) for k, v in OTHER_STOP.items()}
    k = max(sc, key=sc.get)
    return (k, float(en)) if sc[k] > en and sc[k] >= .15 else ("unclear", float(en))


def split_exam(d):
    """Sealed exam = the latest 20% of reviews by time (what a future-looking filter would face). Returns (dev_idx, exam_idx)."""
    cut = d.t.quantile(1 - EXAM_SHARE)
    idx = np.arange(len(d))
    return idx[(d.t < cut).values], idx[(d.t >= cut).values]


def near_dup_groups(texts, thr=0.5):
    """Connected components of reviews whose TF-IDF cosine similarity is at least thr: such copies must stay on one side of a split."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from scipy.sparse.csgraph import connected_components
    X = TfidfVectorizer(sublinear_tf=True).fit_transform(texts)
    S = (X @ X.T).tocsr(); S.setdiag(0); S.eliminate_zeros()
    A = S.copy(); A.data = (A.data >= thr).astype(int); A.eliminate_zeros()
    return connected_components(A, directed=False)[1], S
