"""Build the model table, the sealed exam split and the four ways of cutting folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from data import load_table
from text import TOPICS

SEED = 42
EXAM_SEED, EXAM_SHARE = 2026, 0.15
AMEN = {"wifi": r"wifi|wi-fi", "kitchen": "kitchen", "washer": "washer", "dryer": "dryer", "air_con": "air conditioning|a/c",
        "heating": "heating", "tv": "tv", "workspace": "workspace", "parking": "parking", "gym": "gym", "pool": "pool", "hot_tub": "hot tub",
        "lift": "elevator|lift", "balcony": "balcony|patio", "garden": "garden|backyard", "breakfast": "breakfast", "crib": "crib",
        "pets": "pets allowed", "self_checkin": "self check-in|lockbox|keypad|smart lock", "bbq": "bbq|barbecue", "coffee": "coffee",
        "dishwasher": "dishwasher", "iron": r"\biron\b", "hair_dryer": "hair dryer"}
TOPIC_COLS = [f"tx_{k}" for k in TOPICS if k != "auto_cancel"]
GROUPS = {
    "structure": ["room_type", "property_type", "accommodates", "bedrooms", "beds", "bathrooms_n", "bath_shared", "bath_private"],
    "location": ["latitude", "longitude", "dist_centre_km", "n_in_cell"],
    "amenities": ["n_amenities"] + [f"am_{k}" for k in AMEN],
    "host": ["host_years", "host_superhost", "host_n_listings", "host_n_entire", "host_multi", "host_commercial", "host_verified", "description_len", "name_len"],
    "stay_rules": ["minimum_nights", "maximum_nights", "long_let"],
    "reviews": ["number_of_reviews", "review_scores_rating", "review_scores_cleanliness", "review_scores_location", "review_scores_value",
                "review_scores_communication", "review_scores_accuracy", "review_scores_checkin", "months_since_first_review"],
    "text": ["rev_chars", "rev_english_share", "rev_pos_rate", "rev_neg_rate", "rev_net_words"] + TOPIC_COLS,
}
CATS = ["room_type", "property_type", "borough"]
LEAKY = ["estimated_revenue_l365d", "estimated_occupancy_l365d"]      # revenue = price x occupancy, exactly


def ladder():
    """Feature sets that grow one group at a time (no borough name: the geo folds never see the held-out boroughs)."""
    names = ["structure", "location", "amenities", "host", "stay_rules", "reviews", "text"]
    return {n: [c for g in names[: i + 1] for c in GROUPS[g]] for i, n in enumerate(names)}


def build(listings, cell=0.01):
    """Cleaned listings + calendar + review aggregates -> one row per listing with every model feature and target."""
    d = listings.copy()
    d["borough"] = d["neighbourhood_cleansed"].astype("category")
    a = d["amenities"].fillna("[]").str.lower()
    d["n_amenities"] = a.str.count('", "') + (a != "[]")
    for k, rx in AMEN.items():
        d[f"am_{k}"] = a.str.contains(rx, regex=True).astype(int)
    top = d["property_type"].value_counts().index[:12]
    d["property_type"] = d["property_type"].where(d["property_type"].isin(top), "Other")
    d["room_type"] = d["room_type"].astype("category"); d["property_type"] = d["property_type"].astype("category")
    d["n_in_cell"] = d.groupby([(d["latitude"] / cell).round(), (d["longitude"] / cell).round()])["id"].transform("size")
    d["host_years"] = d["hosts_time_as_host_years"] + d["hosts_time_as_host_months"].fillna(0) / 12
    d["host_superhost"] = d["host_is_superhost"]
    d["host_n_listings"] = d["calculated_host_listings_count"]; d["host_n_entire"] = d["calculated_host_listings_count_entire_homes"]
    d["host_multi"] = (d["host_n_listings"] > 1).astype(int); d["host_commercial"] = (d["host_n_listings"] >= 5).astype(int)
    d["host_verified"] = d["host_identity_verified"]
    d["name_len"] = d["name"].fillna("").str.len()
    d["long_let"] = (d["minimum_nights"] >= 28).astype(int)
    d["months_since_first_review"] = (d["last_scraped"] - d["first_review"]).dt.days / 30.4
    # calendar
    cal = load_table("calendar_listing").rename(columns={"listing_id": "id"})
    d = d.merge(cal, on="id", how="left")
    d["unavail_after90"] = (d["unavail"] - d["u90"]) / (d["days"] - d["days90"]).replace(0, np.nan)
    d["long_block_share"] = d["long_block_days"] / d["unavail"].replace(0, np.nan)
    # reviews: topic shares over English, non-automated reviews; empty when fewer than 3 such reviews (too noisy)
    r = load_table("reviews_listing").rename(columns={"listing_id": "id"})
    r["rev_chars"] = r["chars"] / r["n"]; r["rev_english_share"] = r["english"] / r["n"]
    nt = r["n_text"].where(r["n_text"] >= 3)
    for k in TOPICS:
        if k != "auto_cancel":
            r[f"tx_{k}"] = r[f"t_{k}"] / nt
    r["rev_pos_rate"] = r["pos_reviews"] / nt; r["rev_neg_rate"] = r["neg_reviews"] / nt
    r["rev_net_words"] = (r["pos_words"] - r["neg_words"]) / nt
    r["auto_cancel_share"] = r["t_auto_cancel"] / r["n"]
    d = d.merge(r[["id", "n", "n_text", "rev_chars", "rev_english_share", "rev_pos_rate", "rev_neg_rate", "rev_net_words", "auto_cancel_share"] + TOPIC_COLS],
                on="id", how="left").rename(columns={"n": "n_reviews_file"})
    d["priced"] = d["price"].notna()
    return d


# ---------------------------------------------------------------- the sealed exam
def split_exam(d, seed=EXAM_SEED, share=EXAM_SHARE):
    """Whole boroughs go to the exam (about `share` of listings, chosen by a seeded shuffle before any modelling).
    Exam rows whose host also has a listing in the dev boroughs are set aside ('shared_host') so no host sits on both sides."""
    rng = np.random.default_rng(seed)
    counts = d["neighbourhood_cleansed"].value_counts()
    counts = counts[counts.index != "City of London"]
    order = list(rng.permutation(counts.index)); chosen, tot = [], 0
    for b in order:
        if tot >= share * len(d):
            break
        chosen.append(b); tot += counts[b]
    exam_b = set(chosen)
    split = np.where(d["neighbourhood_cleansed"].isin(exam_b), "exam", "dev")
    dev_hosts = set(d.loc[split == "dev", "host_id"].dropna())
    split = np.where((split == "exam") & d["host_id"].isin(dev_hosts), "shared_host", split)
    return pd.Series(split, index=d.index, name="split"), sorted(exam_b)


# ---------------------------------------------------------------- folds
def make_folds(d, scheme, k=3, seed=SEED):
    """List of (train positions, validation positions). random = shuffled rows; host = whole hosts; block = 0.05 x 0.08 degree map tiles
    (about 5 km x 5 km); borough = whole boroughs, balanced by size."""
    n = len(d); idx = np.arange(n)
    if scheme == "random":
        return list(KFold(k, shuffle=True, random_state=seed).split(idx))
    if scheme == "host":
        h = d["host_id"].astype(float).to_numpy(); g = np.where(np.isnan(h), -1.0 - idx, h)
    elif scheme == "block":
        g = ((d["latitude"] / 0.05).round().astype(int) * 1000 + (d["longitude"] / 0.08).round().astype(int)).to_numpy()
    elif scheme == "borough":
        sizes = d["neighbourhood_cleansed"].value_counts()
        load = np.zeros(k); where = {}
        for b, s in sizes.items():
            f = int(load.argmin()); where[b] = f; load[f] += s
        f = d["neighbourhood_cleansed"].map(where).to_numpy()
        return [(idx[f != i], idx[f == i]) for i in range(k)]
    else:
        raise ValueError(scheme)
    return list(GroupKFold(k).split(idx, groups=g))


def sample(d, frac, seed=SEED):
    return d if frac >= 1 else d.sample(frac=frac, random_state=seed)


def get_table(force=False):
    """The model table (cleaned listings + calendar + review signals + split), cached next to the data."""
    from data import DATA, clean, type_listings
    p = DATA / "model_table.parquet"
    if p.exists() and not force:
        d = pd.read_parquet(p)
    else:
        c, _ = clean(type_listings(load_table("listings")))
        d = build(c); d["split"], _ = split_exam(d)
        d.to_parquet(p)
    for c in CATS:
        d[c] = d[c].astype("category")
    return d


def exam_boroughs(d):
    return sorted(d.loc[d["split"] != "dev", "neighbourhood_cleansed"].unique())
