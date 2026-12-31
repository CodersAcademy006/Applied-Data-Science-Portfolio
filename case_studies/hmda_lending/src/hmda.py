"""Loading, grouping and exact matching for the Washington 2016 mortgage study."""
import pathlib
import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
REF = "White"
GROUPS = ["Black", "Hispanic", "Asian", "Am. Indian", "Pacific Isl."]
APPROVED = ["Loan originated", "Application approved but not accepted", "Preapproval request approved but not accepted"]
DENIED = ["Application denied by financial institution", "Preapproval request denied by financial institution"]
RACE = {"White": "White", "Black or African American": "Black", "Asian": "Asian",
        "American Indian or Alaska Native": "Am. Indian", "Native Hawaiian or Other Pacific Islander": "Pacific Isl."}

# The matching ladder. Each rung keeps the columns of the rungs below it.
LADDER = [
    ("nothing", []),
    ("loan kind", ["purpose", "loan_type", "property", "lien", "occupancy"]),
    ("+ income", ["income_band", "coapp"]),
    ("+ size of loan", ["amount_band", "lti_band"]),
    ("+ county", ["county"]),
    ("+ neighbourhood", ["tract_income_band", "tract_minority_band"]),
    ("+ lender", ["lender"]),
]

BLOCKS = dict(LADDER)   # one definition of each block, shared by the leave-one-out comparison and its stability test


def rung_cols(i):
    return [c for _, cols in LADDER[: i + 1] for c in cols]


def group_of(race, ethnicity):
    g = race.map(RACE).fillna("Not provided")
    g = g.where(ethnicity != "Hispanic or Latino", "Hispanic")
    return g


def qband(s, q):
    """Quantile bands as small integers, with -1 for missing."""
    return pd.qcut(s, q, labels=False, duplicates="drop").fillna(-1).astype("int8")


def build_slim(csv, out):
    use = ["action_taken_name", "applicant_race_name_1", "applicant_ethnicity_name", "applicant_sex_name",
           "co_applicant_race_name_1", "loan_purpose_name", "loan_type_name", "property_type_name", "lien_status_name",
           "owner_occupancy_name", "county_name", "census_tract_number", "respondent_id", "agency_abbr", "loan_amount_000s",
           "applicant_income_000s", "tract_to_msamd_income", "minority_population", "denial_reason_name_1",
           "denial_reason_name_2", "denial_reason_name_3", "sequence_number", "preapproval_name", "hud_median_family_income"]
    pd.read_csv(csv, usecols=use, low_memory=False).to_pickle(out)


def raw():
    return pd.read_pickle(DATA / "slim.pkl.gz")


def prepare(d, approved=APPROVED, denied=DENIED):
    """Keep applications where the lender made a decision and add the matching columns."""
    d = d[d.action_taken_name.isin(approved + denied)].copy()
    d["denied"] = d.action_taken_name.isin(denied).astype("int8")
    d["group"] = group_of(d.applicant_race_name_1, d.applicant_ethnicity_name)
    d["sex"] = d.applicant_sex_name.where(d.applicant_sex_name.isin(["Male", "Female"]), "Other or not given")
    d["purpose"] = d.loan_purpose_name
    d["loan_type"] = d.loan_type_name
    d["property"] = d.property_type_name.str.split(" \\(").str[0]
    d["lien"] = d.lien_status_name
    d["occupancy"] = d.owner_occupancy_name
    d["coapp"] = (d.co_applicant_race_name_1 != "No co-applicant").astype("int8")
    d["county"] = d.county_name.fillna("missing")
    d["lender"] = d.agency_abbr + "-" + d.respondent_id.astype(str)
    d["income"] = d.applicant_income_000s
    d["amount"] = d.loan_amount_000s.astype(float)
    d["lti"] = d.amount / d.income
    d["income_band"] = qband(d.income, 10)
    d["amount_band"] = qband(d.amount, 8)
    d["lti_band"] = qband(d.lti, 8)
    d["tract_income_band"] = qband(d.tract_to_msamd_income, 4)
    d["tract_minority_band"] = qband(d.minority_population, 4)
    d["reason"] = d.denial_reason_name_1.fillna("No reason given")
    d = d.reset_index(drop=True)
    d["exam"] = np.random.default_rng(42).random(len(d)) < 0.2
    return d


def load(part="all"):
    d = prepare(raw())
    return d if part == "all" else d[d.exam == (part == "exam")].reset_index(drop=True)


def cells(d, cols):
    """One integer per row naming its matching cell."""
    if not cols:
        return np.zeros(len(d), dtype=np.int64)
    return d.groupby(cols, sort=False, dropna=False, observed=True).ngroup().to_numpy()


def matched(cell, y, is_g, is_ref, w=None):
    """Exact matching. Each group member with at least one reference applicant in the same cell is compared
    with the average of those reference applicants. Returns (group rate, reference rate, gap, share matched)."""
    w = np.ones(len(y)) if w is None else w
    n = int(cell.max()) + 1
    ref_n = np.bincount(cell, w * is_ref, n)
    ref_y = np.bincount(cell, w * is_ref * y, n)
    gw = w * is_g
    ok = gw * (ref_n[cell] > 0)
    tot = ok.sum()
    if tot == 0:
        return np.nan, np.nan, np.nan, 0.0
    rate_g = (ok * y).sum() / tot
    with np.errstate(invalid="ignore", divide="ignore"):
        ref_rate = ref_y / ref_n
    rate_r = (ok * np.nan_to_num(ref_rate[cell])).sum() / tot
    return rate_g, rate_r, rate_g - rate_r, tot / gw.sum()


def has_match(cell, is_g, is_ref):
    """Mask of group members that have a reference applicant in their cell."""
    ref_n = np.bincount(cell, is_ref, int(cell.max()) + 1)
    return is_g & (ref_n[cell] > 0)


def ladder(d, groups=GROUPS, col="group", ref=REF):
    y = d.denied.to_numpy(float)
    is_ref = (d[col] == ref).to_numpy()
    rows = []
    for i, (name, _) in enumerate(LADDER):
        c = cells(d, rung_cols(i))
        for g in groups:
            rg, rr, gap, share = matched(c, y, (d[col] == g).to_numpy(), is_ref)
            rows.append((i, name, g, rg, rr, gap, share))
    return pd.DataFrame(rows, columns=["rung", "step", "group", "rate_g", "rate_ref", "gap", "share"])


def cluster_weights(codes, reps, seed=0):
    """Bootstrap weights that resample whole lenders."""
    rng = np.random.default_rng(seed)
    k = codes.max() + 1
    for _ in range(reps):
        yield np.bincount(rng.integers(0, k, k), minlength=k)[codes].astype(float)


def shuffle_null(cell, y, is_g, is_ref, draws=5000, seed=0):
    """Matched gaps to expect if, inside each cell, the group label had nothing to do with who was denied:
    the cell's denials are dealt at random between its group members and its reference applicants."""
    n = int(cell.max()) + 1
    k = np.bincount(cell, is_g.astype(float), n)
    r = np.bincount(cell, is_ref.astype(float), n)
    use = (k > 0) & (r > 0)
    yes = np.bincount(cell, y * (is_g | is_ref), n)[use].astype(np.int64)
    k, r = k[use].astype(np.int64), r[use].astype(np.int64)
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        x = rng.hypergeometric(yes, k + r - yes, k)
        out[i] = (x - k * (yes - x) / r).sum() / k.sum()
    return out


def bias_gap(extra_share, effect):
    """Denial gap an unrecorded trait produces: (share gap between groups) x (rise in denial chance it causes)."""
    return extra_share * effect


def e_value(rr):
    """VanderWeele and Ding: the smallest risk ratio, on both links, an unrecorded trait needs to remove a risk ratio."""
    rr = 1 / rr if rr < 1 else rr
    return float(rr + np.sqrt(rr * (rr - 1)))
