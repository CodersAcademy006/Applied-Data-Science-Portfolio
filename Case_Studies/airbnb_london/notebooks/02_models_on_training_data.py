# %% [markdown]
# # Inside Airbnb London, part 2: baselines, honest validation, leakage, experiments
#
# **What this notebook decides.** (1) how well do dumb rules do, (2) how should I cut the data into folds so the score matches real use, (3) which tempting columns are leaks, (4) which feature groups earn their place, (5) what settings to use. Only the dev boroughs are used. The sealed exam stays closed until notebook 3.
#
# **Real use.** A price helper would be asked about a listing in a part of London or from a host it has not seen. So the honest test holds out whole boroughs ("borough folds"). I compare that with the usual random folds to show how much the usual way flatters the model.
#
# **Words.** *Fold*: one of 3 parts of the data; each part takes a turn as the unseen part. *R-squared*: the share of the variation in log price the model explains (0 = no better than guessing the average, 1 = perfect). *MdAPE*: the median absolute percentage error (the typical miss as a share of the true price). *Bias*: the median signed % error, above 0 = prices too high.

# %%
import sys, pathlib, warnings, os, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from data import SMOKE, DATA, load_table
from features import get_table, make_folds, sample, ladder, GROUPS, SEED
from models import XY, gbm, gbm_clf, ridge, GroupMedian, GeoKNN, cv_table, scores
pd.set_option("display.width", 170, "display.max_columns", 40)
rep = Report("/tmp/airbnb_smoke" if SMOKE else PROJ)
SEC = {"A": "07 Baselines and validation", "B": "08 Leakage checks", "C": "09 Features and models", "D": "10 Text experiment", "E": "11 Occupancy model"}
FRAC = float(os.environ.get("AIRBNB_FRAC", "1.0" if SMOKE else "0.3"))     # share of dev rows used for experiments (speed rule)
TUNE_FRAC = float(os.environ.get("AIRBNB_TUNE_FRAC", "1.0" if SMOKE else "0.15"))
d = get_table(); dev = d[(d["split"] == "dev")].reset_index(drop=True)
dp = dev[dev["priced"]].reset_index(drop=True)
ds = sample(dp, FRAC).reset_index(drop=True)
print(f"dev {len(dev):,} | priced {len(dp):,} | experiment sample {len(ds):,} | exam rows untouched: {int((d['split'] != 'dev').sum()):,}")
assert (dev["split"] == "dev").all()
LAD = ladder(); FULL = LAD["text"]
FACTS = GROUPS["structure"] + GROUPS["location"] + GROUPS["host"] + GROUPS["stay_rules"]      # what is known about the listing itself
FOLD = make_folds(ds, "borough")
print("rows per borough fold:", [len(v) for _, v in FOLD])
CACHE = DATA / "cache"; CACHE.mkdir(exist_ok=True)

def table_row(name, t):
    return {"name": name, "r2": t.r2.mean(), "r2_sd": t.r2.std(ddof=0), "mdape": t.mdape.mean(), "mdape_sd": t.mdape.std(ddof=0), "mae": t.mae_gbp.mean(), "bias": t.bias.mean()}

# %% [markdown]
# ## A. Dumb rules first, then the right way to validate
# **Why baselines first:** a model only matters if it beats simple rules. I use four: the overall median; the median per room type; the median per borough and room type (it falls back to room type when a borough is unseen, which is every borough in borough folds); and the average of the 15 nearest listings of the same room type on the map.

# %%
y = ds["log_price"].to_numpy()
base = {}
with stage("baselines", 300):
    from sklearn.dummy import DummyRegressor
    base["Overall median"] = cv_table(DummyRegressor(strategy="median"), ds[["room_type"]], y, FOLD)
    base["Median by room type"] = cv_table(GroupMedian(("room_type",)), ds[["room_type"]], y, FOLD)
    base["Median by borough + room type"] = cv_table(GroupMedian(("neighbourhood_cleansed", "room_type")), ds[["neighbourhood_cleansed", "room_type"]], y, FOLD)
    base["15 nearest listings on the map"] = cv_table(GeoKNN(15), ds[["room_type", "latitude", "longitude"]], y, FOLD)
    Xs, _ = XY(ds, LAD["structure"] + ["latitude", "longitude", "dist_centre_km"])
    base["Ridge regression (size + place)"] = cv_table(ridge(), Xs, y, FOLD)
B = pd.DataFrame([table_row(k, v) for k, v in base.items()]).set_index("name"); print(B.round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].barh(B.index[::-1], B["r2"][::-1], xerr=np.clip(B["r2_sd"][::-1], 0, None), color="#4c78a8"); ax[0].set_xlabel("R-squared (borough folds)"); ax[0].set_title("Variation explained")
ax[1].barh(B.index[::-1], B["mdape"][::-1] * 100, xerr=np.clip(B["mdape_sd"][::-1], 0, None) * 100, color="#f58518"); ax[1].set_xlabel("typical miss, % of true price"); ax[1].set_yticklabels([]); ax[1].set_title("Median % error")
best = B["r2"].idxmax()
rep.fig(fig, "baselines", f"On unseen boroughs the best simple rule is '{best}' with R-squared {B.loc[best, 'r2']:.2f} and a typical miss of {B.loc[best, 'mdape']:.0%}; guessing the overall median gives {B.loc['Overall median', 'r2']:.2f}. Whiskers show the spread over the 3 folds.", SEC["A"])
rep.result("baseline best rule (borough folds)", best); rep.result("baseline best rule R2", float(B.loc[best, "r2"])); rep.result("baseline best rule typical miss", float(B.loc[best, "mdape"]))

# %% [markdown]
# ### Four ways to cut the folds
# *random* rows, *host* (whole hosts), *block* (map tiles about 5 km across), *borough* (whole boroughs). The same model and the same features go through each. If the score drops as the cut gets stricter, the easy cuts were letting the model peek at near-twins.

# %%
sch = {}
with stage("fold schemes", 400):
    X, _ = XY(ds, LAD["reviews"])
    for s_ in ["random", "host", "block", "borough"]:
        sch[s_] = cv_table(gbm(), X, y, make_folds(ds, s_))
S = pd.DataFrame([table_row(k, v) for k, v in sch.items()]).set_index("name"); print(S.round(3))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); cs = ["#9ecae1", "#6baed6", "#3182bd", "#08519c"]
ax[0].bar(S.index, S["r2"], yerr=np.clip(S["r2_sd"], 0, None), color=cs); ax[0].set_ylabel("R-squared"); ax[0].set_title("Variation explained")
ax[1].bar(S.index, S["mdape"] * 100, yerr=np.clip(S["mdape_sd"], 0, None) * 100, color=cs); ax[1].set_ylabel("typical miss, %"); ax[1].set_title("Median % error")
infl = S.loc["random", "r2"] - S.loc["borough", "r2"]; spread = S["r2_sd"].max()
rep.fig(fig, "fold_schemes", f"Same model, four cuts. R-squared is {S.loc['random', 'r2']:.2f} with random rows, {S.loc['host', 'r2']:.2f} with whole hosts, {S.loc['block', 'r2']:.2f} with map tiles and {S.loc['borough', 'r2']:.2f} with whole boroughs. Random folds are {'higher' if infl > 0 else 'not higher'} than borough folds by {infl:+.2f} (fold spread up to {spread:.2f}).", SEC["A"])
rep.result("R2 random folds", float(S.loc["random", "r2"])); rep.result("R2 host folds", float(S.loc["host", "r2"])); rep.result("R2 block folds", float(S.loc["block", "r2"])); rep.result("R2 borough folds", float(S.loc["borough", "r2"]))
rep.result("random-fold inflation of R2", float(infl))

# %% [markdown]
# ## B. Leakage checks
# **Why:** a leak makes a model look great and then fail in use. I test four ways it can sneak in. Each check is a score with and without the leak.

# %%
# 1. hosts: near-twin listings
hs = ds.groupby("host_id")["log_price"].agg(["size", "std"]); multi = hs[hs["size"] >= 2]
within = multi["std"].mean(); overall = ds["log_price"].std()
tw = ds.assign(key=ds["host_id"].astype(str) + "|" + ds["name"].fillna("").str.slice(0, 18))
sib = tw.groupby("key")["log_price"].agg(["size", "std"]); sib = sib[sib["size"] >= 2]
bins = pd.cut(hs["size"], [0, 1, 2, 4, 9, 10_000], labels=["1", "2", "3-4", "5-9", "10+"])
sd_by = hs.groupby(bins, observed=True)["std"].mean()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(sd_by.index.astype(str), sd_by.values, color="#4c78a8"); ax.axhline(overall, color="#d62728", ls="--", label=f"all listings: {overall:.2f}")
ax.set_xlabel("listings held by the host"); ax.set_ylabel("spread of log price inside one host"); ax.legend(); ax.set_title("Listings of one host price alike")
rep.fig(fig, "leak_host_twins", f"Inside one host the spread of log price is {within:.2f} on average against {overall:.2f} across all listings, so a host's other listings {'tell a model most of the answer' if within < .7 * overall else 'carry some of the answer'}. {len(sib):,} groups share a host and the same first 18 letters of the title.", SEC["B"])
rep.result("price spread inside a host vs overall", f"{within:.2f} vs {overall:.2f}")

# 2. target encoding done wrong versus right
Xte, _ = XY(ds, LAD["structure"] + ["latitude", "longitude", "dist_centre_km"])
res_te = {}
for sname in ["random", "borough"]:
    fo = make_folds(ds, sname); wrong, right = [], []
    wrong_enc = ds.groupby("neighbourhood_cleansed")["log_price"].transform("mean")        # uses every row, including the unseen fold
    for tr, va in fo:
        m = ds.iloc[tr].groupby("neighbourhood_cleansed")["log_price"].mean(); g_ = ds.iloc[tr]["log_price"].mean()
        enc = ds["neighbourhood_cleansed"].map(m).fillna(g_)
        for kind, e, store in (("wrong", wrong_enc, wrong), ("right", enc, right)):
            Z = Xte.assign(borough_mean=e.to_numpy())
            mdl = gbm().fit(Z.iloc[tr], y[tr]); store.append(scores(y[va], mdl.predict(Z.iloc[va]))["r2"])
    res_te[sname] = (np.mean(wrong), np.mean(right))
fig, ax = plt.subplots(figsize=(7, 3.8)); w = .35; xs = np.arange(2)
ax.bar(xs - w / 2, [res_te[k][0] for k in ["random", "borough"]], w, label="borough average computed on ALL rows (wrong)", color="#e45756")
ax.bar(xs + w / 2, [res_te[k][1] for k in ["random", "borough"]], w, label="computed on training rows only (right)", color="#59a14f")
ax.set_xticks(xs); ax.set_xticklabels(["random folds", "borough folds"]); ax.set_ylabel("R-squared"); ax.legend(fontsize=8); ax.set_title("Borough average price as a feature")
rep.fig(fig, "leak_target_encoding", f"With borough folds, an average computed over all rows scores {res_te['borough'][0]:.2f} against {res_te['borough'][1]:.2f} when computed from training rows only; the difference of {res_te['borough'][0] - res_te['borough'][1]:+.2f} comes from peeking at unseen prices. With random folds the gap is {res_te['random'][0] - res_te['random'][1]:+.2f}.", SEC["B"])
rep.result("target-encoding leak gain in R2 (borough folds)", float(res_te["borough"][0] - res_te["borough"][1]))

# 3. revenue and estimated nights: price in disguise (revenue is 0 when nights are 0, so only listings with nights show the identity)
lk = ds[ds["estimated_revenue_l365d"].notna() & (ds["estimated_occupancy_l365d"] > 0)].reset_index(drop=True); ylk = lk["log_price"].to_numpy()
fo_lk = make_folds(lk, "borough"); base_cols = LAD["structure"] + ["latitude", "longitude", "dist_centre_km"]
r_clean = cv_table(gbm(), XY(lk, base_cols)[0], ylk, fo_lk)
lk["rev_per_night"] = np.log(lk["estimated_revenue_l365d"] / lk["estimated_occupancy_l365d"].replace(0, np.nan))
r_leak = cv_table(gbm(), XY(lk, base_cols + ["estimated_revenue_l365d", "estimated_occupancy_l365d"])[0], ylk, fo_lk)
r_leak2 = cv_table(gbm(), XY(lk, base_cols + ["rev_per_night"])[0], ylk, fo_lk)
lbl = ["structure + place", "+ revenue and nights\n(raw columns)", "+ revenue / nights\n(the price itself)"]; vals = [r_clean.r2.mean(), r_leak.r2.mean(), r_leak2.r2.mean()]
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(lbl, vals, color=["#59a14f", "#f58518", "#e45756"]); ax.set_ylabel("R-squared (borough folds)"); ax.set_title("Estimated revenue is price in disguise")
rep.fig(fig, "leak_revenue", f"Adding the estimated revenue and nights columns lifts R-squared from {vals[0]:.2f} to {vals[1]:.2f}; their ratio reaches {vals[2]:.2f} ({len(lk):,} listings with estimated nights above 0), which is the price itself. These columns are banned from the price model.", SEC["B"])
rep.result("R2 with revenue leak (ratio)", float(vals[2]))

# 4. review counts: known only after guests stayed
r_no = cv_table(gbm(), XY(ds, LAD["stay_rules"])[0], y, FOLD).r2.mean(); r_rev = cv_table(gbm(), XY(ds, LAD["reviews"])[0], y, FOLD).r2.mean()
print(f"R2 before reviews {r_no:.3f} -> with reviews {r_rev:.3f}")

# %% [markdown]
# **Note.** Review scores and counts exist only once guests have stayed, and a host may change the price after reading reviews. They are legitimate for pricing an existing listing but not for a brand-new one. The ladder below shows how much they add, so the reader can drop them for the new-listing case.

# %% [markdown]
# ## C. Feature groups and models
# **Why a ladder:** adding one group at a time shows what each group is worth, with the same borough folds each time.

# %%
rows = {}
with stage("ladder", 600):
    for name, cols in LAD.items():
        rows[name] = cv_table(gbm(), XY(ds, cols)[0], y, FOLD)
Lr = pd.DataFrame([table_row(k, v) for k, v in rows.items()]).set_index("name"); print(Lr.round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); lab = [f"+{k}" if i else k for i, k in enumerate(Lr.index)]
ax[0].bar(lab, Lr["r2"], yerr=np.clip(Lr["r2_sd"], 0, None), color="#4c78a8"); ax[0].tick_params(axis="x", rotation=45); ax[0].set_ylabel("R-squared"); ax[0].axhline(B.loc[best, "r2"], ls="--", color="#d62728", label=f"best simple rule: {B.loc[best, 'r2']:.2f}"); ax[0].legend(fontsize=8)
ax[1].bar(lab, Lr["mdape"] * 100, yerr=np.clip(Lr["mdape_sd"], 0, None) * 100, color="#f58518"); ax[1].tick_params(axis="x", rotation=45); ax[1].set_ylabel("typical miss, %")
jumps = Lr["r2"].diff().dropna(); big = jumps.idxmax()
rep.fig(fig, "feature_ladder", f"Each bar adds a feature group. R-squared climbs from {Lr['r2'].iloc[0]:.2f} (size only) to {Lr['r2'].iloc[-1]:.2f}. The biggest single step is '{big}' ({jumps.max():+.2f}); the smallest is '{jumps.idxmin()}' ({jumps.min():+.2f}), against a fold spread of up to {Lr['r2_sd'].max():.2f}.", SEC["C"])
rep.result("ladder final R2 (borough folds)", float(Lr["r2"].iloc[-1])); rep.result("ladder final typical miss", float(Lr["mdape"].iloc[-1]))

# %%
mods = {}
with stage("model zoo", 400):
    Xf, _ = XY(ds, FULL)
    mods["Ridge regression"] = cv_table(ridge(), Xf, y, FOLD)
    mods["LightGBM default"] = rows["text"]
    mods["LightGBM shallow (8 leaves)"] = cv_table(gbm(num_leaves=8, n_estimators=250), Xf, y, FOLD)
    mods["Median of 15 map neighbours"] = base["15 nearest listings on the map"]
M = pd.DataFrame([table_row(k, v) for k, v in mods.items()]).set_index("name")
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(M.index[::-1], M["r2"][::-1], xerr=np.clip(M["r2_sd"][::-1], 0, None), color="#4c78a8"); ax.set_xlabel("R-squared (borough folds)"); ax.set_title("Model families on the full feature set")
rep.fig(fig, "model_zoo", f"On the full feature set R-squared is {M.loc['Ridge regression', 'r2']:.2f} for ridge regression and {M.loc['LightGBM default', 'r2']:.2f} for LightGBM; the neighbour rule scores {M.loc['Median of 15 map neighbours', 'r2']:.2f}. Trees {'beat' if M.loc['LightGBM default', 'r2'] > M.loc['Ridge regression', 'r2'] else 'do not beat'} the straight-line model by {M.loc['LightGBM default', 'r2'] - M.loc['Ridge regression', 'r2']:+.2f}.", SEC["C"])

# %%
dt = sample(dp, TUNE_FRAC).reset_index(drop=True); yt = dt["log_price"].to_numpy(); Xt, _ = XY(dt, FULL); fot = make_folds(dt, "borough")
grid = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mc) for nl in (8, 31) for lr in (0.05, 0.1) for mc in (20, 60)]
tun = []
with stage("tuning", 600):
    for g in grid:
        t = cv_table(gbm(**g), Xt, yt, fot); tun.append({**g, "r2": t.r2.mean(), "sd": t.r2.std(ddof=0)})
T = pd.DataFrame(tun).sort_values("r2", ascending=False).reset_index(drop=True); print(T.round(3))
best_params = {k: (int(T.loc[0, k]) if k != "learning_rate" else float(T.loc[0, k])) for k in ("num_leaves", "learning_rate", "min_child_samples")}
(CACHE / "best_params.json").write_text(json.dumps(best_params))
fig, ax = plt.subplots(figsize=(8, 3.8)); lab = [f"{int(r.num_leaves)} leaves, lr {r.learning_rate}, min {int(r.min_child_samples)}" for r in T.itertuples()]
ax.barh(lab[::-1], T["r2"][::-1], xerr=np.clip(T["sd"][::-1], 0, None), color="#59a14f"); ax.set_xlabel("R-squared (borough folds, tuning sample)"); ax.set_title("Small grid, 3 folds")
rep.fig(fig, "tuning_grid", f"{len(T)} settings tried on {len(dt):,} rows. Best is {lab[0]} with {T['r2'].iloc[0]:.3f}; worst {T['r2'].iloc[-1]:.3f}. The whole grid spans {T['r2'].max() - T['r2'].min():.3f}, {'small next to' if T['r2'].max() - T['r2'].min() < T['sd'].mean() else 'larger than'} the fold spread of {T['sd'].mean():.3f}, so tuning {'barely matters' if T['r2'].max() - T['r2'].min() < T['sd'].mean() else 'matters'} here.", SEC["C"])
rep.result("best LightGBM settings", json.dumps(best_params))

# %% [markdown]
# ### Ablations: remove one group at a time
# **Why:** the ladder depends on the order groups are added. Removing one group from the full set gives an order-free cost.

# %%
ab = {}
with stage("ablation", 600):
    for g in GROUPS:
        cols = [c for c in FULL if c not in GROUPS[g]]
        ab[g] = cv_table(gbm(**best_params), XY(ds, cols)[0], y, FOLD).r2.mean()
full_r2 = cv_table(gbm(**best_params), Xf, y, FOLD).r2.mean()
A = (pd.Series(ab) - full_r2).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(A.index, A.values, color=["#e45756" if v < 0 else "#59a14f" for v in A.values]); ax.set_xlabel("change in R-squared when the group is removed"); ax.set_title(f"Ablation (full model R-squared {full_r2:.2f})")
rep.fig(fig, "ablation", f"Removing '{A.index[0]}' costs {A.iloc[0]:+.3f} R-squared, the most; removing '{A.index[-1]}' changes it by {A.iloc[-1]:+.3f}. Changes smaller than the fold spread ({Lr['r2_sd'].mean():.3f}) are noise.", SEC["C"])
rep.result("most valuable group (ablation)", A.index[0]); rep.result("ablation full model R2", float(full_r2))

# %% [markdown]
# ## D. Do review words add anything?
# **Question:** can the words guests use (stairs, cosy, penthouse) tell price beyond the columns? For listings with sampled review text I glue their reviews together, turn the words into numbers (TF-IDF, then 20 summary axes), and add them to the structured model. The word model is fitted inside each fold so it never sees held-out listings.

# %%
rs = load_table("reviews_sample"); rs = rs[rs["english"] & ~rs["auto_cancel"]]
docs = rs.groupby("listing_id")["text"].agg(lambda s: " ".join(s.head(8)))
cnt = rs.groupby("listing_id").size()
MIN = 1 if SMOKE else 3
docs = docs[cnt.reindex(docs.index) >= MIN]
tx = ds[ds["id"].isin(docs.index)].reset_index(drop=True)
print(f"listings with text: {len(tx):,} (need {MIN}+ sampled English reviews each)")
text_res = None
if len(tx) >= 40:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.linear_model import Ridge
    yx = tx["log_price"].to_numpy(); fox = make_folds(tx, "borough"); base_cols = LAD["reviews"]; Xb, _ = XY(tx, base_cols)
    r_base, r_txt, resid = [], [], np.full(len(tx), np.nan); words_all = []
    for tr, va in fox:
        tf = TfidfVectorizer(max_features=3000, min_df=3 if not SMOKE else 1, stop_words="english", sublinear_tf=True)
        A_tr = tf.fit_transform(docs.reindex(tx["id"].iloc[tr]).to_numpy()); A_va = tf.transform(docs.reindex(tx["id"].iloc[va]).to_numpy())
        k = min(20, A_tr.shape[1] - 1)
        sv = TruncatedSVD(k, random_state=0).fit(A_tr)
        Ztr = pd.DataFrame(sv.transform(A_tr), columns=[f"svd{i}" for i in range(k)], index=Xb.index[tr]); Zva = pd.DataFrame(sv.transform(A_va), columns=Ztr.columns, index=Xb.index[va])
        m0 = gbm(n_estimators=80).fit(Xb.iloc[tr], yx[tr]); p0 = m0.predict(Xb.iloc[va])
        m1 = gbm(n_estimators=80).fit(pd.concat([Xb.iloc[tr], Ztr], axis=1), yx[tr]); p1 = m1.predict(pd.concat([Xb.iloc[va], Zva], axis=1))
        r_base.append(scores(yx[va], p0)["r2"]); r_txt.append(scores(yx[va], p1)["r2"]); resid[va] = yx[va] - p0
        rr = Ridge(alpha=3.0).fit(A_tr, yx[tr] - m0.predict(Xb.iloc[tr])); words_all.append(pd.Series(rr.coef_, index=tf.get_feature_names_out()))
    text_res = (np.mean(r_base), np.mean(r_txt), np.std(r_base), np.std(r_txt))
    fig, ax = plt.subplots(figsize=(6, 3.8)); ax.bar(["review scores\n+ structure", "+ review words\n(TF-IDF, 20 axes)"], [text_res[0], text_res[1]], yerr=[text_res[2], text_res[3]], color=["#4c78a8", "#59a14f"]); ax.set_ylabel("R-squared (borough folds)")
    ax.set_title(f"Review words, {len(tx):,} listings")
    rep.fig(fig, "text_added_value", f"On {len(tx):,} listings with review text, R-squared moves from {text_res[0]:.2f} to {text_res[1]:.2f} ({text_res[1] - text_res[0]:+.3f}) when review words are added; the fold spread is about {max(text_res[2], text_res[3]):.2f}, so the change is {'larger' if abs(text_res[1] - text_res[0]) > max(text_res[2], text_res[3]) else 'smaller'} than noise.", SEC["D"])
    W = pd.concat(words_all, axis=1).mean(axis=1).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.8)); sel = pd.concat([W.head(12), W.tail(12)])
    ax.barh(sel.index, sel.values, color=["#e45756" if v < 0 else "#59a14f" for v in sel.values]); ax.set_xlabel("pushes the price above (+) or below (-) what the columns predict"); ax.set_title("Review words linked with surprise price")
    rep.fig(fig, "text_top_words", f"Words linked with prices ABOVE the column prediction: {', '.join(W.tail(4).index[::-1])}. Words linked with prices below it: {', '.join(W.head(4).index)}. Words are associations only; a word may stand for a place or a size.", SEC["D"])
    rep.result("text experiment R2 without / with words", f"{text_res[0]:.3f} / {text_res[1]:.3f}")
else:
    print("too few listings with review text in this run: text experiment skipped")
    rep.result("text experiment", "skipped, too few listings with text")

# %% [markdown]
# ## E. Occupancy: how busy is a home?
# **Target.** The calendar only shows unavailable nights (booked or host-blocked). I predict the unavailable share of nights 91 to 365 days ahead for active listings. **Why that window:** the first 90 days are used as a persistence rule ("the future looks like the near term"), the dumb rule to beat. `estimated_occupancy` is not used: it is built from review counts (shown in notebook 1).
#
# I cannot validate over time because I have one snapshot of the calendar. Borough folds are the only honest cut I have, and the limitation goes in the README.

# %%
oc = dev[(dev["availability_365"] > 0) & dev["unavail_after90"].notna() & (dev["days90"] > 0)].reset_index(drop=True)
oc = sample(oc, FRAC).reset_index(drop=True); yo = oc["unavail_after90"].to_numpy(); oc["near_unavail"] = oc["u90"] / oc["days90"]
fo_o = make_folds(oc, "borough")
cols_o = [c for c in FACTS if c in oc.columns] + ["log_price"]
cols_rev = cols_o + [c for c in GROUPS["reviews"] + ["number_of_reviews_ltm"]]
def r2o(y_, p_): return 1 - ((y_ - p_) ** 2).sum() / ((y_ - y_.mean()) ** 2).sum()
res_o = {}
with stage("occupancy", 400):
    pers = np.concatenate([oc["near_unavail"].to_numpy()[va] for _, va in fo_o]); ally = np.concatenate([yo[va] for _, va in fo_o])
    res_o["Persistence: next-90-day share"] = r2o(ally, pers)
    res_o["Overall mean"] = np.mean([r2o(yo[va], np.full(len(va), yo[tr].mean())) for tr, va in fo_o])
    for nm, cl in (("LightGBM, listing facts", cols_o), ("LightGBM, + review counts", cols_rev), ("LightGBM, + near-term calendar", cols_rev + ["near_unavail", "availability_30", "availability_90", "min_nights_changes", "n_blocks"])):
        Xo, _ = XY(oc, cl); t = []
        oof = np.full(len(yo), np.nan)
        for tr, va in fo_o:
            mdl = gbm(**best_params).fit(Xo.iloc[tr], yo[tr]); oof[va] = mdl.predict(Xo.iloc[va]); t.append(r2o(yo[va], oof[va]))
        res_o[nm] = np.mean(t)
        if nm.endswith("review counts"): oof_rev = oof.copy()
R = pd.Series(res_o).sort_values()
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(R.index, R.values, color=["#59a14f" if "LightGBM" in k else "#4c78a8" for k in R.index]); ax.set_xlabel("R-squared on unseen boroughs"); ax.set_title(f"Predicting the unavailable share of nights 91-365 days ahead (n={len(oc):,})")
rep.fig(fig, "occupancy_models", f"Listing facts alone explain R-squared {res_o['LightGBM, listing facts']:.2f} of the busy share; adding review counts gives {res_o['LightGBM, + review counts']:.2f}; adding the calendar's own near-term shares gives {res_o['LightGBM, + near-term calendar']:.2f}. The persistence rule alone scores {res_o['Persistence: next-90-day share']:.2f}.", SEC["E"])
for k, v in res_o.items(): rep.result(f"occupancy R2: {k}", float(v))

fig, ax = plt.subplots(figsize=(5.8, 5)); ax.hexbin(oof_rev, yo, gridsize=35, bins="log", cmap="Blues", mincnt=1); ax.plot([0, 1], [0, 1], "--", color="#d62728")
ax.set_xlabel("predicted unavailable share"); ax.set_ylabel("actual unavailable share (nights 91-365 ahead)"); ax.set_title("Occupancy model with review counts")
rho_oo = stats.spearmanr(oof_rev, yo)[0]
rep.fig(fig, "occupancy_pred_vs_actual", f"Predicted against actual busy share has rank correlation {rho_oo:.2f}. Points far from the dashed line are listings whose calendar the facts cannot explain (mostly host blocking).", SEC["E"])

from sklearn.metrics import roc_auc_score
dd = sample(dev, FRAC).reset_index(drop=True); dd["dormant"] = (dd["availability_365"] == 0).astype(int); fod = make_folds(dd, "borough")
aucs = {}
with stage("dormant classifier", 300):
    for nm, cl in (("listing facts", FACTS), ("+ review counts and scores", GROUPS["reviews"] + FACTS + ["number_of_reviews_ltm"])):
        Xd, _ = XY(dd, cl); a_ = []
        for tr, va in fod:
            if dd["dormant"].iloc[va].nunique() < 2: print("fold with one class skipped"); continue
            c = gbm_clf().fit(Xd.iloc[tr], dd["dormant"].iloc[tr]); a_.append(roc_auc_score(dd["dormant"].iloc[va], c.predict_proba(Xd.iloc[va])[:, 1]))
        aucs[nm] = np.mean(a_) if a_ else np.nan
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.bar(list(aucs), list(aucs.values()), color=["#4c78a8", "#59a14f"]); ax.axhline(.5, ls="--", color="#999"); ax.set_ylim(.4, 1); ax.set_ylabel("AUC on unseen boroughs (0.5 = coin flip)"); ax.set_title(f"Is a listing dormant? ({dd['dormant'].mean():.0%} are)")
rep.fig(fig, "dormant_classifier", f"Telling dormant from active listings reaches AUC {aucs['listing facts']:.2f} from facts alone and {aucs['+ review counts and scores']:.2f} with review counts (0.5 is a coin flip). {'Review counts add a lot' if aucs['+ review counts and scores'] - aucs['listing facts'] > .03 else 'Review counts add little'} ({aucs['+ review counts and scores'] - aucs['listing facts']:+.2f} AUC); a dormant home has no recent guests.", SEC["E"])
rep.result("dormant AUC facts / with reviews", f"{aucs['listing facts']:.3f} / {aucs['+ review counts and scores']:.3f}")
print("figures so far:", rep.count())
