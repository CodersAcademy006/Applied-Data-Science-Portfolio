# %% [markdown]
# # Used cars, part 2: how fast does a car lose value, and what predicts its price?
#
# **The story of this notebook.** A used car is worth less each year and each mile. If I can describe that loss in plain numbers (percent per year, percent per 10,000 miles) first, then a price model is a way to add brand, body type, condition and place on top of a curve I already understand. The order is: depreciation first, then dumb rules, then models, then a test of what the junk does to training.
#
# **Only the older listings (`dev`) are used.** The newest 15% are the final exam and stay locked until notebook 03.
#
# **Predicting the log of the price.** A $2,000 error on a $4,000 car is a disaster and on a $40,000 car is a rounding error. On a log scale, equal percent changes are equal distances, so one error number means the same thing at every price. Every model here predicts log price and every score is converted back to dollars and percent.
#
# **Words used here**
# * **Depreciation**: value lost over time. I measure it as percent of price lost per year.
# * **MAE** (mean absolute error): on average, how many dollars the prediction is off.
# * **Typical miss** (median absolute percent error): half of the listings are predicted closer than this percent, half further. One awful miss cannot move it.
# * **Within 20%**: the share of listings predicted within 20% of the asking price.
# * **R2 on log price**: the share of the up and down movement in log price that the model explains. 0 means no better than guessing the middle, 1 means perfect.
# * **Cross-validation (CV)**: split the listings into 3 parts, train on two, test on the third, rotate. I report the mean and the spread (std) of the 3 scores. Here a split keeps every car (all its reposts) in one part.
# * **Robust loss**: a way of training that weighs a huge error about as much as a modest one. The plain way (squared error) is pulled hard by a few bad rows.

# %%
import os, sys, pathlib, warnings, time, json
if os.environ.get("USEDCARS_SAMPLE") == "1": os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from reportkit import Report, stage
from data import load_raw, SMOKE, CLEAN, POST_YEAR
from features import add_features, fit_vocab, split_exam, CATS, NUMS, GROUPS
from models import hgb, ridge, forest, MedianRule, BandRule, cv, score, SEED
from nbutil import paths, say, verdict, usd, N
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep"); _, OUT = paths(HERE); rep = Report(OUT)
df = pd.read_parquet(CLEAN); dev, exam, cut = split_exam(df); n_exam = len(exam); del exam   # the exam rows are dropped from memory here
vocab = fit_vocab(dev); X = add_features(dev, vocab); y = dev.y
sub = dev.sample(min(N["dev"], len(dev)), random_state=0); Xs, ys, gs = X.loc[sub.index], y.loc[sub.index], sub.grp
mid = dev.sample(min(N["mid"], len(dev)), random_state=1); Xm, ym, gm = X.loc[mid.index], y.loc[mid.index], mid.grp
print(f"dev {len(dev):,} listings | CV sample {len(sub):,} | experiment sample {len(mid):,} | exam ({n_exam:,}) not opened")
FAST = dict(max_iter=150, learning_rate=0.15)           # a quicker boosting setting for the many experiments

# %% [markdown]
# ## 1. Depreciation: the shape of the loss
# **Why first:** the model's job is mostly to get this curve right. Seeing it by eye tells me later whether the model learned something sensible.

# %%
D = X.assign(price=dev.price, y=y, type=dev.type, title=dev.title_status, fuel=dev.fuel, trans=dev.transmission, drive=dev.drive, make=dev.manufacturer)
d = D[D.odometer.notna() & (D.age <= 30)]
fig, ax = plt.subplots(figsize=(9, 5))
hb = ax.hexbin(d.age, d.y, gridsize=45, cmap="Blues", mincnt=1, bins="log"); plt.colorbar(hb, label="listings (log scale)")
med = d.groupby("age").y.median(); ax.plot(med.index, med.values, c="#c0504d", lw=2, label="median per year of age")
ax.set_xlabel(f"car age in years ({POST_YEAR} minus model year)"); ax.set_ylabel("log of asking price"); ax.legend(frameon=False)
rep.fig(fig, "price_vs_age_hexbin", f"A car 0 to 1 years old has a median price of {usd(np.exp(med.loc[[0, 1]].mean()))} and a 10-year-old car {usd(np.exp(med.get(10, np.nan)))}. The red line falls steadily and the cloud around it is wide: at the same age, prices span about {np.exp(d[d.age == d.age.median()].y.quantile(.9) - d[d.age == d.age.median()].y.quantile(.1)):.1f}x between the 10th and 90th percentile.", "1. Depreciation: the shape of the loss")

# %%
mp = d.groupby("age").price.median(); a = np.arange(1, min(15, int(mp.index.max())) + 1); a = a[np.isin(a, mp.index)]
slope, icpt = np.polyfit(a, np.log(mp.loc[a].values), 1); yearly = 1 - np.exp(slope)
fig, ax = plt.subplots(figsize=(8.5, 4.5)); ax.scatter(mp.index, mp.values, color="#4c78a8", label="median asking price at this age"); ax.plot(a, np.exp(icpt + slope * a), c="#c0504d", label=f"steady-percent fit: loses {100*yearly:.1f}% a year")
ax.set_xlabel("car age in years"); ax.set_ylabel("median asking price ($)"); ax.legend(frameon=False)
rep.fig(fig, "depreciation_curve", f"A single steady percentage fits ages 1 to {a.max()} with a loss of {100*yearly:.1f}% of the price per year (a price halves about every {np.log(.5)/slope:.1f} years). The dots follow the line closely where the points are dense and drift away at the oldest ages.", "1. Depreciation: the shape of the loss")
rep.result("yearly value loss (%, steady-percent fit, ages 1-15)", round(100 * yearly, 2))

# %% [markdown]
# **Guesses about depreciation, written before the checks**
# * **D1.** A typical car loses between 8% and 20% of its price each year.
# * **D2.** The first 3 years cost more per year than years 4 to 10.
# * **D3.** Pickup trucks hold their value better than sedans.
# * **D4.** A salvage or rebuilt title cuts the price by at least 30% against a clean title at the same age and mileage.
# * **D5.** Diesel cars carry a price premium at the same age and mileage.
# * **D6.** Manual gearboxes carry a discount at the same age and mileage.

# %%
verdict("A typical car loses between 8% and 20% of its price each year.", 0.08 <= yearly <= 0.20, f"The steady-percent fit gives {100*yearly:.1f}% a year.")
g0 = np.log(mp.get(1, np.nan)) - np.log(mp.get(4, np.nan)); g1 = np.log(mp.get(4, np.nan)) - np.log(mp.get(10, np.nan))
e1, e2 = 1 - np.exp(-g0 / 3), 1 - np.exp(-g1 / 6)
verdict("The first 3 years cost more per year than years 4 to 10.", e1 > e2, f"Yearly loss is {100*e1:.1f}% from age 1 to 4 and {100*e2:.1f}% from age 4 to 10.")
# type comparison
ty = d.groupby("type").size(); ty = ty[ty >= 30].index
def yearly_loss(g):
    g = g[g.age.between(1, 15)]; return 1 - np.exp(np.polyfit(g.age, g.y, 1)[0]) if len(g) > 20 else np.nan
tl = d[d.type.isin(ty)].groupby("type").apply(yearly_loss).dropna().sort_values()
tr_ = [t for t in tl.index if t.lower() in ("truck", "pickup")]; se_ = [t for t in tl.index if t.lower() == "sedan"]
if tr_ and se_:
    verdict("Pickup trucks hold their value better than sedans.", tl[tr_].mean() < tl[se_].mean(), f"Yearly loss is {100*tl[tr_].mean():.1f}% for trucks and {100*tl[se_[0]]:.1f}% for sedans.")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for t in tl.index[:8]:
    q = d[d.type == t].groupby("age").y.median(); q = q[q.index <= 15]; ax[0].plot(q.index, q.values, label=f"{t} ({100*tl[t]:.0f}%/yr)")
ax[0].set_xlabel("car age in years"); ax[0].set_ylabel("median log price"); ax[0].legend(fontsize=8, frameon=False, title="body type (yearly loss)")
ax[1].barh(tl.index, 100 * tl.values, color="#4c78a8"); ax[1].set_xlabel("% of price lost per year"); 
rep.fig(fig, "depreciation_by_body_type", f"Yearly loss runs from {100*tl.iloc[0]:.1f}% for '{tl.index[0]}' to {100*tl.iloc[-1]:.1f}% for '{tl.index[-1]}'. Body types differ in where the curve starts as well, so the lines sit at different heights.", "1. Depreciation: the shape of the loss")

# %%
# effects at the same age and mileage: fit log price on age and miles with ordinary least squares, look at the leftovers by group
dd = D[D.odometer.notna()].copy(); A = np.c_[np.ones(len(dd)), dd.age, dd.age ** 2, dd.odometer / 1e4]; coef = np.linalg.lstsq(A, dd.y, rcond=None)[0]; dd["lo"] = dd.y - A @ coef
def eff(col, min_n=30):
    g = dd.groupby(col).lo.agg(["median", "size"]); g = g[g["size"] >= min_n]; g["pct"] = 100 * (np.exp(g["median"]) - 1); return g.sort_values("pct")
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8)); effs = {}
for a_, c, t in zip(ax, ["title", "fuel", "trans", "drive"], ["title status", "fuel", "gearbox", "drive"]):
    e = eff(c, 20 if SMOKE else 100); effs[c] = e; a_.barh(e.index.astype(str), e.pct, color=["#c0504d" if v < 0 else "#4c78a8" for v in e.pct]); a_.axvline(0, c="k", lw=1); a_.set_xlabel("typical price gap at same age and miles (%)"); a_.set_title(t)
rep.fig(fig, "same_age_same_miles_gaps", "At the same age and mileage: " + "; ".join(f"{c} '{effs[c].index[0]}' is {effs[c].pct.iloc[0]:+.0f}% and '{effs[c].index[-1]}' is {effs[c].pct.iloc[-1]:+.0f}%" for c in effs) + ".", "1. Depreciation: the shape of the loss")
sv = effs["title"].pct.reindex([t for t in ("salvage", "rebuilt") if t in effs["title"].index])
if len(sv): verdict("A salvage or rebuilt title cuts the price by at least 30%.", bool((sv <= -30).all()), "Typical gap vs the fitted curve: " + ", ".join(f"{k} {v:+.0f}%" for k, v in sv.items()) + ".")
if "diesel" in effs["fuel"].index: verdict("Diesel cars carry a premium.", effs["fuel"].pct["diesel"] > 0, f"Diesel typical gap {effs['fuel'].pct['diesel']:+.0f}% at the same age and miles.")
if "manual" in effs["trans"].index: verdict("Manual gearboxes carry a discount.", effs["trans"].pct["manual"] < 0, f"Manual typical gap {effs['trans'].pct['manual']:+.0f}% at the same age and miles.")

# %% [markdown]
# **Note 2.1.** The verdict lines above are computed from the data. A wrong guess stays written down as wrong. The "same age and miles" gaps come from a plain curve fitted to log price (age, age squared, and miles), then the leftover is grouped. It is a quick check with no causal claim behind it: a diesel is often a heavier truck, so some of its gap is body type.
#
# ## 2. Brand depreciation and the cost of miles

# %%
top = D.make.value_counts(); top = top[top >= (30 if SMOKE else 400)].head(14).index
bl = D[D.make.isin(top) & D.age.between(1, 15)].groupby("make").apply(lambda g: 1 - np.exp(np.polyfit(g.age, g.y, 1)[0])).sort_values()
bp = D[D.make.isin(top) & D.age.between(2, 6)].groupby("make").price.median().reindex(bl.index)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8)); ax[0].barh(bl.index, 100 * bl.values, color="#4c78a8"); ax[0].set_xlabel("% of price lost per year (ages 1 to 15)")
ax[1].scatter(100 * bl.values, bp.values, s=40, color="#c0504d"); [ax[1].annotate(m, (100 * bl[m], bp[m]), fontsize=8, xytext=(-3 if m == "mercedes-benz" else 3, 3), ha="right" if m == "mercedes-benz" else "left", textcoords="offset points") for m in bl.index]
ax[1].set_xlabel("% of price lost per year"); ax[1].set_ylabel("median price of 2 to 6 year old cars ($)")
rep.fig(fig, "depreciation_by_brand", f"Yearly loss runs from {100*bl.iloc[0]:.1f}% ('{bl.index[0]}') to {100*bl.iloc[-1]:.1f}% ('{bl.index[-1]}') among the {len(bl)} biggest brands. The right panel plots speed of loss against the price of young cars: the correlation is {np.corrcoef(bl.values, bp.values)[0,1]:+.2f}.", "2. Brand depreciation and the cost of miles")

# %%
oo = D[D.odometer.between(0, 300000) & D.age.between(0, 20)]
fig, ax = plt.subplots(figsize=(9, 5)); hb = ax.hexbin(oo.odometer / 1000, oo.y, gridsize=50, cmap="Oranges", mincnt=1, bins="log"); plt.colorbar(hb, label="listings (log scale)")
ax.set_xlabel("odometer (thousand miles)"); ax.set_ylabel("log of asking price")
rep.fig(fig, "price_vs_odometer_hexbin", f"Price falls as miles rise (rank correlation {oo[['odometer','y']].corr(method='spearman').iloc[0,1]:+.2f}), and the cloud is fat: cars with {oo.odometer.median()/1000:.0f}k miles (the median) span {usd(np.exp(oo[oo.odometer.between(.9*oo.odometer.median(), 1.1*oo.odometer.median())].y.quantile(.1)))} to {usd(np.exp(oo[oo.odometer.between(.9*oo.odometer.median(), 1.1*oo.odometer.median())].y.quantile(.9)))} (10th to 90th percentile). Age explains part of that spread.", "2. Brand depreciation and the cost of miles")

# %%
bands = pd.cut(oo.age, [-1, 3, 7, 12, 20], labels=["0-3", "4-7", "8-12", "13-20"]); rows = []
for b, g in oo.groupby(bands, observed=True):
    if len(g) > 40: s_ = np.polyfit(g.odometer / 1e4, g.y, 1)[0]; rows.append((str(b), 100 * (1 - np.exp(s_)), len(g)))
mc = pd.DataFrame(rows, columns=["age band", "pct", "n"])
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.bar(mc["age band"], mc.pct, color="#f58518"); ax.set_xlabel("car age band (years)"); ax.set_ylabel("% of price lost per extra 10,000 miles")
rep.fig(fig, "cost_of_10k_miles", f"Within the youngest age band ({mc['age band'].iloc[0]}) another 10,000 miles costs {mc.pct.iloc[0]:.1f}% of the price; within the oldest ({mc['age band'].iloc[-1]}) it costs {mc.pct.iloc[-1]:.1f}%. Inside a band, age is held roughly steady, so this is the cost of miles alone.", "2. Brand depreciation and the cost of miles")

# %%
ob = pd.cut(oo.odometer / 1000, [0, 25, 50, 75, 100, 150, 200, 300], labels=["0-25", "25-50", "50-75", "75-100", "100-150", "150-200", "200-300"]); ab_ = pd.cut(oo.age, [-1, 2, 4, 7, 10, 15, 20], labels=["0-2", "3-4", "5-7", "8-10", "11-15", "16-20"])
hm = oo.assign(o=ob, a=ab_).groupby(["a", "o"], observed=True).price.median().unstack()
fig, ax = plt.subplots(figsize=(9, 5)); sns.heatmap(hm / 1000, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "median price ($ thousands)"}); ax.set_xlabel("odometer (thousand miles)"); ax.set_ylabel("car age (years)")
rep.fig(fig, "age_by_miles_heatmap", f"Median price runs from {usd(hm.stack().max())} (age {hm.stack().idxmax()[0]} years, {hm.stack().idxmax()[1]} thousand miles) down to {usd(hm.stack().min())} (age {hm.stack().idxmin()[0]} years, {hm.stack().idxmin()[1]} thousand miles). Reading across a row shows the cost of miles at one age, down a column the cost of age at one mileage.", "2. Brand depreciation and the cost of miles")

# %% [markdown]
# ## 3. Dumb rules first
# **Why:** a model only matters if it beats a rule a person could write in a minute. Each rule predicts the middle log price of a group of similar listings in the training part. When a group is too small, the rule falls back to a shorter group.
# * **Rule A**: the middle price of everything (one number).
# * **Rule B**: the middle price of the brand.
# * **Rule C**: the middle price of brand and age band.
# * **Rule D**: the middle price of brand, model and age band, falling back step by step.

# %%
rules = {"A: one number": MedianRule(()), "B: brand": MedianRule((("manufacturer",),)),
         "C: brand + age band": BandRule((("manufacturer", "age_band"), ("manufacturer",))),
         "D: brand + model + age band": BandRule((("manufacturer", "model_g", "age_band"), ("manufacturer", "age_band"), ("manufacturer",)))}
bres = {}
with stage("rules", 300):
    for k, m in rules.items(): bres[k] = cv(m, Xs, ys, gs)
bt = pd.DataFrame({k: {"mae": v.mae.mean(), "mae_sd": v.mae.std(), "mdape": v.mdape.mean(), "mdape_sd": v.mdape.std(), "within20": v.within20.mean(), "r2log": v.r2log.mean()} for k, v in bres.items()}).T
best_rule = bt.mdape.idxmin()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); ax[0].bar(bt.index, bt.mae, yerr=bt.mae_sd, capsize=4, color="#4c78a8"); ax[0].set_ylabel("average miss ($)"); ax[1].bar(bt.index, 100 * bt.mdape, yerr=100 * bt.mdape_sd, capsize=4, color="#f58518"); ax[1].set_ylabel("typical miss (% of price)")
for a_ in ax: plt.setp(a_.get_xticklabels(), rotation=25, ha="right", fontsize=8)
rep.fig(fig, "baseline_rules", f"The one-number rule misses by a typical {100*bt.mdape.iloc[0]:.0f}%. Adding brand, age band and model brings the typical miss to {100*bt.mdape.iloc[-1]:.0f}% (average miss {usd(bt.mae.iloc[-1])}). The best rule is '{best_rule}'. Whiskers are the spread over 3 folds.", "3. Dumb rules and honest testing")
rep.result("best simple rule", best_rule); rep.result("best simple rule typical miss (CV)", round(float(bt.mdape.min()), 4)); bt.round(3)

# %% [markdown]
# ## 4. Honest testing: why the same car must not sit on both sides
# **The trap:** the same car is often posted several times. A random split puts one post in training and its twin in testing, so the model is quizzed on a car it has already seen. **The check:** the same model scored two ways, a random split (cars shared) and a split that keeps each car on one side.

# %%
rng = np.random.default_rng(0)
with stage("leak", 600):
    t_rand = cv(hgb(**FAST), Xs, ys, pd.Series(rng.permutation(len(ys)), index=ys.index)); t_grp = cv(hgb(**FAST), Xs, ys, gs)
fig, ax = plt.subplots(figsize=(7, 4)); vals = [t_rand.mdape.mean(), t_grp.mdape.mean()]; ax.bar(["random split\n(twins on both sides)", "cars kept together\n(honest)"], [100 * v for v in vals], yerr=[100 * t_rand.mdape.std(), 100 * t_grp.mdape.std()], capsize=6, color=["#c0504d", "#4c78a8"]); ax.set_ylabel("typical miss (% of price), lower is better")
gap = t_grp.mdape.mean() - t_rand.mdape.mean()
rep.fig(fig, "random_vs_car_grouped_split", f"The same model shows a typical miss of {100*vals[0]:.1f}% with a random split and {100*vals[1]:.1f}% when each car stays on one side ({100*gap:+.1f} points). " + ("The honest number is the higher one." if gap > 0 else "Here the two are close, so reposts have little effect in this sample."), "3. Dumb rules and honest testing")
rep.result("typical miss, random split", round(float(vals[0]), 4)); rep.result("typical miss, cars kept together", round(float(vals[1]), 4))

# %% [markdown]
# ## 5. Plain loss against robust loss, and what the junk does
# **The idea.** Squared error punishes a big miss with the square of its size, so one listing with a $1 price (log price near 0, against 9 for a normal car) pulls the whole fit toward it. Absolute error counts a miss by its size, so one wild row matters far less. I train four ways and score all of them on **clean** held-out listings:
# * clean training rows only, with plain loss or robust loss;
# * clean training rows **plus** the junk rows I removed in notebook 01 (target = log of price + 1, so $0 becomes 0), with plain loss or robust loss.
#
# **Why it matters:** this shows how much cleaning buys, and whether a robust loss could have saved me if I had not cleaned.

# %%
rawj = load_raw(); junk = rawj.loc[~rawj.index.isin(df.index) & (rawj.posting_date < cut)]
junk = junk.sample(min(N["junk"], len(junk)), random_state=0)
Xj = add_features(junk, vocab); yj = np.log1p(junk.price.fillna(0).clip(upper=1e10))
# junk rows are in the training part of every fold
combo = {}
with stage("junk x loss", 900):
    for loss in ("squared_error", "absolute_error"):
        for with_junk in (False, True):
            t = cv(hgb(loss=loss, **FAST), Xm, ym, gm, extra=(Xj, yj) if with_junk else None); combo[(loss, with_junk)] = t
ct = pd.DataFrame({f"{'plain' if l == 'squared_error' else 'robust'} loss, {'with junk' if j else 'clean only'}": {"mdape": t.mdape.mean(), "sd": t.mdape.std(), "mae": t.mae.mean(), "within20": t.within20.mean()} for (l, j), t in combo.items()}).T
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.bar(ct.index, 100 * ct.mdape, yerr=100 * ct.sd, capsize=5, color=["#4c78a8", "#c0504d", "#54a24b", "#f58518"]); ax.set_ylabel("typical miss on clean listings (%)"); plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
pc_, rc_ = ct.loc["plain loss, clean only", "mdape"], ct.loc["robust loss, clean only", "mdape"]
hurt = ct.loc["plain loss, with junk", "mdape"] - ct.loc["plain loss, clean only", "mdape"]; saved = ct.loc["plain loss, with junk", "mdape"] - ct.loc["robust loss, with junk", "mdape"]
rep.fig(fig, "plain_vs_robust_loss_with_junk", f"Adding {len(junk):,} junk rows to training moves the typical miss by {100*hurt:+.1f} points with plain loss. Switching to robust loss on the dirty data lowers the miss by {100*saved:.1f} points" + (" (more than the damage, because robust loss also does better than plain loss on clean data)" if saved > hurt else "") + f". On clean data alone, plain loss gives {100*pc_:.1f}% and robust loss {100*rc_:.1f}%.", "4. Plain loss, robust loss and the cost of junk")
best_loss = "absolute_error" if ct.loc["robust loss, clean only", "mdape"] < ct.loc["plain loss, clean only", "mdape"] else "squared_error"
say(f"**Decision.** On clean training data the better loss is **{best_loss.replace('_', ' ')}**. It goes into the final model. (The decision is the lower typical miss on clean rows; a gap smaller than the fold spread is a tie.)")
rep.result("final loss", best_loss); ct.round(4)

# %%
fig, ax = plt.subplots(figsize=(9, 4)); fold = pd.DataFrame({k: v.mdape.values for k, v in zip(ct.index, combo.values())})
for i, c in enumerate(fold.columns): ax.scatter([i] * len(fold), 100 * fold[c], s=40, color="#4c78a8")
ax.set_xticks(range(len(fold.columns))); ax.set_xticklabels(fold.columns, rotation=15, ha="right"); ax.set_ylabel("typical miss in each of the 3 folds (%)")
rep.fig(fig, "loss_folds", f"Each dot is one fold. The spread inside one setting is up to {100*(fold.max()-fold.min()).max():.1f} points, so a gap between two settings smaller than that is within noise.", "4. Plain loss, robust loss and the cost of junk")

# %% [markdown]
# ## 6. Model families, all with the same test
# Ridge regression is a straight-line model with a brake on large coefficients. A random forest averages many decision trees. Gradient boosting builds trees one after another, each fixing the last one's mistakes.

# %%
zoo = {"Ridge (straight lines)": ridge(), "Random forest": forest(n=40), "Gradient boosting": hgb(loss=best_loss, **FAST)}
zres, ztime = {}, {}
with stage("zoo", 900):
    for k, m in zoo.items():
        t0 = time.time(); zres[k] = cv(m, Xm, ym, gm); ztime[k] = time.time() - t0
base_m = cv(rules[best_rule], Xm, ym, gm); zres = {f"Best rule ({best_rule[:1]})": base_m, **zres}; ztime = {f"Best rule ({best_rule[:1]})": 0.0, **ztime}
zt = pd.DataFrame({k: {"mdape": v.mdape.mean(), "sd": v.mdape.std(), "mae": v.mae.mean(), "within20": v.within20.mean(), "r2log": v.r2log.mean(), "sec": ztime[k]} for k, v in zres.items()}).T
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); ax[0].bar(zt.index, 100 * zt.mdape, yerr=100 * zt.sd, capsize=4, color="#4c78a8"); ax[0].set_ylabel("typical miss (%)")
ax[1].bar(zt.index, 100 * zt.within20, color="#54a24b"); ax[1].set_ylabel("% of listings predicted within 20%"); ax[2].bar(zt.index, zt.sec, color="#f58518"); ax[2].set_ylabel("seconds for 3 folds")
for a_ in ax: plt.setp(a_.get_xticklabels(), rotation=25, ha="right", fontsize=8)
bm = zt.mdape.drop(zt.index[0]).idxmin()
rep.fig(fig, "model_families", f"'{bm}' has the lowest typical miss ({100*zt.mdape[bm]:.1f}% against {100*zt.mdape.iloc[0]:.1f}% for the best rule). It puts {100*zt.within20[bm]:.0f}% of listings within 20% of the asking price. Fit time for 3 folds runs from {zt.sec.drop(zt.index[0]).min():.1f} to {zt.sec.max():.1f} seconds.", "5. Models, experiments and tuning")
zt.round(3)

# %% [markdown]
# ## 7. Experiments: one change at a time
# Each experiment changes one thing against the same fast boosting setup and the same 3 folds. A change helps only if it beats the spread between folds.
# * **E1.** Learn the dollar price directly, with no log.
# * **E2.** Read categories (brand, state, ...) as plain numbers in alphabetical order, with no label handling.
# * **E3.** Leave out the model name (the messy text field).

# %%
base_t = cv(hgb(loss=best_loss, **FAST), Xm, ym, gm)
e1 = cv(TransformedTargetRegressor(hgb(loss="squared_error", **FAST), func=np.exp, inverse_func=lambda p: np.log(np.clip(p, 1, None))), Xm, ym, gm)
e2 = cv(hgb(loss=best_loss, native_cats=False, **FAST), Xm, ym, gm)
cats3 = [c for c in CATS if c != "model_g"]; e3 = cv(hgb(cats=cats3, nums=NUMS, loss=best_loss, **FAST), Xm, ym, gm)
ex = pd.DataFrame({k: {"mdape": v.mdape.mean(), "sd": v.mdape.std()} for k, v in {"baseline setup": base_t, "E1 dollar target": e1, "E2 categories as numbers": e2, "E3 no model name": e3}.items()}).T
fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(ex.index, 100 * ex.mdape, yerr=100 * ex.sd, capsize=5, color=["#4c78a8"] + ["#f58518"] * 3); ax.set_ylabel("typical miss (%)"); plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
rep.fig(fig, "experiments", "Typical miss: " + ", ".join(f"{k} {100*v.mdape:.1f}%" for k, v in ex.iterrows()) + f". The biggest change from the baseline is {100*(ex.mdape - ex.mdape.iloc[0]).abs().max():.1f} points, against a fold spread of {100*ex.sd.iloc[0]:.1f}.", "5. Models, experiments and tuning")

# %% [markdown]
# ## 8. Ablation: which group of columns earns its place?
# **Why:** removing a whole group and watching the score tells me what the model truly leans on. A group that can go without harm is clutter.

# %%
rows = []
with stage("ablation", 900):
    for gname, cols in GROUPS.items():
        t = cv(hgb(cats=[c for c in CATS if c not in cols], nums=[c for c in NUMS if c not in cols], loss=best_loss, **FAST), Xm, ym, gm); rows.append((gname, t.mdape.mean() - base_t.mdape.mean(), t.mdape.std()))
ab = pd.DataFrame(rows, columns=["dropped", "delta", "sd"]).sort_values("delta")
fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(ab.dropped, 100 * ab.delta, xerr=100 * ab.sd, color=["#c0504d" if v > 0 else "#4c78a8" for v in ab.delta], capsize=3); ax.axvline(0, c="k", lw=1); ax.set_xlabel("typical miss gets worse by (percentage points) when this group is removed")
rep.fig(fig, "ablation", f"Removing '{ab.dropped.iloc[-1]}' hurts most (+{100*ab.delta.iloc[-1]:.1f} points). Removing '{ab.dropped.iloc[0]}' changes the typical miss by {100*ab.delta.iloc[0]:+.2f} points, which is {'within' if abs(ab.delta.iloc[0]) < ab.sd.iloc[0] else 'beyond'} the fold spread.", "5. Models, experiments and tuning")

# %% [markdown]
# ## 9. Tuning on a small sample
# **Why a small sample:** tuning means many fits. The settings that work on 40,000 rows are a good guide for 330,000, so I search on about 10% of the rows, then check the winner on a bigger sample. The search is random, with a fixed seed, over learning speed, tree size, minimum rows per leaf and a penalty on large leaf values.

# %%
small = sub.sample(min(N["tune"], len(sub)), random_state=2); Xt, yt, gt = X.loc[small.index], y.loc[small.index], small.grp
grid = dict(learning_rate=[.05, .1, .15], max_leaf_nodes=[15, 31, 63, 127], min_samples_leaf=[20, 50, 100], l2_regularization=[0, 1, 10])
rs = np.random.default_rng(SEED); tr = []
with stage("tuning", 900):
    for i in range(N["tune_iters"]):
        p = {k: v[rs.integers(len(v))] for k, v in grid.items()}; t = cv(hgb(loss=best_loss, max_iter=200, **p), Xt, yt, gt); tr.append({**p, "mdape": t.mdape.mean(), "sd": t.mdape.std()})
tr = pd.DataFrame(tr).sort_values("mdape"); bestp = {k: (float(tr.iloc[0][k]) if k in ("learning_rate", "l2_regularization") else int(tr.iloc[0][k])) for k in grid}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); ax[0].scatter(range(len(tr)), 100 * tr.mdape, color="#4c78a8"); ax[0].errorbar(range(len(tr)), 100 * tr.mdape, yerr=100 * tr.sd, fmt="none", c="gray"); ax[0].set_xlabel("settings tried, best first"); ax[0].set_ylabel("typical miss (%)")
ax[1].scatter(tr.max_leaf_nodes, 100 * tr.mdape, c=tr.learning_rate, cmap="viridis", s=60); ax[1].set_xlabel("max leaves per tree"); ax[1].set_ylabel("typical miss (%)"); ax[1].set_title("colour = learning rate")
rep.fig(fig, "tuning_search", f"Across {len(tr)} random settings the typical miss runs from {100*tr.mdape.min():.1f}% to {100*tr.mdape.max():.1f}%. The best used learning rate {bestp['learning_rate']}, {bestp['max_leaf_nodes']} leaves and at least {bestp['min_samples_leaf']} rows per leaf. The fold spread of the best is {100*tr.iloc[0].sd:.1f} points.", "5. Models, experiments and tuning")
dflt = cv(hgb(loss=best_loss, max_iter=200), Xm, ym, gm); tuned = cv(hgb(loss=best_loss, max_iter=200, **bestp), Xm, ym, gm)
tuned_wins = tuned.mdape.mean() < dflt.mdape.mean()
final_params = {"loss": best_loss, "max_iter": 200, **(bestp if tuned_wins else {})}
say(f"**Check on the bigger sample:** default settings {100*dflt.mdape.mean():.2f}% against tuned {100*tuned.mdape.mean():.2f}% typical miss. {'The tuned settings win and become the final model.' if tuned_wins else 'The tuned settings do not win here, so the defaults stay.'}")
rep.result("final params (json)", json.dumps(final_params)); rep.result("tuned settings beat defaults", bool(tuned_wins))

# %% [markdown]
# ## 10. More data against better tricks
# **Why:** if the score keeps improving as I add rows, more data is the cheapest upgrade. If it flattens, more clever tuning pays more.

# %%
tr_i, ho_i = next(GroupKFold(3).split(Xs, ys, gs)); order = np.random.default_rng(0).permutation(tr_i); sizes = [s for s in N["lc"] if s <= len(order)] or [len(order)]
lc = []
for s in sizes:
    m = hgb(**final_params).fit(Xs.iloc[order[:s]], ys.iloc[order[:s]]); lc.append((s, score(ys.iloc[order[:s]], m.predict(Xs.iloc[order[:s]]))["mdape"], score(ys.iloc[ho_i], m.predict(Xs.iloc[ho_i]))["mdape"]))
lc = pd.DataFrame(lc, columns=["n", "train", "test"])
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.plot(lc.n, 100 * lc.train, marker="o", label="on the rows it trained on"); ax.plot(lc.n, 100 * lc.test, marker="s", label="on unseen cars"); ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("typical miss (%)"); ax.legend(frameon=False)
rep.fig(fig, "learning_curve", f"From {lc.n.iloc[0]:,} to {lc.n.iloc[-1]:,} training rows the typical miss on unseen cars goes from {100*lc.test.iloc[0]:.1f}% to {100*lc.test.iloc[-1]:.1f}%. The gap to the training score ({100*lc.train.iloc[-1]:.1f}%) is {100*(lc.test.iloc[-1]-lc.train.iloc[-1]):.1f} points.", "5. Models, experiments and tuning")

# %% [markdown]
# ## 11. The chosen model, checked on out-of-fold predictions
# **Out-of-fold** means every prediction comes from a model that never saw that car. It is the closest thing to the exam I can build without opening the exam.

# %%
with stage("oof", 900): oof_t, oof = cv(hgb(**final_params), Xs, ys, gs, return_oof=True)
res = ys.values - oof
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); hb = ax[0].hexbin(oof, ys.values, gridsize=50, cmap="Blues", mincnt=1, bins="log"); lim = [ys.min(), ys.max()]; ax[0].plot(lim, lim, c="#c0504d"); ax[0].set_xlabel("predicted log price (unseen cars)"); ax[0].set_ylabel("actual log price")
ax[1].hist(np.clip(np.exp(res) - 1, -1, 2) * 100, bins=100, color="#4c78a8"); ax[1].set_xlabel("miss in % of the asking price (clipped at -100% and +200%)"); ax[1].axvline(0, c="k")
rep.fig(fig, "oof_predicted_vs_actual", f"On unseen cars (3-fold) the typical miss is {100*oof_t.mdape.mean():.1f}% and {100*oof_t.within20.mean():.0f}% of listings land within 20%. The average miss is {usd(oof_t.mae.mean())}. The red line is a perfect prediction.", "5. Models, experiments and tuning")
rep.result("final model typical miss (CV, 3 folds)", round(float(oof_t.mdape.mean()), 4)); rep.result("final model typical miss spread (std over folds)", round(float(oof_t.mdape.std()), 4)); rep.result("final model within 20% (CV)", round(float(oof_t.within20.mean()), 4))

# %%
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.scatter(range(3), 100 * oof_t.mdape, s=60, color="#4c78a8", label="final model"); ax.scatter(range(3), 100 * base_m.mdape.iloc[:3].values if len(base_m) >= 3 else [np.nan] * 3, s=60, color="#c0504d", label="best rule (on the experiment sample)")
ax.set_xticks(range(3)); ax.set_xticklabels([f"fold {i+1}" for i in range(3)]); ax.set_ylabel("typical miss (%)"); ax.legend(frameon=False)
rep.fig(fig, "per_fold_model_vs_rule", f"In every fold the model's typical miss ({100*oof_t.mdape.min():.1f}% to {100*oof_t.mdape.max():.1f}%) is {'below' if oof_t.mdape.max() < base_m.mdape.min() else 'not always below'} the best rule's ({100*base_m.mdape.min():.1f}% to {100*base_m.mdape.max():.1f}%).", "5. Models, experiments and tuning")

# %% [markdown]
# ## What I take into notebook 03
# 1. Final settings and loss are stored in `reports/results.json` (the 'final params' line). The exam model is refit on all dev listings.
# 2. The best simple rule is stored too, so the exam compares the model with it.
# 3. Nothing here looked at the exam listings.

# %%
print("figures so far:", rep.count())
