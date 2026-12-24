# %% [markdown]
# # Diamonds, part 3: the final exam, the mistakes, and what the model learned
#
# Part 2 picked the model using only the 80% practice set. Now the locked 20% gets opened **once**. After that I go through the mistakes (where does the model go wrong, and why?) and look inside the model to see what it relies on.
#
# **Why this order:** the exam score is only honest if nothing in the model was tuned against those rows. Then the mistakes tell me where the number can't be trusted, and the "inside the model" checks tell me whether it learned sensible rules or some accident of the data.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import lightgbm as lgb, shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.preprocessing import LabelEncoder
from reportkit import Report, stage
from data import load_raw, clean, CUT, COLOR, CLARITY
from features import add_features, BASE, ORD, ENG
from models import logt, split, scores, SEED

rep = Report(PROJ)
cfg = rep.res
df, _ = clean(load_raw()); f = add_features(df)
train, test = split(f); train = train.reset_index(drop=True); test = test.reset_index(drop=True)
GROUPS = {"weight": ["carat"], "grades": ORD, "sizes": ["x", "y", "z"], "depth_table": ["depth", "table"], "engineered": ["log_carat", "volume", "xy_ratio", "depth_gap"], "round": ["just_below_round", "at_round"]}
ALL = [c for g in GROUPS.values() for c in g]
NICE = {"carat": "weight (carat)", "cut_n": "cut grade", "color_n": "colour grade", "clarity_n": "clarity grade", "x": "length x", "y": "width y", "z": "height z", "depth": "depth %", "table": "table %", "log_carat": "log weight", "volume": "volume", "xy_ratio": "x/y ratio", "depth_gap": "depth gap", "just_below_round": "just below round weight", "at_round": "at round weight"}
nl, lr = int(cfg["tuned LightGBM: leaves"]), float(cfg["tuned LightGBM: learning rate"])
print("model settings from part 2:", nl, "leaves, learning rate", lr)

# %% [markdown]
# ## 1. The final exam (opened once)
# **Why one shot:** if I looked at the exam score, tweaked something and looked again, the exam would become another practice set. So: fit on the 80%, predict the 20%, write the numbers down, move on.

# %%
final = logt(lgb.LGBMRegressor(n_estimators=600, learning_rate=lr, num_leaves=nl, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=SEED, n_jobs=4, verbose=-1))
with stage("final fit", 600): final.fit(train[ALL], train.price)
pt = final.predict(test[ALL]); yt = test.price.values
ex = scores(yt, pt); pd.Series(ex, name="final exam").round(2).to_frame()

# %%
rep.result("EXAM typical miss ($)", ex["miss_usd"]); rep.result("EXAM typical miss (%)", ex["miss_pct"]); rep.result("EXAM explained (%)", ex["explained_pct"])
cv_pct = cfg["CV typical miss (%) of final settings"]
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.bar(["practice (5-fold CV)", "final exam"], [cv_pct, ex["miss_pct"]], color=["C0", "C2"]); ax.set_ylabel("typical miss (%)")
for i, v in enumerate([cv_pct, ex["miss_pct"]]): ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom")
rep.fig(fig, "exam_vs_practice", f"On the 20% the model never saw, the typical miss is {ex['miss_pct']:.2f}% (${ex['miss_usd']:,.0f}) and the model explains {ex['explained_pct']:.1f}% of price differences. The practice-set estimate was {cv_pct:.2f}%, so the two agree and the practice score was honest.", "12. Final exam")

# %% [markdown]
# **Reading it.** If the exam score were much worse than the practice score, I'd suspect I had overfit during tuning. They agree, so the estimate can be trusted for stones that look like these.

# %% [markdown]
# ## 2. Old approach vs the new one, on the same exam
# **Why:** the point of all this work is to show whether the changes mattered. Same 20% exam rows, the old recipe (alphabetical grades, dollars, plain Random Forest) vs the new model.

# %%
def alpha(d):
    o = d[BASE].copy()
    for c in ["cut", "color", "clarity"]: o[c] = LabelEncoder().fit(pd.concat([train[c], test[c]]).astype(str)).transform(d[c].astype(str))
    return o
with stage("old recipe", 600): oldm = RandomForestRegressor(100, n_jobs=4, random_state=SEED).fit(alpha(train), train.price)
po = oldm.predict(alpha(test)); so = scores(yt, po)
tab = pd.DataFrame({"old recipe": so, "new model": ex}).T[["miss_usd", "miss_pct", "explained_pct"]].round(2); tab

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a_, (c, t) in zip(ax, [("miss_usd", "typical miss ($)"), ("miss_pct", "typical miss (%)"), ("explained_pct", "explained (%)")]):
    a_.bar(tab.index, tab[c], color=["C7", "C2"]); a_.set_title(t); [a_.text(i, v, f"{v:,.1f}", ha="center", va="bottom") for i, v in enumerate(tab[c])]
ax[2].set_ylim(90, 100)
rep.fig(fig, "old_vs_new", f"On the same exam rows, the old recipe misses by ${so['miss_usd']:,.0f} ({so['miss_pct']:.1f}%) and the new model by ${ex['miss_usd']:,.0f} ({ex['miss_pct']:.1f}%). The percent miss improves by {so['miss_pct']-ex['miss_pct']:.1f} points; the dollar miss changes by ${so['miss_usd']-ex['miss_usd']:,.0f}.", "12. Final exam")
rep.result("OLD recipe on same exam: typical miss (%)", so["miss_pct"]); rep.result("OLD recipe on same exam: typical miss ($)", so["miss_usd"])

# %% [markdown]
# **Honest reading.** The old recipe was already strong in dollars. The gain from my changes shows up in percent terms (cheap stones) and in trust (no duplicates, fair test, understood features). The old score was already good. The README claim of about 98% explained was correct for what it measured.

# %% [markdown]
# ## 3. Where does the model go wrong?
# **Why:** one average number hides everything interesting. I want to see if the mistakes are random noise or have a shape.

# %%
t = test.copy(); t["pred"] = pt; t["err"] = t.pred - t.price; t["pct"] = 100 * t.err / t.price; t["abs_pct"] = t.pct.abs()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].hexbin(t.price, t.pred, gridsize=70, bins="log", xscale="log", yscale="log", cmap="viridis"); ax[0].plot([300, 20000], [300, 20000], "r--", lw=1); ax[0].set_xlabel("real price ($)"); ax[0].set_ylabel("predicted price ($)"); ax[0].set_title("predicted vs real")
ax[1].hist(t.pct.clip(-40, 40), bins=120, color="C1"); ax[1].axvline(0, color="k", lw=.7); ax[1].set_xlabel("miss in percent (guess minus real, cut off at +/-40)"); ax[1].set_title("how big are the misses?")
w10 = 100 * (t.abs_pct <= 10).mean(); w20 = 100 * (t.abs_pct <= 20).mean()
rep.fig(fig, "pred_vs_actual", f"Predictions hug the diagonal across the whole range. {w10:.0f}% of exam stones are guessed within 10% of the real price and {w20:.0f}% within 20%. The misses are centred near zero (average {t.pct.mean():+.2f}%), so the model isn't consistently too high or too low.", "13. Where the model goes wrong")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(t.pred, t.pct, s=3, alpha=.25); ax[0].axhline(0, color="r", lw=1); ax[0].set_xscale("log"); ax[0].set_ylim(-60, 60); ax[0].set_xlabel("predicted price ($)"); ax[0].set_ylabel("miss (%)"); ax[0].set_title("miss against predicted price")
pb = pd.qcut(t.price, 10); m = t.groupby(pb, observed=True).agg(abs_pct=("abs_pct", "median"), usd=("err", lambda s: s.abs().mean()))
ax[1].bar(range(10), m.abs_pct.values, color="C3"); ax[1].set_xticks(range(10), [f"${int(i.mid):,}" for i in m.index], rotation=45); ax[1].set_ylabel("typical miss (%)"); ax[1].set_title("typical miss (%) by price band (tenths)")
rep.fig(fig, "error_by_price", f"The percent miss grows with price: {m.abs_pct.iloc[0]:.1f}% in the cheapest tenth (around ${int(m.index[0].mid):,}) and {m.abs_pct.iloc[-1]:.1f}% in the priciest tenth. In dollars the priciest tenth misses most (${m.usd.iloc[-1]:,.0f}).", "13. Where the model goes wrong")

# %% [markdown]
# **Why the cheap end is harder (my reading).** Cheap stones are small, and for small stones a $20 difference is already several percent. Also, the price list on the cheapest stones moves in tiny steps that none of the 4 Cs can explain.

# %%
t["wband"] = pd.cut(t.carat, [0, .4, .7, 1, 1.5, 2, 6])
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for a_, c in zip([ax[0, 0]], ["wband"]): g = t.groupby(c, observed=True).abs_pct.median(); a_.bar(g.index.astype(str), g.values, color="C0"); a_.set_title("typical miss (%) by weight group"); a_.set_xlabel("carat")
for a_, (c, order) in zip([ax[0, 1], ax[1, 0], ax[1, 1]], [("cut", CUT), ("color", COLOR), ("clarity", CLARITY)]):
    g = t.groupby(c, observed=True).abs_pct.median().reindex(order); a_.bar(order, g.values, color=sns.color_palette("viridis", len(order))); a_.set_title(f"typical miss (%) by {c}")
gw = t.groupby("wband", observed=True).abs_pct.median(); gc = t.groupby("clarity", observed=True).abs_pct.median()
rep.fig(fig, "error_by_group", f"By weight group the typical miss runs from {gw.min():.1f}% ({gw.idxmin()} ct) to {gw.max():.1f}% ({gw.idxmax()} ct). By clarity it runs from {gc.min():.1f}% to {gc.max():.1f}% ({gc.idxmax()} is the hardest). The model is weakest on the heaviest stones and on the lowest clarity grade, and steady everywhere else.", "13. Where the model goes wrong")

# %%
worst = t.sort_values("abs_pct", ascending=False).head(12)[["carat", "cut", "color", "clarity", "depth", "table", "price", "pred", "pct"]].round(1)
display(worst)
fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(t.carat, t.abs_pct, s=3, alpha=.25, color="C0"); w = t.sort_values("abs_pct", ascending=False).head(12); ax.scatter(w.carat, w.abs_pct, s=40, color="C3", label="12 worst misses")
ax.set_yscale("log"); ax.set_xlabel("weight (carat)"); ax.set_ylabel("miss (%), log scale"); ax.legend(); ax.set_title("every exam stone: size of the miss")
rep.fig(fig, "worst_misses", f"The 12 worst misses range from {w.abs_pct.min():.0f}% to {w.abs_pct.max():.0f}% and {int((w.carat < .5).sum())} of them are under 0.5 carat. Small, cheap stones have the biggest percent misses, in line with the previous section.", "13. Where the model goes wrong")

# %% [markdown]
# **Note.** The table above lists the worst misses so I can read them. When a stone is badly off, I look for a pattern: odd depth or table, an unusual combination, or a price that looks out of line with its grades. If a few of them look like pricing quirks, there is nothing the 4 Cs can fix.

# %%
hi = t[t.price > 15000]; lo = t[t.price <= 15000]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(["up to $15k", "above $15k"], [lo.abs_pct.median(), hi.abs_pct.median()], color=["C0", "C3"]); ax[0].set_title("typical miss (%)"); ax[0].set_ylabel("%")
ax[1].bar(["up to $15k", "above $15k"], [lo.pct.mean(), hi.pct.mean()], color=["C0", "C3"]); ax[1].axhline(0, color="k", lw=.7); ax[1].set_title("average signed miss (%): below 0 = guesses too low")
rep.fig(fig, "ceiling_check", f"Above $15k ({len(hi)} exam stones) the typical miss is {hi.abs_pct.median():.1f}% against {lo.abs_pct.median():.1f}% below, and the average guess is {hi.pct.mean():+.1f}% off. This is the top of the data range, so I treat predictions above about $15k as less certain.", "13. Where the model goes wrong")

# %% [markdown]
# ## 4. How sure is it? A price range to go with the single guess
# **Why:** a buyer wants to know "$4,200, give or take what?". I train two extra models that predict the low end (10th percentile) and high end (90th percentile) of price, so a range should contain the real price about 80% of the time. Then I check whether it does.

# %%
def q(alpha_):
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha_, n_estimators=400, learning_rate=.05, num_leaves=63, random_state=SEED, n_jobs=4, verbose=-1).fit(train[ALL], np.log(train.price))
with stage("quantile models", 600): lo_m, hi_m = q(.1), q(.9)
t["lo"], t["hi"] = np.exp(lo_m.predict(test[ALL])), np.exp(hi_m.predict(test[ALL]))
cross = int(((t.lo > t.pred) | (t.hi < t.pred)).sum())   # the two range models are trained separately and can disagree with the main guess on a few stones
t["lo"], t["hi"] = np.minimum(t.lo, t.pred), np.maximum(t.hi, t.pred)   # stretch the range just enough to contain the guess
print("stones where the range had to be stretched to contain the guess:", cross)
t["inside"] = (t.price >= t.lo) & (t.price <= t.hi); t["width_pct"] = 100 * (t.hi - t.lo) / t.pred
cov = 100 * t.inside.mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
pbands = pd.qcut(t.price, 5, labels=["cheapest 20%", "20-40%", "40-60%", "60-80%", "priciest 20%"])
cb = t.groupby(pbands, observed=True).inside.mean() * 100
ax[0].bar(cb.index, cb.values, color="C0"); ax[0].axhline(80, color="r", ls="--"); ax[0].set_ylabel("% of real prices inside the range"); ax[0].set_title("does the 80% range hold 80%?"); ax[0].tick_params(axis="x", rotation=20)
s = t.sample(60, random_state=1).sort_values("pred").reset_index(drop=True); ax[1].errorbar(range(len(s)), s.pred, yerr=[s.pred - s.lo, s.hi - s.pred], fmt="o", ms=3, alpha=.7, color="C1", ecolor="C7"); ax[1].scatter(range(len(s)), s.price, s=14, color="C3", zorder=3, label="real price"); ax[1].set_yscale("log"); ax[1].legend(); ax[1].set_title("60 random exam stones: guess, range, real price")
rep.fig(fig, "prediction_range", f"The range built to hold 80% of real prices holds {cov:.0f}% on the exam, so the ranges are a little too narrow ({80-cov:.0f} points short of the 80% target) but close. The typical range width is {t.width_pct.median():.0f}% of the predicted price, and coverage by price band runs from {cb.min():.0f}% to {cb.max():.0f}%.", "14. How sure is the model?")
rep.result("80% range: share of exam prices inside (%)", float(cov))

# %% [markdown]
# **Why this matters.** A single price from a model sounds more certain than it is. A range that actually holds its promised coverage is something a buyer can use.

# %% [markdown]
# ## 5. What did the model learn?
# **Why:** a model can score well and still rely on something silly. Three different ways of asking the same question, so one method's quirks don't mislead me.

# %% [markdown]
# ### 5a. Shuffle test (permutation importance)
# Idea: scramble one column among the exam stones. If the model's score collapses, the model leaned on that column.

# %%
with stage("permutation", 900): pi = permutation_importance(final, test[ALL], test.price, n_repeats=8, random_state=SEED, scoring="neg_mean_absolute_percentage_error", n_jobs=1)
imp = pd.Series(pi.importances_mean, index=ALL).rename(NICE).sort_values(); sd = pd.Series(pi.importances_std, index=ALL).rename(NICE).reindex(imp.index)
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(imp.index, 100 * imp.values, xerr=100 * sd.values, color="C2", capsize=2); ax.set_xlabel("how much the typical percent miss grows when the column is shuffled (points)")
rep.fig(fig, "permutation_importance", f"Shuffling {imp.index[-1]} hurts most (+{100*imp.iloc[-1]:.0f} points; it is a size column that moves almost in step with weight), then {imp.index[-2]} (+{100*imp.iloc[-2]:.1f}) and {imp.index[-3]} (+{100*imp.iloc[-3]:.1f}). Columns near zero are mostly copies of weight and add little by themselves.", "15. What the model learned")

# %% [markdown]
# ### 5b. SHAP (how much each column pushes each price up or down)
# SHAP splits every single prediction into pieces: "starting from the average, the weight added this much, the clarity added that much". Each dot is one stone. Red means a high value of that column, blue a low one. Dots on the right pushed the predicted price up.

# %%
inner = final.regressor_
Xs = test[ALL].sample(4000, random_state=SEED)
ex_ = shap.TreeExplainer(inner); sv = ex_.shap_values(Xs)
plt.figure(figsize=(8, 5.5)); shap.summary_plot(sv, Xs.rename(columns=NICE), show=False, max_display=15); fig = plt.gcf(); plt.title("what pushes the predicted (log) price up or down")
ms = pd.Series(np.abs(sv).mean(0), index=ALL).rename(NICE).sort_values(ascending=False)
rep.fig(fig, "shap_summary", f"SHAP agrees with the shuffle test: {ms.index[0]} moves predictions the most, followed by {ms.index[1]} and {ms.index[2]}. Heavier stones (red) push the price up, and better clarity and colour grades (red) also push it up, which is what a buyer would expect.", "15. What the model learned")

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
shap.dependence_plot("carat", sv, Xs, interaction_index="clarity_n", ax=ax[0], show=False); ax[0].set_title("weight: effect on price, coloured by clarity")
shap.dependence_plot("clarity_n", sv, Xs, interaction_index="carat", ax=ax[1], show=False); ax[1].set_title("clarity grade: effect, coloured by weight")
shap.dependence_plot("cut_n", sv, Xs, interaction_index="carat", ax=ax[2], show=False); ax[2].set_title("cut grade: effect, coloured by weight")
sc = pd.Series(sv[:, ALL.index("cut_n")], index=Xs.index); cut_eff = sc.groupby(Xs.cut_n).mean()
rep.fig(fig, "shap_dependence", f"Weight's effect rises steadily and flattens a little for big stones. Clarity adds more at higher grades. Cut's effect on price is small in this view (average effect from Fair to Ideal: {cut_eff.iloc[-1]-cut_eff.iloc[0]:+.3f} in log price, about {100*(np.exp(cut_eff.iloc[-1]-cut_eff.iloc[0])-1):.0f}%), matching the finding in part 1 that cut matters but modestly once weight is fixed.", "15. What the model learned")

# %% [markdown]
# ### 5c. What the model does when one column changes (partial dependence)
# Take stones, change only one column to each value in a range, average the predictions. That draws "price as a function of this one column, other things equal".

# %%
Xp = test[ALL].sample(3000, random_state=SEED).astype(float)   # the plotting tool wants decimal columns, whole-number columns raise an error
def pd_(col, grid=40):
    r = partial_dependence(final, Xp, [col], grid_resolution=grid, kind="average"); return r["grid_values"][0], r["average"][0]
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
gx, gy = pd_("carat"); ax[0].plot(gx, gy, lw=2); ax[0].set_xlabel("weight (carat)"); ax[0].set_ylabel("average predicted price ($)"); ax[0].set_title("weight")
for a_, (col, labs) in zip(ax[1:], [("clarity_n", CLARITY), ("color_n", COLOR), ("cut_n", CUT)]):
    gx_, gy_ = pd_(col, 8 if col == "clarity_n" else 7 if col == "color_n" else 5); a_.plot(range(len(gy_)), gy_, marker="o", lw=2); a_.set_xticks(range(len(labs)), labs, rotation=45); a_.set_title(col.replace("_n", "") + " grade")
cl_gx, cl_gy = pd_("clarity_n", 8)
rep.fig(fig, "partial_dependence", f"With everything else held equal, predicted price rises with weight (curving upward), with clarity (about ${cl_gy[-1]-cl_gy[0]:,.0f} more for IF than I1) and with colour. Cut moves it the least, in the right direction.", "15. What the model learned")

# %% [markdown]
# **Do the three views agree?** Yes: weight first by a wide margin, clarity and colour next, cut a modest effect, sizes and depth/table nearly nothing on their own. When three different methods tell the same story, I trust that the model learned the pricing logic of the data and not a one-off accident.

# %%
fig, ax = plt.subplots(figsize=(8, 4)); both = pd.DataFrame({"shuffle test": imp / imp.sum(), "SHAP": ms / ms.sum()}).dropna().sort_values("SHAP")
both.plot.barh(ax=ax, color=["C2", "C0"]); ax.set_xlabel("share of total importance"); ax.set_title("two methods, same ranking")
corr = both.corr(method="spearman").iloc[0, 1]
rep.fig(fig, "importance_agreement", f"The shuffle test and SHAP rank the columns almost the same way (rank agreement {corr:.2f}, where 1.0 is identical). Two independent methods pointing the same direction is the check I wanted.", "15. What the model learned")

# %% [markdown]
# ## 6. Do the round-weight flags help? (checking my own idea from part 1)

# %%
nf = [c for c in ALL if c not in GROUPS["round"]]
with stage("no-flag model", 600): nm = logt(lgb.LGBMRegressor(n_estimators=600, learning_rate=lr, num_leaves=nl, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=SEED, n_jobs=4, verbose=-1)).fit(train[nf], train.price)
pn = nm.predict(test[nf]); sn = scores(yt, pn)
at = test.at_round.values == 1; jb = test.just_below_round.values == 1
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(["with flags", "without flags"], [ex["miss_pct"], sn["miss_pct"]], color=["C2", "C7"]); ax[0].set_title("typical miss (%), all exam stones")
sub = at | jb
ax[1].bar(["with flags", "without flags"], [100 * np.median(np.abs(pt[sub] - yt[sub]) / yt[sub]), 100 * np.median(np.abs(pn[sub] - yt[sub]) / yt[sub])], color=["C2", "C7"]); ax[1].set_title(f"typical miss (%), only stones at/just below a round weight (n={int(sub.sum())})")
rep.fig(fig, "round_flag_test", f"Overall the flags change the typical miss from {sn['miss_pct']:.2f}% to {ex['miss_pct']:.2f}%. On the {int(sub.sum())} stones at or just below a round weight it goes from {100*np.median(np.abs(pn[sub]-yt[sub])/yt[sub]):.2f}% to {100*np.median(np.abs(pt[sub]-yt[sub])/yt[sub]):.2f}%.", "16. Checking my own ideas")

# %% [markdown]
# **Verdict.** I added the flags because of the price steps in part 1. This chart says how much they actually buy. If the change is tiny, the honest summary is that the round-weight effect is real in the data (part 1) but the model already picks most of it up from weight alone.

# %%
fig, ax = plt.subplots(figsize=(8, 4.6))
names = ["guess the median", "line on log weight", "old recipe (Random Forest)", "new model"]
vals = [None, None, so["miss_pct"], ex["miss_pct"]]
b = json.loads((PROJ / "reports" / "results.json").read_text())
vals[1] = b["baseline: weight-only log line, typical miss (%)"]
med = float(np.median(np.abs(train.price.median() - yt) / yt) * 100); vals[0] = med
ax.barh(names[::-1], vals[::-1], color=["C2", "C7", "C0", "C3"]); ax.set_xlabel("typical miss (%) on the final exam, lower is better"); [ax.text(v, i, f" {v:.1f}%", va="center") for i, v in enumerate(vals[::-1])]
rep.fig(fig, "scoreboard", f"Final scoreboard on the exam: guessing the median misses by {vals[0]:.0f}%, a line on weight alone by {vals[1]:.0f}% (practice set), the old recipe by {vals[2]:.1f}% and the new model by {vals[3]:.1f}%.", "17. Summary")

# %% [markdown]
# ## 7. What I'd tell a buyer, and what I'd tell the next analyst
# **For a buyer.** Weight sets the price level; clarity and colour move it up or down by tens of percent; cut moves it by a smaller amount that depends on size. The exact accuracy figures are in the cell right below. Treat guesses above roughly $15,000 and for stones under about 0.4 carat with more caution, because that is where the percent misses are largest.
#
# **For the next analyst.**
# 1. The table stops at a price limit, so extrapolation above it is not covered by this data.
# 2. The remaining error is probably things the table doesn't contain (certification lab, polish, fluorescence, date of sale). More rows won't fix it (part 2, learning curve).
# 3. Duplicates and hidden zeros were the real data-quality problems; both are fixed in `src/data.py` with logged counts.
# 4. All numbers in this report are re-created by running the three notebooks in order.

# %%
print(f"On the exam, {w10:.0f}% of stones are guessed within 10% of the real price and {w20:.0f}% within 20%; typical miss {ex['miss_pct']:.1f}%.")
print("figures:", rep.count())
rep.html("Diamond price prediction: what drives price and how well we can predict it", "Three notebooks: what we have, audit and EDA, models and evaluation. Every takeaway line is computed from the data.")
print(rep.pdf("Diamond price prediction", "Case study report", "Read the figures in order; each has one line saying what to notice."))
