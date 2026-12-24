# %% [markdown]
# # Forest cover, part 1: reading the terrain
#
# **The question.** Before any model: which measurements separate the seven tree types, which ones overlap, and how much do neighbouring cells copy each other? The last part decides how I must test a model later.
#
# **How this notebook works.** I write ten guesses **before** looking at any chart. Each guess becomes a number computed in code, and a verdict line (RIGHT or WRONG) whose wording comes from that number. Wrong guesses stay in the notebook because they teach as much as right ones.
#
# **Only development cells are used here.** The final exam areas are set aside by the code below (whole blocks of cells) and stay unopened until notebook 03.
#
# **Words used in this notebook**
# * **Block**: a group of cells that sit at similar elevation and similar distances to roads, fire points and water. The file has no map coordinates, so blocks are my stand-in for "the same part of the forest".
# * **Overlap**: how much two histograms cover the same area. 0 means they never meet, 1 means identical.
# * **Mutual information**: how much knowing a column shrinks the doubt about the tree type. 0 means no help.
# * **Rank correlation**: do two columns rise and fall together (+1), move opposite (-1) or ignore each other (0).

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import NearestNeighbors
from reportkit import Report, stage
from data import SMOKE, NUM, CLASSES, WILD_NAMES, SEED
from models import folds
from nbutil import OUT, COLORS, say, verdict, wilson, load, tune_idx
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT)
raw, df, ex, X = load()
dev = np.where(~ex)[0]
d = df.iloc[dev].reset_index(drop=True)
print(f"{len(df):,} cells: {len(dev):,} development, {int(ex.sum()):,} held back as exam blocks ({df.block[ex].nunique()} of {df.block.nunique()} blocks)")
s = d.sample(min(len(d), 15000), random_state=1)            # a sample for scatter charts
short = lambda c: c.replace("Horizontal_Distance_To_", "H_dist_").replace("Vertical_Distance_To_", "V_dist_")
scorecard = []
def vd(tag, hyp, ok, why):
    scorecard.append((tag, hyp, ok)); verdict(f"{tag}. {hyp}", ok, why)

# %% [markdown]
# ## 1. My ten guesses, written before testing
# | | Guess |
# |---|---|
# | H1 | Elevation is the single strongest column: a rule that looks at elevation alone beats a rule on any other single column. |
# | H2 | Spruce/Fir and Lodgepole Pine overlap the most in elevation of any pair of types. |
# | H3 | Cottonwood/Willow sits almost only in wilderness area 4 and at the lowest median elevation of all types. |
# | H4 | Krummholz (stunted trees at the tree line) has the highest median elevation. |
# | H5 | Ponderosa Pine cells face south (aspect 135 to 225 degrees) more often than Spruce/Fir cells do. |
# | H6 | Hillshade at 9am and at 3pm move in opposite directions (rank correlation below -0.3). |
# | H7 | Cottonwood/Willow is at least twice as common in the nearest-to-water band as in the farthest band. |
# | H8 | At least five soil types with 200 or more cells are 80% or more one tree type. |
# | H9 | Slope hardly separates the types: the median slope differs by under 5 degrees between the steepest and gentlest type. |
# | H10 | A cell's nearest look-alike has the same type at least 80% of the time, and clearly less often once look-alikes from the same block are removed. |
#
# ## 2. Which single column knows the most? (H1)
# **How:** for each column, fit a small decision tree that sees only that column and score it on cells from blocks it did not train on (3-fold, block-based). A column that scores well alone is a strong signal.

# %%
ti = tune_idx(np.arange(len(d)), 12000 if not SMOKE else 4000)
cols1 = NUM + ["wilderness", "soil"]
fo = folds(d.block.values[ti], 3)
single = {}
for c in cols1:
    a_ = [DecisionTreeClassifier(max_depth=8, min_samples_leaf=30, random_state=SEED).fit(d[[c]].values[ti[tr]], d.y.values[ti[tr]]).score(d[[c]].values[ti[te]], d.y.values[ti[te]]) for tr, te in fo]
    single[c] = np.mean(a_) * 100
single = pd.Series(single).sort_values()
base = d.y.value_counts(normalize=True).max() * 100
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh([short(c) for c in single.index], single.values, color=["#f58518" if c == single.index[-1] else "#4c78a8" for c in single.index])
ax.axvline(base, ls="--", c="k", lw=1, label=f"always the biggest type: {base:.1f}%"); ax.set_xlabel("accuracy of a tree that sees only this column (%)"); ax.set_xlim(0, max(single.max(), base) * 1.12); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
best = single.index[-1]
rep.fig(fig, "single_column_power", f"Alone, '{short(best)}' reaches {single.iloc[-1]:.1f}% on unseen blocks, then '{short(single.index[-2])}' at {single.iloc[-2]:.1f}%. The always-biggest-type rule gets {base:.1f}%. {int((single > base + 1).sum())} of {len(single)} columns beat it by more than a point.", "1. Which columns know the most")
vd("H1", "Elevation is the strongest single column.", best == "Elevation", f"The strongest single column is {short(best)} ({single.iloc[-1]:.1f}%). Elevation scores {single['Elevation']:.1f}%.")
rep.result("best single column", best); rep.result("best single column accuracy (%)", round(float(single.iloc[-1]), 2))

# %% [markdown]
# **Note 1.1.** Compare each bar with the dashed line. The columns that clear it by a wide margin are where the signal is. The remaining work is to separate types that live at the same height, which the next sections look at.
#
# ## 3. Who overlaps with whom? (H2, H3, H4)
# **How:** draw the elevation curve of each type, then compute an overlap number for every pair.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
for k in range(7):
    v = s.Elevation[s.y == k]
    if len(v) > 5: sns.kdeplot(v, ax=ax, color=COLORS[k], label=CLASSES[k], fill=True, alpha=.18, bw_adjust=.8)
ax.set_xlabel("elevation (m)"); ax.legend(fontsize=8, ncol=2); ax.set_title("Elevation curve of each forest type")
med = d.groupby("y").Elevation.median()
order = med.sort_values().index
rep.fig(fig, "elevation_by_class", f"Types stack up by height. Lowest median: {CLASSES[order[0]]} at {med[order[0]]:,.0f} m, highest: {CLASSES[order[-1]]} at {med[order[-1]]:,.0f} m. {CLASSES[0]} ({med[0]:,.0f} m) and {CLASSES[1]} ({med[1]:,.0f} m) sit {abs(med[0]-med[1]):,.0f} m apart.", "2. Elevation and the type overlaps")

# %%
bins = np.linspace(d.Elevation.min(), d.Elevation.max(), 41)
H = np.array([np.histogram(d.Elevation[d.y == k], bins)[0] for k in range(7)], float); H /= H.sum(1, keepdims=True)
ov = np.array([[np.minimum(H[i], H[j]).sum() for j in range(7)] for i in range(7)])
iu = np.triu_indices(7, 1); k_ = ov[iu].argmax(); pair = (iu[0][k_], iu[1][k_])
fig, ax = plt.subplots(figsize=(6.5, 5.2)); sns.heatmap(ov, annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1, ax=ax, xticklabels=CLASSES, yticklabels=CLASSES, cbar=False, annot_kws={"size": 8})
ax.tick_params(axis="x", rotation=45, labelsize=8); ax.tick_params(axis="y", labelsize=8)
rep.fig(fig, "elevation_overlap", f"The pair that overlaps most in elevation is {CLASSES[pair[0]]} with {CLASSES[pair[1]]} ({ov[pair]:.2f}). {CLASSES[0]} with {CLASSES[1]} scores {ov[0,1]:.2f}. The least overlapping pair scores {ov[iu].min():.2f}.", "2. Elevation and the type overlaps")
vd("H2", "Spruce/Fir and Lodgepole overlap the most in elevation.", set(pair) == {0, 1}, f"The top pair is {CLASSES[pair[0]]} and {CLASSES[pair[1]]} at {ov[pair]:.2f}; Spruce/Fir with Lodgepole is {ov[0,1]:.2f}.")
rep.result("most overlapping pair (elevation)", f"{CLASSES[pair[0]]} / {CLASSES[pair[1]]}")

# %%
ct = pd.crosstab(d.y, d.wilderness, normalize="index") * 100
ct.index = CLASSES; ct.columns = [f"{n}" for n in WILD_NAMES[:len(ct.columns)]] if ct.shape[1] == 4 else ct.columns
fig, ax = plt.subplots(figsize=(9, 3.8)); ct.plot.barh(stacked=True, ax=ax, colormap="viridis", width=.8); ax.set_xlabel("% of the type's cells"); ax.legend(title="wilderness area", fontsize=8, bbox_to_anchor=(1.0, 1.0)); ax.invert_yaxis()
cw_share = ct.loc["Cottonwood/Willow"].iloc[-1] if ct.shape[1] == 4 else np.nan
rep.fig(fig, "class_by_wilderness", f"{cw_share:.0f}% of Cottonwood/Willow cells are in {ct.columns[-1]}. Ponderosa Pine is {ct.loc['Ponderosa Pine'].iloc[-1]:.0f}% in {ct.columns[-1]}, Krummholz {ct.loc['Krummholz'].iloc[-1]:.0f}%. The other types show their own home areas in the same chart.", "2. Elevation and the type overlaps")
vd("H3", "Cottonwood/Willow is almost only in area 4 and lowest in elevation.", bool(cw_share >= 90 and order[0] == 3), f"Cottonwood/Willow is {cw_share:.0f}% in area 4 (need 90) and its median elevation ranks {list(order).index(3)+1} of 7 from the bottom ({med[3]:,.0f} m).")

# %%
fig, ax = plt.subplots(figsize=(9, 4)); sns.boxplot(data=s.assign(t=s.y.map(dict(enumerate(CLASSES)))), x="t", y="Elevation", order=[CLASSES[i] for i in order], palette=[COLORS[i] for i in order], ax=ax, showfliers=False)
ax.set_xlabel(""); ax.set_ylabel("elevation (m)"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
rep.fig(fig, "elevation_boxes", f"Ordered by median elevation: {', '.join(CLASSES[i] for i in order)}. The box of the highest type, {CLASSES[order[-1]]}, starts at {s.Elevation[s.y == order[-1]].quantile(.25):,.0f} m. The box of the lowest, {CLASSES[order[0]]}, ends at {s.Elevation[s.y == order[0]].quantile(.75):,.0f} m.", "2. Elevation and the type overlaps")
vd("H4", "Krummholz has the highest median elevation.", order[-1] == 6, f"The highest median belongs to {CLASSES[order[-1]]} ({med[order[-1]]:,.0f} m); Krummholz is at {med[6]:,.0f} m.")

# %% [markdown]
# **Note 1.2.** Elevation orders the types. Any pair that overlaps heavily in the heatmap needs other columns to be told apart. The next sections check which ones.
#
# ## 4. Which way does the slope face? (H5)
# **How:** aspect is a compass angle, so I draw it on a circle. North is at the top.

# %%
fig, axs = plt.subplots(2, 4, figsize=(13, 6.4), subplot_kw={"projection": "polar"})
for k, a_ in enumerate(axs.ravel()[:7]):
    h, e = np.histogram(np.deg2rad(d.Aspect[d.y == k]), 24, range=(0, 2 * np.pi), density=True)
    a_.bar(e[:-1], h, width=2 * np.pi / 24, color=COLORS[k], align="edge"); a_.set_theta_zero_location("N"); a_.set_theta_direction(-1); a_.set_yticklabels([]); a_.tick_params(axis="x", labelsize=6, pad=-2); a_.set_title(CLASSES[k], fontsize=9, pad=12)
axs.ravel()[7].axis("off")
south = lambda k: ((d.Aspect[d.y == k] >= 135) & (d.Aspect[d.y == k] <= 225)).mean() * 100
sp = [south(k) for k in range(7)]
rep.fig(fig, "aspect_circles", f"South-facing share (135 to 225 degrees): Ponderosa Pine {sp[2]:.1f}%, Spruce/Fir {sp[0]:.1f}%. A flat circle would give {90/360*100:.1f}%. The type facing south most is {CLASSES[int(np.argmax(sp))]} ({max(sp):.1f}%).", "3. Slope, aspect and light")
vd("H5", "Ponderosa Pine faces south more often than Spruce/Fir.", sp[2] > sp[0], f"Ponderosa {sp[2]:.1f}% vs Spruce/Fir {sp[0]:.1f}% facing south.")

# %% [markdown]
# ## 5. Light and slope (H6, H9)
# **How:** hillshade is how bright a cell is (0 to 255). A slope that faces east is bright at 9am and dark at 3pm, so morning and afternoon light should pull apart.

# %%
r69 = s[["Hillshade_9am", "Hillshade_3pm"]].corr(method="spearman").iloc[0, 1]
rns = s[["Hillshade_Noon", "Slope"]].corr(method="spearman").iloc[0, 1]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].hexbin(s.Hillshade_9am, s.Hillshade_3pm, gridsize=40, cmap="viridis", mincnt=1, bins="log"); ax[0].set_xlabel("hillshade 9am"); ax[0].set_ylabel("hillshade 3pm")
ax[1].hexbin(s.Slope, s.Hillshade_Noon, gridsize=40, cmap="viridis", mincnt=1, bins="log"); ax[1].set_xlabel("slope (degrees)"); ax[1].set_ylabel("hillshade noon")
rep.fig(fig, "hillshade_pairs", f"Hillshade 9am against 3pm has rank correlation {r69:+.2f}. Noon hillshade against slope has {rns:+.2f}. The cloud is a curve because brightness depends on the angle between sun and slope, not on slope alone.", "3. Slope, aspect and light")
vd("H6", "9am and 3pm hillshade move in opposite directions (below -0.3).", r69 < -0.3, f"Rank correlation is {r69:+.2f}.")

# %%
fig, ax = plt.subplots(figsize=(9, 4)); sns.boxplot(data=s.assign(t=s.y.map(dict(enumerate(CLASSES)))), x="t", y="Slope", order=CLASSES, palette=COLORS, ax=ax, showfliers=False)
ax.set_xlabel(""); ax.set_ylabel("slope (degrees)"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
ms = d.groupby("y").Slope.median(); gap = ms.max() - ms.min()
rep.fig(fig, "slope_by_class", f"Median slope runs from {ms.min():.0f} degrees ({CLASSES[int(ms.idxmin())]}) to {ms.max():.0f} degrees ({CLASSES[int(ms.idxmax())]}), a gap of {gap:.0f} degrees. The boxes overlap heavily, so slope is a weak separator alone.", "3. Slope, aspect and light")
vd("H9", "Slope hardly separates the types (median gap under 5 degrees).", gap < 5, f"The median slope gap is {gap:.1f} degrees.")

# %% [markdown]
# **Note 1.3.** Light columns repeat each other and the slope (a cell's brightness is mostly set by slope and aspect together). For tree models that repeat is harmless. For a linear model it is a reason to expect trouble, which notebook 02 tests.
#
# ## 6. Water, roads and fire (H7)
# **How:** cut the horizontal distance to water into five equal-sized bands and look at the type mix in each band.

# %%
d["water_band"] = pd.qcut(d.Horizontal_Distance_To_Hydrology.rank(method="first"), 5, labels=["nearest", "near", "middle", "far", "farthest"])
mixw = pd.crosstab(d.water_band, d.y, normalize="index") * 100
fig, ax = plt.subplots(figsize=(9, 3.8)); mixw.set_axis(CLASSES, axis=1).plot.bar(stacked=True, ax=ax, color=COLORS, width=.8); ax.set_xlabel("distance to water band (equal-sized groups)"); ax.set_ylabel("% of cells"); ax.legend(fontsize=7, bbox_to_anchor=(1.0, 1.0)); plt.setp(ax.get_xticklabels(), rotation=0)
cn, cf = mixw.loc["nearest", 3], mixw.loc["farthest", 3]
rep.fig(fig, "type_by_water_band", f"Cottonwood/Willow is {cn:.2f}% of the nearest band and {cf:.2f}% of the farthest. Lodgepole Pine goes from {mixw.loc['nearest',1]:.0f}% to {mixw.loc['farthest',1]:.0f}%. The biggest swing in any type between bands is {float((mixw.max() - mixw.min()).max()):.1f} points.", "4. Water, roads and fire")
vd("H7", "Cottonwood/Willow is at least twice as common in the nearest band as in the farthest.", bool(cn >= 2 * cf), f"{cn:.2f}% in the nearest band vs {cf:.2f}% in the farthest ({cn / max(cf, 1e-9):.1f} times).")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for k in range(7):
    q = s[s.y == k]; ax[0].scatter(q.Horizontal_Distance_To_Hydrology, q.Elevation, s=3, color=COLORS[k], alpha=.35, label=CLASSES[k])
    ax[1].scatter(q.Horizontal_Distance_To_Roadways, q.Elevation, s=3, color=COLORS[k], alpha=.35)
ax[0].set_xlabel("horizontal distance to water (m)"); ax[1].set_xlabel("horizontal distance to roads (m)"); ax[0].set_ylabel("elevation (m)")
ax[0].legend(markerscale=4, fontsize=7)
rho = s[["Elevation", "Horizontal_Distance_To_Roadways"]].corr(method="spearman").iloc[0, 1]
rep.fig(fig, "elevation_vs_distances", f"Colour bands run along the elevation axis, and distance to roads has rank correlation {rho:+.2f} with elevation, so roads and height carry partly the same message. Distance to water spreads the types sideways inside each height band.", "4. Water, roads and fire")

# %% [markdown]
# **Note 1.4.** Water distance is where my own feature work starts. The file gives the two legs (horizontal and vertical). A forester thinks in straight-line distance and in the height of the water itself, so notebook 02 adds those and tests whether they help.
#
# ## 7. Soil (H8)
# **How:** for each soil type with enough cells, how dominant is its biggest tree type?

# %%
g = d.groupby("soil").y.agg(n="size", top=lambda v: v.value_counts(normalize=True).max() * 100, who=lambda v: v.value_counts().idxmax())
big = g[g.n >= 200].sort_values("top", ascending=False)
sx = pd.crosstab(d.soil, d.y, normalize="index").loc[big.index[:25]] * 100
fig, ax = plt.subplots(figsize=(8, 7)); sns.heatmap(sx.set_axis(CLASSES, axis=1), annot=True, fmt=".0f", cmap="YlOrRd", ax=ax, annot_kws={"size": 7}, cbar=False); ax.set_ylabel("soil type number (purest first)"); plt.setp(ax.get_yticklabels(), rotation=0); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
npure = int((big.top >= 80).sum())
rep.fig(fig, "soil_purity", f"Among the {len(big)} soil types with at least 200 cells, {npure} of them are 80% or more one tree type. The purest, soil {int(big.index[0])}, is {big.top.iloc[0]:.0f}% {CLASSES[int(big.who.iloc[0])]}. Soil is a strong hint where it is pure and silent where it is mixed.", "5. Soil")
vd("H8", "At least five big soil types are 80% or more one tree type.", npure >= 5, f"{npure} soil types pass.")

# %% [markdown]
# ## 8. Which columns share information with the answer?
# **Two views on purpose.** Rank correlation between columns shows repeats. Mutual information shows what each column tells about the tree type (it can see curved links).

# %%
cm = s[NUM + ["wilderness", "soil", "y"]].rename(columns=short).corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.5, 7)); sns.heatmap(cm, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot=True, fmt=".1f", annot_kws={"size": 7}, cbar_kws={"label": "rank correlation"})
pr = cm.drop(index=["y"]).drop(columns=["y"]).where(np.triu(np.ones((len(cm) - 1,) * 2), 1).astype(bool)).stack().abs().sort_values(ascending=False)
rep.fig(fig, "rank_correlations", f"The most repeating pair is '{pr.index[0][0]}' with '{pr.index[0][1]}' ({cm.loc[pr.index[0][0], pr.index[0][1]]:+.2f}). Rank correlation with the type code is meaningless for a 7-way label, so I read the mutual-information chart for the answer link.", "6. What the columns share")

# %%
mi = pd.Series(mutual_info_classif(d[NUM + ["wilderness", "soil"]].values[ti], d.y.values[ti], discrete_features=[False] * 10 + [True, True], random_state=SEED), index=NUM + ["wilderness", "soil"]).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh([short(c) for c in mi.index], mi.values, color="#54a24b"); ax.set_xlabel("mutual information with the tree type (nats; 0 = no help)")
rep.fig(fig, "mutual_information", f"By mutual information the order is {', '.join(short(c) for c in mi.index[::-1][:3])}. The top column carries {mi.iloc[-1] / max(mi.iloc[-2], 1e-9):.1f} times the information of the runner-up. The weakest is {short(mi.index[0])} at {mi.iloc[0]:.3f}.", "6. What the columns share")

# %% [markdown]
# ## 9. How much do neighbours copy each other? (H10)
# **Why this decides everything later.** Cells next to each other on the same hillside have almost the same numbers and almost always the same trees. If a test cell has a near-twin in the training set, the model scores well by copying the twin. That says nothing about how it will do in a new valley. I measure the copying directly: take each cell, find its look-alike in the whole development set, and check whether it has the same type. Then repeat while forbidding look-alikes from the same block.

# %%
ni = tune_idx(np.arange(len(d)), 15000 if not SMOKE else 6000)
Z = d[NUM].values[ni].astype(float); Z = (Z - Z.mean(0)) / Z.std(0)
nn = NearestNeighbors(n_neighbors=40).fit(Z)
dist, idx = nn.kneighbors(Z)
yb, bb = d.y.values[ni], d.block.values[ni]
same_any = yb[idx[:, 1]] == yb                               # column 0 is the cell itself
other = bb[idx[:, 1:]] != bb[:, None]
first_other = idx[:, 1:][np.arange(len(ni)), other.argmax(1)]
has_other = other.any(1)
same_other = (yb[first_other] == yb)[has_other]
dec = pd.qcut(dist[:, 1], 10, labels=False, duplicates="drop")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
ax[0].bar(["any look-alike", "look-alike from\nanother block"], [same_any.mean() * 100, same_other.mean() * 100], color=["#e45756", "#4c78a8"]); ax[0].set_ylabel("% with the same tree type"); ax[0].set_ylim(0, 100)
for i, v in enumerate([same_any.mean() * 100, same_other.mean() * 100]): ax[0].text(i, v + 1, f"{v:.1f}%", ha="center")
ax[1].plot(range(len(np.unique(dec))), [same_any[dec == q].mean() * 100 for q in np.unique(dec)], marker="o"); ax[1].set_xlabel("how far away the look-alike is\n(0 = closest tenth, 9 = farthest tenth)"); ax[1].set_ylabel("% same tree type")
rep.fig(fig, "neighbour_copying", f"The closest look-alike has the same tree type {same_any.mean()*100:.1f}% of the time. Forbidding look-alikes from the same block gives {same_other.mean()*100:.1f}%. In the closest tenth of look-alikes the match is {same_any[dec == 0].mean()*100:.1f}%, in the farthest tenth {same_any[dec == dec.max()].mean()*100:.1f}%.", "7. Neighbours copy each other")
vd("H10", "The nearest look-alike matches at least 80% of the time, and clearly less once same-block look-alikes are removed.", bool(same_any.mean() >= .8 and same_other.mean() < same_any.mean() - .03), f"Any look-alike {same_any.mean()*100:.1f}%; other-block look-alike {same_other.mean()*100:.1f}%.")
rep.result("nearest look-alike same type (%)", round(float(same_any.mean() * 100), 2)); rep.result("look-alike from another block same type (%)", round(float(same_other.mean() * 100), 2))

# %% [markdown]
# **Note 1.5.** The gap between the two bars is the size of the neighbour effect on this data. A random split lets the model use the left bar. A real new area only offers the right bar. So all model selection in notebook 02 uses **block folds**, where a block is never split between training and test.
#
# ## 10. The blocks and the exam split
# **How the exam is made.** I hand 20% of the blocks, whole, to the final exam. The exam therefore is a set of areas the model has never seen a neighbour of. I redraw the split with fixed seeds until every tree type has at least 20 cells in both parts, and the code records how many redraws that took.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
sub = df.sample(min(len(df), 20000), random_state=2)
ax[0].scatter(sub.Elevation[~ex[sub.index]], sub.Horizontal_Distance_To_Roadways[~ex[sub.index]], s=2, c="#cfcfcf", label="development blocks"); ax[0].scatter(sub.Elevation[ex[sub.index]], sub.Horizontal_Distance_To_Roadways[ex[sub.index]], s=2, c="#e45756", label="exam blocks")
ax[0].set_xlabel("elevation (m)"); ax[0].set_ylabel("distance to roads (m)"); ax[0].legend(markerscale=5, fontsize=8)
cnts = pd.DataFrame({"development": np.bincount(df.y[~ex], minlength=7), "exam": np.bincount(df.y[ex], minlength=7)}, index=CLASSES)
(cnts / cnts.sum() * 100).plot.bar(ax=ax[1], width=.8, color=["#9aa5b1", "#e45756"]); ax[1].set_ylabel("% of the part's cells"); plt.setp(ax[1].get_xticklabels(), rotation=40, ha="right", fontsize=8)
rep.fig(fig, "exam_split", f"{ex.mean()*100:.1f}% of cells ({int(ex.sum()):,}) sit in {df.block[ex].nunique()} exam blocks. Every type has at least {int(cnts.min().min())} cells in both parts. The exam class mix differs from development by up to {float((cnts/cnts.sum()*100).diff(axis=1).abs().max().iloc[-1]):.1f} points, which is the honest price of testing on new areas.", "7. Neighbours copy each other")
rep.result("exam share of cells (%)", round(float(ex.mean() * 100), 2))

# %%
bm = pd.crosstab(d.block, d.y, normalize="index") * 100
dom = bm.max(axis=1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(dom, bins=20, color="#4c78a8"); ax[0].set_xlabel("share of the block's biggest type (%)"); ax[0].set_ylabel("blocks")
bsz = d.block.value_counts()
ax[1].hist(bsz, bins=20, color="#f58518"); ax[1].set_xlabel("cells per block"); ax[1].set_ylabel("blocks")
rep.fig(fig, "block_profile", f"The median block is {dom.median():.0f}% its biggest type and {(dom >= 90).mean()*100:.0f}% of blocks are 90% or more one type. Block sizes run from {bsz.min():,} to {bsz.max():,} cells (median {bsz.median():,.0f}), so folds by block are uneven but workable.", "7. Neighbours copy each other")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.3)); ax.axis("off")
cellText = [[t, h[:62] + ("..." if len(h) > 62 else ""), "RIGHT" if ok else "WRONG"] for t, h, ok in scorecard]
tb = ax.table(cellText=cellText, colLabels=["", "Guess", "Verdict"], loc="center", cellLoc="left", colWidths=[.07, .78, .15]); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.35)
for i, (_, _, ok) in enumerate(scorecard, 1): tb[i, 2].set_facecolor("#cfe8d0" if ok else "#f4cccc")
nr = sum(ok for *_, ok in scorecard)
rep.fig(fig, "hypothesis_scorecard", f"{nr} of {len(scorecard)} guesses were right and {len(scorecard)-nr} were wrong ({', '.join(t for t, _, ok in scorecard if not ok) or 'none'}). Wrong guesses are kept in the notebook on purpose.", "8. Scorecard")
rep.result("hypotheses right", f"{nr} of {len(scorecard)}")

# %% [markdown]
# ## What I take into notebook 02
# 1. Validate with **block folds** only. Show the random split once, as the trap.
# 2. Baselines: always the biggest type, an elevation-only rule, then a straight-line (logistic) model and kNN.
# 3. Feature ideas to test: straight-line water distance and water height, road and fire sums and gaps, aspect as sine and cosine.
# 4. Look-alike types need extra attention: test merging the most confused pairs to see how much of the error lives there.

# %%
print("figures so far:", rep.count())
