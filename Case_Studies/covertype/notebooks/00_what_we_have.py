# %% [markdown]
# # Forest cover, part 0: what is in this file?
#
# **The question.** The US Forest Service split a patch of the Roosevelt National Forest in Colorado into small square cells (30 m by 30 m, about the size of a basketball court area ten times over). For every cell the file gives map-style measurements, such as height above sea level, slope, and distance to the nearest road. It also says which of seven tree types covers the cell. Can we name the tree type from the measurements alone?
#
# **Who cares.** Foresters need cover maps for fire planning and wildlife work. Walking every cell is far too slow, and cells in remote areas have no survey at all. A model that reads the terrain and names the trees could fill the gaps. The catch: it will be used on *areas nobody surveyed*, so the way we test it has to copy that.
#
# **The data.** UCI "Covertype": 581,012 cells, 54 input columns, one answer column with 7 classes.
#
# **Why start by reading rows.** Every later choice (how to split, what to clean, what a good score is) comes from something odd I notice here. I write what I notice as **Note** lines.
#
# **Words used in this notebook**
# * **Cell**: one 30 m square, one row of the file.
# * **Cover type**: the answer, one of seven tree types.
# * **One-hot flags**: wilderness area and soil type are stored as many 0/1 columns where exactly one should be 1.

# %%
import sys, pathlib, warnings, shutil
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report, stage
from data import SMOKE, RAW, load_raw, NUM, WILD, SOIL, CLASSES, WILD_NAMES
from nbutil import OUT, COLORS, say
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 40)
if SMOKE: shutil.rmtree(OUT, ignore_errors=True)       # a smoke run starts from a clean folder in /tmp
rep = Report(OUT)
print("smoke sample" if SMOKE else "full data", "| reading", RAW.name)
raw = load_raw()
print(raw.shape)
raw.iloc[:6, :16]

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows tell me what one row means and whether anything is already strange.

# %%
raw.dtypes.value_counts().to_frame("columns").T

# %%
raw[["row"] + NUM + ["Cover_Type"]].sample(12, random_state=1).sort_values("row")

# %% [markdown]
# **Note 1.** The first ten columns are numbers with units: elevation in metres, aspect in degrees (compass direction the slope faces), slope in degrees, four distances in metres, and three hillshade values from 0 to 255 (how bright the cell is at 9am, noon and 3pm). The next 44 columns are 0/1 flags: 4 for the wilderness area and 40 for the soil type.
#
# **Note 2.** There are no empty cells and no `?` codes. Missing data is not the risk in this file. The risks are the ones that sit inside the numbers: a column that means something different from what its name says, a split that leaks, and classes of very different size.

# %%
nulls = int(raw.isna().sum().sum())
wild_one = bool((raw[WILD].sum(axis=1) == 1).all()); soil_one = bool((raw[SOIL].sum(axis=1) == 1).all())
soil_rows = raw[SOIL].sum()
never = [c for c in SOIL if soil_rows[c] == 0]
summ = raw[NUM].describe().T[["min", "25%", "50%", "75%", "max"]]
print("empty cells:", nulls, "| exactly one wilderness flag on every row:", wild_one, "| exactly one soil flag on every row:", soil_one)
print("soil flags never switched on:", never)
summ

# %% [markdown]
# ## 2. How the classes are sized
# **Why:** if one type covers half the map, a model that always says that type already scores about 50% and "accuracy" alone would flatter it. I need to know the size of that dumb score first.

# %%
cnt = raw.Cover_Type.value_counts().sort_index()
share = cnt / cnt.sum() * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
bars = ax.bar(CLASSES, cnt.values, color=COLORS)
for b, s_ in zip(bars, share): ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{s_:.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("cells"); ax.set_title("Cells per forest type"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
top2 = share.sort_values(ascending=False)
rep.fig(fig, "class_sizes", f"{CLASSES[top2.index[0]-1]} covers {top2.iloc[0]:.1f}% of cells and {CLASSES[top2.index[1]-1]} {top2.iloc[1]:.1f}%, together {top2.iloc[:2].sum():.1f}%. The smallest type, {CLASSES[top2.index[-1]-1]}, is {top2.iloc[-1]:.2f}%. Always answering '{CLASSES[top2.index[0]-1]}' would already be right {top2.iloc[0]:.1f}% of the time.", "0. First look at the raw file")
rep.result("rows", int(len(raw))); rep.result("always-biggest-class accuracy (%)", round(float(top2.iloc[0]), 2))

# %% [markdown]
# **Note 3.** Two types dominate and the others are small. So I will report **macro scores** (every type counts the same) next to plain accuracy (every cell counts the same), and I will show results per type.
#
# ## 3. Is the file in a meaningful order?
# **Why:** the file is not random if it was assembled in pieces. The data donors used the first 15,120 rows as a training set with 2,160 cells per type. If the order still matters, "take the first 80% as training" would quietly change the class mix.

# %%
raw["chunk"] = pd.cut(raw.row, 10, labels=False)
mix = pd.crosstab(raw.chunk, raw.Cover_Type, normalize="index") * 100
first, rest = raw[raw.row < 15120], raw[raw.row >= 15120]
sh_first = first.Cover_Type.value_counts(normalize=True).max() * 100
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
mix.plot.bar(stacked=True, ax=ax[0], color=COLORS, width=.9, legend=False); ax[0].set_xlabel("position in the file (tenths)"); ax[0].set_ylabel("% of cells"); ax[0].set_title("Class mix along the file")
ax[0].legend(CLASSES, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)  # below the panel, so it cannot cover the right panel
pd.DataFrame({"first 15,120 rows": first.Cover_Type.value_counts(normalize=True).sort_index() * 100, "the rest": rest.Cover_Type.value_counts(normalize=True).sort_index() * 100}).set_axis(CLASSES).plot.bar(ax=ax[1], width=.8)
ax[1].set_ylabel("% of cells"); plt.setp(ax[1].get_xticklabels(), rotation=45, ha="right", fontsize=8); ax[1].set_title("Head of the file vs the rest")
spread = mix.max() - mix.min()
rep.fig(fig, "file_order", f"The class mix drifts along the file: the biggest swing between tenths is {spread.max():.1f} points (for {CLASSES[int(spread.idxmax())-1]}). In the first 15,120 rows the largest type has {sh_first:.1f}% of cells, against {top2.iloc[0]:.1f}% overall.", "0. First look at the raw file")

# %% [markdown]
# **Note 4.** Figure 2 shows how much the class mix moves along the file. Whatever the size of the move, a cut by position would change the class mix, so I never cut by position. Every split in this study is made from block groups (explained in notebook 01) and a fixed random seed.
#
# ## 4. The numbers, one column at a time
# **Why:** impossible values (negative distances, hillshade above 255) and ceilings show up as spikes in a histogram.

# %%
fig, axs = plt.subplots(2, 5, figsize=(16, 6))
for a_, c in zip(axs.ravel(), NUM):
    a_.hist(raw[c], bins=50, color="#4c78a8"); a_.set_title(c.replace("Horizontal_Distance_To_", "H dist ").replace("Vertical_Distance_To_", "V dist ").replace("Hillshade_", "Shade "), fontsize=9); a_.tick_params(labelsize=7)
neg_v = (raw.Vertical_Distance_To_Hydrology < 0).mean() * 100
at255 = (raw[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]] == 255).mean().max() * 100
zero_h = (raw.Horizontal_Distance_To_Hydrology == 0).mean() * 100
rep.fig(fig, "numeric_histograms", f"Elevation runs {raw.Elevation.min():,} to {raw.Elevation.max():,} m. {neg_v:.1f}% of cells have a negative vertical distance to water (the water is lower than the cell, so this is real). {zero_h:.1f}% sit at 0 m horizontally from water. Hillshade stays within {int(raw.Hillshade_Noon.min())} to {int(raw[['Hillshade_9am','Hillshade_Noon','Hillshade_3pm']].max().max())}.", "0. First look at the raw file")

# %% [markdown]
# **Note 5.** Negative vertical distance is not an error: it means the nearest water is below the cell. I keep it as it is. The four distance columns are heavily right-skewed (many near, few far), which matters for kNN and linear models and is harmless for trees.
#
# **Note 6.** Aspect is a compass angle, so 359 degrees and 1 degree are neighbours although the numbers are far apart. Trees can cope. I add sine and cosine columns in notebook 02 and test whether that helps.
#
# ## 5. The flag columns: wilderness area and soil
# **Why:** a flag column that is never on carries no information, and a soil flag that is on for only a handful of cells will be hard to learn.

# %%
wa = pd.crosstab(raw[WILD].values.argmax(1), raw.Cover_Type, normalize="index") * 100
wa.index = [f"{n} (area {i+1})" for i, n in enumerate(WILD_NAMES)] if len(wa) == 4 else wa.index
fig, ax = plt.subplots(figsize=(8, 3.2)); sns.heatmap(wa.set_axis(CLASSES, axis=1), annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "% of the area's cells"})
ax.set_ylabel(""); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
top_by_area = [(CLASSES[int(wa.iloc[i].argmax())], wa.iloc[i].max()) for i in range(len(wa))]
rep.fig(fig, "wilderness_by_class", "The most common type in each area: " + "; ".join(f"{WILD_NAMES[i]} {n} ({v:.0f}%)" for i, (n, v) in enumerate(top_by_area)) + f". {CLASSES[3]} makes up {wa.iloc[:, 3].max():.0f}% of its best area and {wa.iloc[:, 3].min():.0f}% of its worst, so the area changes the odds a lot.", "0. First look at the raw file")

# %%
fig, ax = plt.subplots(figsize=(11, 3.6))
sr = soil_rows.rename(lambda c: c.replace("Soil_Type", "")).astype(int)
ax.bar(sr.index, sr.values, color=["#c0504d" if v < 0.001 * len(raw) else "#4c78a8" for v in sr.values]); ax.set_yscale("symlog"); ax.set_xlabel("soil type number"); ax.set_ylabel("cells (log-style scale)")
rare = int((sr < 0.001 * len(raw)).sum())
rep.fig(fig, "soil_counts", f"{len(never)} soil flags are never switched on ({', '.join(c.replace('Soil_Type','') for c in never) or 'none'}). {rare} of 40 soil types cover under 0.1% of cells (red bars). The most common soil, number {sr.idxmax()}, covers {100*sr.max()/len(raw):.1f}%.", "0. First look at the raw file")
rep.result("soil flags never on", len(never))

# %% [markdown]
# **Note 7.** The flags are clean: every cell has exactly one wilderness flag and one soil flag (printed above). I fold each set into a single column (`wilderness` 1 to 4, `soil` 1 to 40) for charts, and keep the original flags for the models.
#
# ## 6. Do any cells appear twice?
# **Why:** exact copies split between training and test would let the model "remember" its test answers.

# %%
feat_cols = NUM + WILD + SOIL
dup = int(raw.duplicated(subset=feat_cols + ["Cover_Type"]).sum())
conflict = int(raw.duplicated(subset=feat_cols, keep=False).sum() - raw.duplicated(subset=feat_cols + ["Cover_Type"], keep=False).sum())
print("exact duplicate rows:", dup, "| rows with identical inputs but different answers:", conflict)

# %% [markdown]
# **Note 8.** Exact duplicates are rare and printed above. They do not threaten the exam. The much bigger overlap is *near* copies: neighbouring cells on the same slope have almost the same numbers and the same trees. Notebook 01 measures that.
#
# ## What I take into notebook 01
# 1. Two big classes and five small ones, so report macro scores and per-type results next to accuracy.
# 2. The file order has meaning, so build splits from groups of cells and a seed.
# 3. No cleaning needed for missing values. Keep negative vertical distances. Treat aspect as an angle.
# 4. Write my guesses about the terrain **before** charting them.

# %%
print("figures so far:", rep.count())
