# Covertype: naming the trees of a forest cell from terrain numbers

**Data source:** [UCI, Covertype](https://archive.ics.uci.edu/dataset/31/covertype)

**Question.** The US Forest Service cut a part of the Roosevelt National Forest (Colorado) into 30 m square cells and recorded height, slope, compass direction, distance to water, roads and fire points, wilderness area and soil for each. Seven tree types cover the cells. Can a model name the tree type from the terrain alone, in forest areas it has never seen?

**Data.** UCI Covertype, 581,012 cells, 54 input columns, 7 classes. Source: https://archive.ics.uci.edu/dataset/31/covertype (issue #7). No empty cells. The notebooks download it with `get_data.py`.

## What is different about this study
* **Multiclass story.** Per-type results everywhere: one-vs-rest curves, per-type F1 for every model, macro against weighted scores, a confusion matrix on both the tuning folds and the exam.
* **Block split to show neighbour leakage.** The file has no map coordinates, so cells are grouped into 100 blocks by elevation and distances to roads, fire points and water. Whole blocks go to the exam, and tuning uses block folds. Notebook 01 measures how often a cell's closest look-alike has the same type, and notebook 02 compares the same forest model under a random split and under a block split.
* **Simple models against ensembles.** Always-the-biggest-type, an elevation-only rule, logistic regression and kNN are compared with random forest, extra trees and two boosting models.
* **Terrain-specific experiments.** Water-distance feature engineering (straight-line distance, height of the water itself), road and fire sums and gaps, aspect as sine and cosine, and a class-merge ladder that merges the most confused pairs to show where the mistakes live.

## Layout
| Notebook | What it does |
|---|---|
| `notebooks/00_what_we_have.py` | Raw rows, units, class sizes, file order, flag columns, duplicates |
| `notebooks/01_reading_the_terrain.py` | Ten guesses written before testing, verdicts computed in code, neighbour copying, block profile, exam split |
| `notebooks/02_which_model_validated_how.py` | Random against block split, baseline ladder, six models, kNN scaling, feature families, group ablation, class merging, class weights, tuning, learning curve, per-type scores |
| `notebooks/03_final_exam_unseen_areas.py` | Exam opened once, block bootstrap ranges, paired differences, calibration, subgroups, mistakes, permutation importance, SHAP, partial dependence |

Code is in `src/` (data and split, features, models, notebook helpers). `tests/test_smoke.py` checks the pipeline on a 20,000-row sample. `kaggle/` holds the runner. `build_report.py` writes `reports/report.html` and `report.pdf`. Notebooks are jupytext percent files.

## Results
Every number is computed by the notebooks and stored in `reports/results.json`. The figures in `reports/figures/` each carry a takeaway built from computed values.

Numbers below come from the full local Mac run (581,012 cells; exam = whole blocks, about 19% of cells).

| | Value |
|---|---|
| Always the biggest type, accuracy | 48.8% on the tuning folds, 47.5% on the exam |
| Elevation-only rule, exam accuracy | 70.0% |
| Final model (tuned LightGBM), exam accuracy and 95% range | 85.13% (82.8 to 88.8). The best rival, a plain random forest, scored 82.5% on the same exam |
| Final model, exam macro F1 and 95% range | 71.75% (61.9 to 73.0). Macro F1 gives each tree type equal weight |
| Random split against block split, same model | 82.72% against 74.24%: neighbouring cells look alike, so a random split flatters the model by about 8.5 points |
| Most confused pair of types | Spruce/Fir / Lodgepole Pine (52% of mistakes) |
| Calibration error (ECE) | 6.25 points; the model is over-confident |

An earlier Kaggle run of the same code picked other LightGBM settings and scored 77.67% on the exam, behind the random forest. Library versions were not recorded there, so I cannot say which difference caused the gap. Treat the exam score as sensitive to the tuning step.

## Limits
Blocks are a stand-in for map areas, so the exam shows how well the model travels to nearby unseen areas of this forest. It says nothing about other forests. The soil and wilderness columns describe the place, so the model partly learns where it is.

## Run it
```
python get_data.py --sample        # 20,000 rows for a quick check
COVER_SAMPLE=1 python -m pytest -q tests
./smoke.sh                         # all four notebooks on the sample, output in /tmp/covertype_smoke
python get_data.py                 # full file (11 MB download)
```
Heavy sizes sit behind environment variables: `COVER_TUNE_ROWS` (default 25,000), `COVER_FIT_ROWS` (200,000), `COVER_BOOT` (200), `COVER_SHAP` (2,000).

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
