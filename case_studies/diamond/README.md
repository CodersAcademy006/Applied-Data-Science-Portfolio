# Diamond price prediction

Can we guess what a diamond costs from its weight, grades and size? This case study answers that on 53,940 diamonds, and spends as much time checking the data as building the model.

## Three numbers to remember

| | |
|---|---|
| **3.8%** | typical miss of the final model on 10,755 diamonds it never saw (about $251) |
| **18%** | extra price of an Ideal cut over a Fair cut once weight, colour and clarity are held equal. Ideal looks cheaper on average because Ideal stones tend to be smaller |
| **3.2x** | what the price does when weight doubles. Weight alone explains 93% of the ups and downs in log price |

## What is in here

| Notebook | What it does |
|---|---|
| `00_what_we_have` | Reads the old notebook, re-runs its recipe, and looks at raw rows before any chart |
| `01_audit_and_eda` | Counts every data problem, cleans with a logged reason per rule, then tests five written-down guesses (a wrong guess is reported as wrong) |
| `02_features_and_models` | Baselines first, a 6-model race with 5-fold cross-validation, a log-vs-dollars test, which columns matter, a tuning grid, a learning curve |
| `03_evaluation_and_interpretation` | The untouched 20% exam opened once, where the model goes wrong, price ranges, permutation importance, SHAP and partial dependence |

47 figures, each with a note on what it shows and a conclusion computed from the data. `reports/report.html` and `reports/report.pdf` (built by CI, see the Build Reports run, or run `python build_report.py`) are formal reports (abstract, aim and questions, data, method, results, discussion, conclusions, limitations) built from `reports/narrative.json`; `python build_report.py` rebuilds them without re-running the notebooks. `NOTES.md` is the running lab log in the order things were found.

## What the old README said, and what held up

The old notebook had 25 code cells and only 5 with a saved result. Re-running it:

| Model | Old README | Re-run | Verdict |
|---|---|---|---|
| Random Forest | error $547, 0.981 | error $547, 0.981 | reproduces |
| XGBoost | error $555, 0.980 | error $555, 0.980 | reproduces |
| Linear, Decision Tree, KNN | as listed | off by up to $207 | do not reproduce, so they are not quoted here |

The old setup was already strong (4.3% typical miss on the exam). The new model reaches 3.8%. The gain comes from training on log price, which helps most on cheap stones (2.6% vs 4.8% miss on the cheapest fifth), and from a clean, honest test. Fixing the grade order and removing duplicates changed the score very little. Both are kept because they make the data truthful.

## Findings

- **Data problems:** 168 of 53,940 rows removed (20 with a size of zero, 3 with an impossible size, 145 duplicates). In the duplicate test, 90 of the 10,755 quiz rows (0.8%) had an exact twin in the practice rows. Their miss was $150 against $284 for the rest, so duplicates flatter a score a little.
- **Cut:** Ideal is the cheapest cut on average. With weight, colour and clarity held equal it costs about 18% more than Fair. The premium is clear for mid-size stones (1 to 3 carat).
- **Round weights:** prices jump just under a round weight. The jump near 1 carat sits between 0.98 and 0.99 carat, and few stones sit at those two weights, so the exact spot is shaky. The round-weight flags did not improve the model.
- **Price spread:** the spread of prices grows about 21 times from light to heavy stones. That is why log price is the working scale.
- **Grades matter:** removing the clarity and colour grades hurts the score by 10.7 points. Removing size, depth or table columns changes almost nothing.
- **Ranges:** the 80% price range holds 75% of real prices on the exam, so it is a little too narrow.
- **Weak spots:** above $15,000 the miss is 4.8% and the model guesses 4.9% low on average. Treat those predictions as less certain.

## Reproduce

```bash
pip install -r requirements.txt        # from the repo root
cd "case_studies/diamond/notebooks"
jupytext --to ipynb 0*.py
jupyter nbconvert --to notebook --execute --inplace 0*.ipynb   # about 25 minutes in total
```

The raw data lives in `data/diamonds.csv`. The helper code is in `src/` and the figure and report builder is `reportkit/` at the repo root. `pytest tests/` runs a quick smoke test.

## Limits

- One dataset of one catalogue, so prices reflect that market at that time. Nothing here predicts future prices.
- The cut grades are the seller's labels. No one re-graded the stones.
- Tuning was a small grid on purpose. The best cell sat at the edge of the grid, so a wider search could find slightly better settings.
- The old notebook is kept as `Diamond_Price_Prediction.ipynb` for comparison and is not part of the pipeline.
