# Applied Data Science Portfolio

Srijan Upadhyay. Data science case studies: EDA, modelling and evaluation on public datasets.

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

## Status

This repo is being rebuilt from notebooks into full case studies. Each case study has four notebooks with saved outputs, 45 or more figures that each carry a caption computed from the numbers, an HTML gallery and a PDF report. Hypotheses are written before they are tested, and a final exam set is opened once at the end. Progress is tracked in [issue #6](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/issues/6).

Legend: **Ready** = runs top to bottom with saved outputs. **Draft** = runs but light on analysis, or a case study whose final rerun is still in progress. **Broken** = has execution errors. **Rebuild** = queued for a full case-study rewrite.

## Layout

```
Featured Projects/      Diamond Price Prediction (rebuilt) and 2 projects queued for rebuild
Case_Studies/           Full case studies, one folder each (arrive with the case-study pull requests below)
reportkit/              Shared helper: saves each figure with its caption and builds the HTML and PDF report
Domain_Projects/        Healthcare, Finance, Retail, Energy, Education, Consumer tech
Core_ML_Projects/       EDA, Regression, NLP, Recommender, general analysis
Learning_Projects/      Small exercises and raw datasets
Archived/               Old experiments and tutorials (not maintained)
tests/                  Smoke tests for the shared helper
```

## Case studies

Every study lives in `Case_Studies/<name>/` with `notebooks/`, `src/`, `reports/` (figures, captions, results, HTML, PDF), a README and plain-words NOTES. Each one is a pull request that is reviewed before it is merged. Draft means the final rerun on the full data is still in progress.

The original dataset page for every study is listed in [Case_Studies/DATA_SOURCES.md](Case_Studies/DATA_SOURCES.md).

| Case study | Task | Pull request | Status |
|---|---|---|---|
| [Diamond price prediction](Featured%20Projects/Diamond_Price_Prediction/) | Regression | [#30](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/30) | Ready |
| Credit card fraud | Rare-event classification | [#33](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/33) | Ready, merged |
| Hotel booking cancellations | Classification | [#34](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/34) | Ready, merged |
| Household power consumption | Time series | [#35](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/35) | Ready, merged |
| Phishing websites | Classification | [#36](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/36) | Ready, merged |
| Online retail customers | Repeat purchase | [#31](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/31) | Ready, merged |
| Hospital readmission | Classification | [#32](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/32) | Ready, merged |
| Forest cover type | Multiclass | [#37](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/37) | Ready, merged |
| Census income | Classification, fairness | [#38](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/38) | Ready, merged |
| US flight delays | Classification | [#39](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/39) | Ready, merged |
| Spotify tracks | Popularity and genre | [#40](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/40) | Ready, merged |
| NYC taxi trips | Duration and tips | [#41](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/41) | Ready, merged |
| Amazon reviews | Text classification | [#42](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/42) | Ready, merged |
| PaySim mobile money | Fraud detection | [#43](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/43) | Ready, merged |
| Retailrocket | Recommendation | [#44](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/44) | Ready, merged |
| Criteo uplift | Causal uplift | [#45](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/45) | Ready, merged |
| Used car prices | Regression, price ranges | [#46](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/46) | Ready, merged |
| Backblaze drive failures | Survival and failure prediction | [#47](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/47) | Ready, merged |
| ACS PUMS pay, jobs and commutes | Survey regression, error bars | [#49](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/49) | Ready, merged |
| Stack Overflow survey | Survey regression | [#50](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/50) | Ready, merged |
| Ethereum price forecasting | Time series, leak audit | [#59](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/59) | Ready, merged |
| Book recommender | Recommendation, popularity trap | [#60](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/60) | Ready, merged |
| SMS spam red team vs blue team | Text classification | [#61](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/61) | Ready, merged |
| Car insurance claim frequency | Count regression, price-war simulation | [#62](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/62) | Ready, merged |
| Genshin review sentiment | Text classification, drift | [#63](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/63) | Ready, merged |
| Loan default with refer-to-a-human option | Classification, conformal sets | [#64](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/64) | Ready, merged |
| ESC-50 environmental sounds | Audio classification, leakage audit | [#70](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/70) | Ready, merged |
| Inside Airbnb London | Price regression, unseen boroughs | [#72](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/72) | Ready, merged |
| CMS inpatient hospital billing | Variance decomposition | [#73](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/73) | Ready, merged |
| US air pollution | Panel time series, change points | [#74](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/74) | Ready, merged |
| Beijing air quality | Forecasting, wind-aware features | [#75](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/75) | Ready, merged |
| Mexico COVID-19 mortality risk | Survival-style classification | [#76](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/76) | Ready, merged |
| Penn World Table validation audit | Panel forecasting, leakage | [#83](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/83) | Ready, merged |
| Company fundamentals | Classification, look-ahead audit | [#84](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/84) | Ready, merged |
| Fitbit activity | Forecasting for unseen people | [#85](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/85) | Ready, merged |
| HCAHPS hospital ratings | Panel regression, shrinkage | [#86](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/86) | Ready, merged |
| Jena weather | Forecast skill atlas | [#87](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/pull/87) | Ready, merged |

Two more are written but not run yet (ESC-50 audio, Airbnb London); they need a heavy compute run. The rest of the planned datasets are tracked as open issues.

## Projects

### Featured
| Project | Task | Status |
|---|---|---|
| [Ethereum LSTM Forecasting](Featured%20Projects/Ethereum_LSTM_Forecasting/) | Time series | Rebuilt as a case study, merged in PR #59 |
| [Genshin Sentiment Analysis](Featured%20Projects/Genshin_Sentiment_Analysis/) | NLP | Rebuilt as a case study, merged in PR #63 |

### Domain projects
| Project | Domain | Status |
|---|---|---|
| [MIMIC-IV ICU mortality](Domain_Projects/Healthcare/mimic-iv-clinical-analysis/) | Healthcare | Modular `src/` and tests exist; compiled notebook is Broken |
| [Home Credit default risk](Domain_Projects/Finance/home-credit-risk/) | Finance | Draft |
| [Bitcoin AML graph](Domain_Projects/Finance/Finance_Advanced_Projects/02_Financial_Crime_Graph/) | Finance | Draft |
| [Real estate pricing](Domain_Projects/Finance/Finance_Advanced_Projects/04_Real_Estate_Pricing/) | Finance | Draft |
| [Optiver volatility](Domain_Projects/Finance/Finance_Advanced_Projects/optiver-realized-volatility-prediction/) | Finance | Draft |
| [Financial sentiment (FinBERT)](Domain_Projects/Finance/Finance_Advanced_Projects/archive%20(3)/) | Finance | Draft |
| [Olist e-commerce](Domain_Projects/Retail_Ecommerce/Ecommerce/) | Retail | Draft, most charts of any project |
| [Solar panel efficiency](Domain_Projects/Energy_Sustainability/Solar%20Panel%20Efficiency/) | Energy | Broken (1 error cell) |
| [Study abroad](Domain_Projects/Education/Study%20Abroad/) | Education | Draft |
| [Laptop data India](Domain_Projects/Technology_Consumer/Laptop%20Data/) | Consumer tech | Ready |
| [Olympics and economics](Domain_Projects/Technology_Consumer/Olympics%20Medal/) | Consumer tech | Ready |

### Core ML
| Area | Notebooks | Status |
|---|---|---|
| [EDA](Core_ML_Projects/EDA/) | DebtPenny, car data, main | Ready |
| [Regression](Core_ML_Projects/Regression/) | Diabetes, Loan approval, Finance | Finance is Broken (18 error cells) |
| [NLP](Core_ML_Projects/NLP_Projects/) | Language ID, resume screening, SMS spam, summarization, election and WhatsApp sentiment | Resume screening and SMS spam are Broken (1 error cell each) |
| [Recommender](Core_ML_Projects/Recommender_Systems/) | Book recommendation | Draft |
| [Analysis](Core_ML_Projects/Analysis_Projects/) | COVID vaccines, Google search, billionaires | Draft |

## Run

```bash
git clone https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio.git
cd Applied-Data-Science-Portfolio
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Some notebooks use extra packages (PyTorch, transformers, torch-geometric) that are not in the root `requirements.txt`. Check each project folder.

## Case-study standard (for rebuilt projects)

1. Problem, decision it supports, data source and licence.
2. EDA: target, missingness, distributions, correlations, segment cuts, outliers. 30+ saved figures per project.
3. Baseline first, then models. Cross-validation with mean and std. Time-based split for time series.
4. Leakage check, error analysis, calibration or residuals, SHAP or feature importance.
5. Results table, limitations, what did not work.
6. Reproducible: fixed seeds, pipeline code in `src/`, one smoke test, exported PDF report.

## License

Apache 2.0. See [LICENSE](LICENSE).
