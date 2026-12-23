# Applied Data Science Portfolio

Srijan Upadhyay. Data science case studies: EDA, modelling and evaluation on public datasets.

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

## Status

Work in progress. This repo is being rebuilt from notebooks into full case studies. Each finished case study will ship with a notebook (outputs saved), a figure set, a results table against a baseline, and a PDF report. Progress is tracked in [issue #6](https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio/issues/6).

Legend: **Ready** = runs top to bottom with saved outputs. **Draft** = runs but light on analysis. **Broken** = has execution errors. **Rebuild** = queued for a full case-study rewrite.

## Layout

```
Featured Projects/      3 projects queued for full case-study rebuild
Domain_Projects/        Healthcare, Finance, Retail, Energy, Education, Consumer tech
Core_ML_Projects/       EDA, Regression, NLP, Recommender, general analysis
Learning_Projects/      Small exercises and raw datasets
Archived/               Old experiments and tutorials (not maintained)
```

## Projects

### Featured (Rebuild)
| Project | Task | Status |
|---|---|---|
| [Diamond Price Prediction](Featured%20Projects/Diamond_Price_Prediction/) | Regression | Rebuild. README metrics (R2 ~0.98) not yet backed by saved outputs |
| [Ethereum LSTM Forecasting](Featured%20Projects/Ethereum_LSTM_Forecasting/) | Time series | Rebuild. Only ~2 months of 2018 data |
| [Genshin Sentiment Analysis](Featured%20Projects/Genshin_Sentiment_Analysis/) | NLP | Rebuild. README accuracy (85%) not yet backed by saved outputs |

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
