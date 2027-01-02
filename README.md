# copper-forecast

> **Professional-grade copper spot price forecasting model in Python**

A modular, production-quality pipeline for forecasting Comex copper prices using an ensemble
of econometric and machine-learning models, fed by a rich feature set covering supply/demand
fundamentals, macro/financial overlays, COT positioning, cointegration signals, regime
detection, and technical indicators.

---

## Key Features

| Capability | Details |
|---|---|
| **Data ingestion** | yfinance + FRED API + CFTC COT (via Nasdaq Data Link) — 15+ years of daily data from 2010 |
| **Feature engineering** | 120+ features: price-derived, cross-asset, macro, calendar (quarter-end, US holidays, options expiry), COT positioning, cointegration ECTs, HMM regime dummies |
| **Models** | Naive · Ridge · XGBoost · LightGBM · ARIMAX (notebooks) · Prophet · Residual boost (linear + LightGBM) · Weighted Ensemble · Stacking Ensemble (meta-learner) |
| **Tuning** | Optuna walk-forward hyperparameter search |
| **Validation** | Expanding-window CV + out-of-sample backtest, scored against naive |
| **Selection** | A model is used only when it beats naive out of sample; otherwise the forecast is naive |
| **Forecast** | Point estimate + 80% CI from quantile regression, conformal intervals, and Prophet uncertainty |
| **Regime detection** | 3-state Gaussian HMM (bear / sideways / bull) |
| **Cointegration** | Engle-Granger tests + rolling error-correction terms vs gold, aluminium, oil, DXY, CNY |
| **Feature pruning** | Automatic SHAP-based removal of low-importance features |
| **Explainability** | SHAP beeswarm & importance bar charts |
| **Scenario analysis** | What-if engine with 7 built-in scenarios + custom shocks + sensitivity sweeps |
| **Export** | CSV + JSON output for Power BI / Tableau / APIs |

---

## Installation

```bash
pip install -r requirements.txt
```

### Core dependencies

The following are always required: `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `yfinance`, `plotly`, `optuna`.

### Optional dependencies

| Package | Used for | Install |
|---|---|---|
| `xgboost` | XGBoostModel, Ensemble, SHAP | `pip install xgboost` |
| `lightgbm` | LGBMModel, Ensemble, QuantileForecaster, Hybrid residual model | `pip install lightgbm` |
| `prophet` | ProphetModel (Bayesian structural time series) | `pip install prophet` |
| `hmmlearn` | RegimeDetector (HMM market regime classification) | `pip install hmmlearn` |
| `nasdaqdatalink` | COT positioning data from CFTC | `pip install nasdaqdatalink` |
| `shap` | Feature importance & explainability | `pip install shap` |
| `fredapi` | FRED macro data | `pip install fredapi` |

All optional dependencies degrade gracefully — the pipeline runs with synthetic fallbacks or skips the component if a package is missing.

### API keys (optional)

```bash
# FRED macro data (free key from https://fred.stlouisfed.org/docs/api/fred/)
export FRED_API_KEY="your_key_here"

# Nasdaq Data Link for COT data (free key from https://data.nasdaq.com/)
export NASDAQ_DATA_LINK_API_KEY="your_key_here"
```

Keep these keys, and `EIA_API_KEY` and `ALPHA_VANTAGE_API_KEY` if you use those sources, in environment
variables. The Kaggle notebooks read the FRED, EIA and Alpha Vantage keys from Kaggle Secrets under the same
names. Never write a key in `config.yaml`: it is tracked in this public repository.

If no keys are provided, synthetic placeholder series are used (safe for testing and development).

---

## Quick Start

### Option 1 — Jupyter Notebook (recommended)

```bash
jupyter notebook copper_forecast.ipynb
```

Run all cells top-to-bottom. The notebook is self-contained and will:

1. Download data from yfinance, FRED, and COT (2010-present)
2. Run cointegration tests and compute error-correction terms
3. Detect market regimes with a 3-state HMM
4. Engineer 120+ features (price, cross-asset, macro, calendar, COT, structural)
5. Auto-prune low-importance features via SHAP
6. Train and tune the models (set `optuna_trials=0` to skip tuning)
7. Run walk-forward CV, select a model only if it beats naive there, and report it on the holdout
8. Produce the selected model's forecast with an 80% CI
9. Generate SHAP explainability plots
10. Run scenario analysis with 7 built-in + custom scenarios
11. Export results to `./outputs/`

### Option 2 — Python scripts

```python
from src.data_ingestion import load_data
from src.feature_engineering import build_features, split_features_targets
from src.cointegration import add_cointegration_features
from src.models import NaiveModel, LinearModel, XGBoostModel, LGBMModel, QuantileForecaster
from src.models_scaled import with_scaled, recentre_interval
from src.evaluation import compare_models, select_best_model

# Load data (2010-present, with COT positioning)
df = load_data(start="2010-01-01", include_cot=True)

# Add cointegration ECT features
df, coint_results = add_cointegration_features(df)

# Build features (includes 1-day, 1-week, 1-month, 3-month horizons)
feats = build_features(df, horizons=[1, 5, 22, 66])
X, y_ret, y_price = split_features_targets(feats, horizon=22)

# Walk-forward every model, raw and scaled toward naive
models = [NaiveModel(), LinearModel(), XGBoostModel(), LGBMModel()]
summary, _ = compare_models(models, X, y_ret, initial_train_size=504,
                            step_size=22, horizon=22)
print(summary)  # rmse_skill first: above 0 beats naive

# "Naive (RW)" unless a model beats it
best = select_best_model(summary, criterion="rmse_skill")["best"]
model = {m.name: m for m in with_scaled(models, horizon=22)}[best]
model.fit(X, y_ret)
forecast = model.predict(X.tail(1))  # 22-day log return

# 80% interval centred on the forecast
quantiles = QuantileForecaster(alpha=0.80)
quantiles.fit(X, y_ret)
band = recentre_interval(quantiles.predict(X.tail(1)), forecast)  # lower, median, upper
```

---

## Repository Structure

```
copper-forecast/
├── copper_forecast.ipynb          # Main notebook (start here)
├── requirements.txt               # Python dependencies
├── README.md
├── src/
│   ├── data_ingestion.py          # yfinance + FRED + COT download pipeline
│   ├── feature_engineering.py     # Technical, cross-asset, macro, calendar features
│   ├── models.py                  # Naive, Ridge, XGBoost, LightGBM, Ensemble, Quantile
│   ├── models_prophet.py          # Prophet with exogenous regressors
│   ├── models_hybrid.py           # Linear backbone + ML residual correction
│   ├── models_stacking.py         # Stacking ensemble with Ridge meta-learner
│   ├── models_scaled.py           # Scales any forecast toward naive
│   ├── evaluation.py              # Walk-forward CV, OOS backtest, model selection
│   ├── visualization.py           # Plotly interactive charts + regime overlay
│   ├── scenario_analysis.py       # What-if scenario engine
│   ├── cointegration.py           # Engle-Granger tests + rolling ECT features
│   ├── regime_detection.py        # HMM regime detector (3-state)
│   ├── cot_data.py                # CFTC COT positioning data ingestion
│   └── feature_pruning.py         # SHAP-based automatic feature pruning
└── tests/
    ├── test_copper_forecast.py    # Core module tests
    ├── test_new_models.py         # Prophet and stacking tests
    ├── test_regime_cointegration.py  # Regime + cointegration tests
    ├── test_cot_data.py           # COT data tests
    └── test_naive_gate.py         # Selection against naive and scaling
```

---

## Running Tests

```bash
pytest tests/ -v
```

Some tests skip if optional dependencies like xgboost, lightgbm, prophet, or hmmlearn are not installed.

---

## Data Sources

| Source | Series | Key |
|---|---|---|
| [yfinance](https://github.com/ranaroussi/yfinance) | HG=F (copper), DX-Y.NYB (DXY), GC=F (gold), ALI=F (aluminium), CL=F (oil), CNYUSD=X, ^GSPC (S&P 500) | Free |
| [FRED](https://fred.stlouisfed.org/) | INDPRO, DFII10, T10YIE, MANEMP, M2SL | Free (API key) |
| [CFTC COT](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm) | Commercial/non-commercial net positioning, open interest | Free (via Nasdaq Data Link API key) |

---

## Feature Engineering Summary

| Group | Features |
|---|---|
| **Price-derived** | Log returns (1/5/22d), realised vol (5/22/66d), z-score vs 200d MA, RSI-14, MACD, Bollinger width |
| **Cross-asset** | Gold/Cu ratio, Oil/Cu ratio, Al-Cu spread %, DXY level & 22d return, CNY/USD, S&P 500 return |
| **Macro** | Industrial production YoY, real yield level & 22d change, inflation breakeven |
| **Calendar** | Month sin/cos, Chinese New Year flag, quarter-end flag, US holiday flag, options expiry flag |
| **COT positioning** | Commercial net, non-commercial (speculative) net, open interest, speculative ratio |
| **Cointegration** | Error-correction terms (rolling 252d OLS) for cointegrated copper-asset pairs |
| **Regime** | HMM state labels (bear/sideways/bull) + one-hot encoding |
| **Lags** | 1, 5, 22-day lags of all above features |

---

## Models

| Model | Type | Prediction Intervals | Notes |
|---|---|---|---|
| **Naive (RW)** | Baseline | No | Always predicts 0 return |
| **Ridge** | Linear | No | StandardScaler + L2 regularisation |
| **XGBoost** | Tree ensemble | Via QuantileForecaster | Optuna-tuned |
| **LightGBM** | Tree ensemble | Via QuantileForecaster | Optuna-tuned |
| **ARIMAX** | Econometric | Yes (built-in) | `SARIMAX(p,0,q)`; defined in the monthly and Kaggle notebooks |
| **Prophet** | Bayesian structural | Yes (built-in) | Optional dependency |
| **Residual boost** | Linear + ML | Via base model | Ridge backbone + LightGBM residual correction |
| **Weighted Ensemble** | Averaging | Via QuantileForecaster | Equal-weight XGBoost + LightGBM |
| **Stacking Ensemble** | Meta-learner | No | Ridge trained on walk-forward OOF predictions |

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **RMSE skill** | 1 − MSE of the model / MSE of naive; above 0 beats naive |
| RMSE | Root mean squared error of return predictions |
| MAE | Mean absolute error |
| MAPE | Mean absolute percentage error |
| Directional accuracy | % of predictions with correct sign |
| **Signal Sharpe** | Annualised Sharpe ratio of a long/short strategy based on predicted direction |
| **Information ratio** | Excess return vs naive benchmark per unit tracking error |

---

## Model Selection

`select_best_model` keeps a model only when its RMSE skill is above 0 **and** a
one-sided test (Diebold-Mariano or Clark-West) says it beats naive. Otherwise
the forecast is naive: the price stays where it is. Selecting naive is a normal
result for copper prices.

The notebooks choose from the walk-forward table, which covers the data before
the holdout. The holdout takes no part in the choice and only reports how the
picked model did there, so that figure can be negative. A model with no
walk-forward score, such as the stacking ensemble, is never picked.

Every model is also scored scaled toward naive (`Scaled(...)`), with a factor
from 0 to 1 learned only from forecasts whose outcome was already known.

---

## Configuration

All settings live in the `CFG` dictionary at the top of the notebook:

```python
CFG = {
    'start_date':        '2010-01-01',
    'forecast_horizon':  22,              # 1-month ahead (trading days)
    'all_horizons':      [1, 5, 22, 66],  # 1-day, 1-week, 1-month, 3-month
    'lags':              [1, 5, 22],
    'initial_train_size': 504,
    'cv_step_size':       22,
    'holdout_size':       252,
    'ci_alpha':           0.80,
    'optuna_trials':      50,             # 0 to skip tuning
    'fred_api_key':       None,           # or set FRED_API_KEY env var
    'nasdaq_api_key':     None,           # or set NASDAQ_DATA_LINK_API_KEY env var
    'random_seed':        42,
    'output_dir':         './outputs',
}
```

---

## License

MIT — see [LICENSE](LICENSE).
