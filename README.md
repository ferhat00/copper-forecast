# copper-forecast

> **Professional-grade copper spot price forecasting model in Python**

A modular, production-quality pipeline for forecasting Comex copper prices using an ensemble
of econometric and machine-learning models, fed by a rich feature set covering supply/demand
fundamentals, macro/financial overlays, cointegration signals, regime
detection, and technical indicators.

---

## Key Features

| Capability | Details |
|---|---|
| **Data ingestion** | yfinance + FRED + CFTC COT (public API, no key) — daily or monthly rows from 2010 |
| **Feature engineering** | 120+ features: price-derived, cross-asset, macro, calendar (quarter-end, US holidays, options expiry), cointegration ECTs, HMM regime dummies |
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

The following are always required: `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `yfinance`, `pandas_market_calendars`, `plotly`, `optuna`.

### Optional dependencies

| Package | Used for | Install |
|---|---|---|
| `xgboost` | XGBoostModel, Ensemble, SHAP | `pip install xgboost` |
| `lightgbm` | LGBMModel, Ensemble, QuantileForecaster, Hybrid residual model | `pip install lightgbm` |
| `prophet` | ProphetModel (Bayesian structural time series) | `pip install prophet` |
| `hmmlearn` | RegimeDetector (HMM market regime classification) | `pip install hmmlearn` |
| `shap` | Feature importance & explainability | `pip install shap` |
| `fredapi` | FRED macro data | `pip install fredapi` |

`requirements.txt` pins the versions this code was checked with, on Python 3.11.
A missing optional package skips its component.

### API keys (optional)

```bash
# FRED macro data (free key from https://fred.stlouisfed.org/docs/api/fred/)
export FRED_API_KEY="your_key_here"
```

Keep these keys, and `EIA_API_KEY` and `ALPHA_VANTAGE_API_KEY` if you use those sources, in environment
variables. The Kaggle notebooks read the FRED, EIA and Alpha Vantage keys from Kaggle Secrets under the same
names. Never write a key in `config.yaml`: it is tracked in this public repository.

A source with no key, or one that fails, is left out with a warning. Nothing is filled with
made-up series. The CFTC positioning data needs no key.

---

## Quick Start

### Option 1 — Jupyter Notebook (recommended)

```bash
jupyter notebook copper_forecast.ipynb
```

Run all cells top-to-bottom. The notebook is self-contained and will:

1. Download data from yfinance, FRED, and the CFTC (2010-present)
2. Run cointegration tests and compute error-correction terms
3. Detect market regimes with a 3-state HMM
4. Engineer 120+ features (price, cross-asset, macro, calendar, structural)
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

# Load data (2010-present; COT positioning is in the raw data)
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
├── scripts/                       # Monthly review; experimental forecast log
├── forecast_log/                  # Dated experimental forecasts
├── README.md
├── src/
│   ├── data_ingestion.py          # yfinance + FRED + COT download pipeline
│   ├── feature_engineering.py     # Technical, cross-asset, macro, calendar features
│   ├── models.py                  # Naive, Ridge, XGBoost, LightGBM, Ensemble, Quantile
│   ├── models_prophet.py          # Prophet with exogenous regressors
│   ├── models_hybrid.py           # Linear backbone + ML residual correction
│   ├── models_stacking.py         # Stacking ensemble with Ridge meta-learner
│   ├── models_scaled.py           # Scales any forecast toward naive
│   ├── fair_value.py              # Experimental 3-month forecast and its log (failed its test)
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
    ├── test_naive_gate.py         # Selection against naive and scaling
    ├── test_data_feed.py          # Data loading on recorded observations
    ├── test_data_ingestion_keys.py  # API keys never reach the log
    ├── test_kaggle_notebooks.py   # Kaggle notebooks read settings in place
    ├── test_fair_value_log.py     # The experimental forecast and its log
    └── data/                      # The recorded observations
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
| [yfinance](https://github.com/ranaroussi/yfinance) | HG=F (`copper_price`), GC=F (`gold`), ALI=F (`aluminium`), CL=F (`oil_wti`), DX-Y.NYB (`dxy`), USDCNY=X (`usd_cny`), ^GSPC (`sp500`), ^VIX (`vix`) | Free |
| [FRED](https://fred.stlouisfed.org/) | INDPRO year-over-year growth (`indpro_yoy`), DFII10 (`real_yield_10y`), T10YIE (`inflation_be_10y`) | Free (API key) |
| [CFTC COT](https://publicreporting.cftc.gov/) | Copper (contract 085692) commercial and non-commercial net positioning, open interest, speculative ratio; daily rows from September 2022; raw data, not a model feature | Free (no key) |

The other inputs (EIA, Alpha Vantage, inventories, Chile exports, futures basis) and the
publication lag of each are listed at the top of `src/data_ingestion.py`.

`load_data` logs each input's row count and last date. It leaves out, with a warning, an
input that is empty, has ended or is too short, and stops if the copper price lacks the
last completed session or there are too few rows. Sessions are CME trade dates, closing at the copper (HG)
contract's time, from `pandas_market_calendars`.

`load_data` judges which inputs to keep at its last row. To fit and compare models, pass
`holdout_rows` (the holdout plus the longest horizon, as the notebooks do): the choice is
then made at the last training row, so later data cannot add or drop a column. An input
that stops after that cutoff leaves blanks on later rows, with a warning. The frame records
the cutoff as `df.attrs["training_cutoff"]`. For a forecast from the latest date, also pass
`return_live=True` and build the second frame's rows with `live_inputs`.

The notebooks and `scripts/run_monthly_review.py` train on rows up to the cutoff and score
the test window, whose dates are the last holdout-sized run of copper rows with a known
outcome; rows lost to a missing input shrink the window rather than move it. The rows between
cutoff and window let training outcomes mature. When fewer than two rows can be tested, a
notebook prints the naive forecast from the latest date and stops.

The futures basis comes from `lme_basis_csv`. Without a usable file it is left out unless
`lme_basis_try_comex` asks for the COMEX curve.

What "known on the row's date" covers, and where it does not:

- `indpro_yoy` compares the newest month with the same month a year earlier, both from one
  ALFRED vintage, on the business day after that vintage was released.
- DFII10 and T10YIE, and the optional EIA, Alpha Vantage, inventory and Chile inputs, are
  the provider's current values, placed an assumed number of business days later.
- A CFTC report is used from the business day after the publication time the CFTC's API
  records for it. The API loaded its older reports in bulk on 13 September 2022, so rows
  before then carry no positioning. A report with no recorded time is left out.

---

## Feature Engineering Summary

| Group | Features |
|---|---|
| **Price-derived** | Log returns (1/5/22d), realised vol (5/22/66d), z-score vs 200d MA, RSI-14, MACD, Bollinger width |
| **Cross-asset** | Gold/Cu ratio, Oil/Cu ratio, Al-Cu spread %, DXY level & 22d return, USD/CNY, S&P 500 return |
| **Macro** | Industrial production YoY, real yield level & 22d change, inflation breakeven |
| **Calendar** | Month sin/cos, Chinese New Year flag, quarter-end flag, US holiday flag, options expiry flag |
| **Cointegration** | Past-only error-correction terms against each asset (252 daily or 36 monthly rows to start); the Engle-Granger test is reported only |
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

## Experimental 3-month fair-value log

**This signal failed its test. The published forecast stays naive.** It regresses the log
copper price separately on gold, WTI oil, the dollar index and the yuan, forecasts the
63-session return from the four gaps, and scales that forecast toward naive
(`src/fair_value.py`). The test, fixed before it was run, asked it to beat naive in at least
four of six LME metals with a White Reality Check p-value below 0.05. It beat naive in none,
and p was 0.130. On COMEX copper, the series logged here, it had 10.6% less squared error
than naive from 2012 to 2026, but 41.6% more in the late 1990s.

The log gathers forecasts made before their outcomes, to compare with naive later:

```bash
python scripts/log_fair_value_forecast.py
```

Each run adds the forecast from the last completed COMEX session to
`forecast_log/fair_value_3m_experimental.csv`, fills in the price 63 sessions after each
older forecast once known, and prints the skill against naive. Logged forecasts are never
rewritten. Nothing runs this on a schedule: run it for each date you want logged (weekly
is enough) and commit the file. Forecasts a week apart share most of their 63 sessions, so
many rows amount to only a few independent outcomes.

---

## Configuration

The weekly and monthly notebooks read `config_weekly.yaml` and `config_monthly.yaml`.
Running locally (Python 3.11), copy the matching template and add your keys; git ignores
both copies. The Kaggle notebooks read the same file from a private dataset and the keys from
Kaggle Secrets:

```bash
cp config_weekly.example.yaml config_weekly.yaml
cp config_monthly.example.yaml config_monthly.yaml
```

The main notebook keeps its settings in the `CFG` dictionary at its top:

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
    'random_seed':        42,
    'output_dir':         './outputs',
}
```

---

## License

MIT — see [LICENSE](LICENSE).
