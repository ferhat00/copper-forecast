"""
fair_value.py
=============
Experimental 3-month copper forecast from the gaps to four "fair values".

It failed the test set for it before the run: it beat naive in none of six LME
metals, copper among them, and a White Reality Check over 102 versions gave
p = 0.130. The published forecast stays naive. This is kept only to log dated
forecasts and compare them with naive once their outcomes are known.

The constants are that test's specification; changing one starts a different
forecast, which the existing log says nothing about.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.cointegration import compute_ect

logger = logging.getLogger(__name__)

STATUS = "experimental: failed its test"
TICKERS = {
    "copper_price": "HG=F",
    "gold": "GC=F",
    "oil_wti": "CL=F",
    "dxy": "DX-Y.NYB",
    "usd_cny": "USDCNY=X",
}
ANCHORS = [name for name in TICKERS if name != "copper_price"]
HORIZON = 63             # copper sessions
STEP = 5                 # the return regression takes every fifth session
MIN_GAP_ROWS = 756
MIN_TRAINING_ROWS = 208  # sampled rows, about four years
# First HG=F row. Every estimate expands from here and the sampled rows are
# counted from here, so a history that starts elsewhere gives other numbers.
FIRST_SESSION = pd.Timestamp("2000-08-30")
_MAX_INPUT_AGE_DAYS = 7

LOG_COLUMNS = [
    "status", "as_of", "logged_on", "horizon_sessions", "naive_usd_t",
    "raw_log_return", "scale", "forecast_log_return", "forecast_usd_t",
    "settled_on", "outcome_usd_t",
]


def model_inputs(market: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """The copper sessions through ``as_of``, each with the inputs' latest closes.

    Raises ``ValueError`` when a forecast from ``as_of`` would rest on a
    truncated copper history or a missing or old close.
    """
    copper = market["copper_price"].dropna().loc[FIRST_SESSION:as_of]
    if copper.empty or copper.index[0] != FIRST_SESSION:
        raise ValueError(f"copper history does not start on {FIRST_SESSION:%Y-%m-%d}")
    if copper.index[-1] != as_of:
        raise ValueError(f"copper ends {copper.index[-1]:%Y-%m-%d}, not {as_of:%Y-%m-%d}")
    columns = {"copper_price": copper}
    for name in ANCHORS:
        closes = market[name].dropna().loc[:as_of]
        if closes.empty or (as_of - closes.index[-1]).days > _MAX_INPUT_AGE_DAYS:
            raise ValueError(f"{name} has no close in the {_MAX_INPUT_AGE_DAYS} days to "
                             f"{as_of:%Y-%m-%d}")
        columns[name] = closes.reindex(copper.index, method="ffill")
    return pd.DataFrame(columns, index=copper.index)


def _log_price(prices: pd.Series) -> pd.Series:
    # WTI settled below zero in April 2020; such a close has no log.
    return np.log(prices.where(prices > 0))


def fair_value_forecasts(prices: pd.DataFrame) -> pd.DataFrame:
    """Forecasts on every fifth session of :func:`model_inputs`, and on the last.

    Columns: ``outcome`` (63-session log return, blank until known), ``raw``,
    ``scale`` and ``forecast`` (``scale * raw``). Each row uses only prices
    through its date.
    """
    copper = _log_price(prices["copper_price"])
    gaps = np.column_stack([
        compute_ect(copper, _log_price(prices[name]), window=MIN_GAP_ROWS) for name in ANCHORS
    ])
    design = np.column_stack([np.ones(len(prices)), gaps])
    outcome = (copper.shift(-HORIZON) - copper).to_numpy()
    complete = np.isfinite(design).all(axis=1)

    sampled = np.arange(0, len(prices), STEP)
    rows = np.union1d(sampled, [len(prices) - 1])
    raw = np.full(len(prices), np.nan)
    scale = np.zeros(len(prices))
    first = next((i for i in sampled if complete[i]), len(prices))
    for t in rows:
        settled = sampled[sampled <= t - HORIZON]
        # Scale toward naive by how well the settled forecasts did.
        made = settled[np.isfinite(raw[settled])]
        power = float(np.sum(raw[made] ** 2))
        if power > 0:
            scale[t] = np.clip(np.sum(raw[made] * outcome[made]) / power, 0.0, 1.0)
        history = settled[settled >= first]
        train = history[complete[history] & np.isfinite(outcome[history])]
        if complete[t] and len(history) > MIN_TRAINING_ROWS and len(train) >= MIN_TRAINING_ROWS:
            beta = np.linalg.lstsq(design[train], outcome[train], rcond=None)[0]
            raw[t] = design[t] @ beta

    return pd.DataFrame(
        {"outcome": outcome[rows], "raw": raw[rows], "scale": scale[rows],
         "forecast": (scale * raw)[rows]},
        index=prices.index[rows],
    )


def read_log(path) -> pd.DataFrame:
    """The log as text, so rewriting it leaves past entries byte for byte."""
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        return pd.DataFrame(columns=LOG_COLUMNS)


def update_log(log: pd.DataFrame, prices: pd.DataFrame, logged_on: str) -> pd.DataFrame:
    """Fill in outcomes now known, then add the forecast from the last session.

    A logged forecast is never changed, and a session is logged once.
    """
    log = log.copy()
    copper = prices["copper_price"]
    for i, entry in log[log["outcome_usd_t"] == ""].iterrows():
        as_of = pd.Timestamp(entry["as_of"])
        if as_of not in copper.index:
            logger.warning("No copper price for the forecast of %s; left unsettled",
                           entry["as_of"])
            continue
        due = copper.index.get_loc(as_of) + int(entry["horizon_sessions"])
        if due < len(copper):
            log.loc[i, "settled_on"] = f"{copper.index[due]:%Y-%m-%d}"
            log.loc[i, "outcome_usd_t"] = f"{copper.iloc[due]:.2f}"

    as_of = f"{prices.index[-1]:%Y-%m-%d}"
    if len(log) and as_of <= log["as_of"].max():
        return log
    latest = fair_value_forecasts(prices).iloc[-1]
    if not np.isfinite(latest["forecast"]):
        raise ValueError(f"the inputs give no forecast for {as_of}")
    price = float(copper.iloc[-1])
    entry = {
        "status": STATUS,
        "as_of": as_of,
        "logged_on": logged_on,
        "horizon_sessions": str(HORIZON),
        "naive_usd_t": f"{price:.2f}",
        "raw_log_return": f"{latest['raw']:.6f}",
        "scale": f"{latest['scale']:.6f}",
        "forecast_log_return": f"{latest['forecast']:.6f}",
        "forecast_usd_t": f"{price * np.exp(latest['forecast']):.2f}",
        "settled_on": "",
        "outcome_usd_t": "",
    }
    return pd.concat([log, pd.DataFrame([entry], columns=LOG_COLUMNS)], ignore_index=True)


def compare_with_naive(log: pd.DataFrame) -> dict:
    """Squared error of the settled forecasts against naive's.

    ``skill`` is 1 - forecast MSE / naive MSE: above 0 beats naive.
    """
    settled = log[log["outcome_usd_t"] != ""]
    if settled.empty:
        return {"settled": 0, "skill": None}
    outcome = np.log(settled["outcome_usd_t"].astype(float)
                     / settled["naive_usd_t"].astype(float))
    error = outcome - settled["forecast_log_return"].astype(float)
    naive_mse = float(np.mean(outcome ** 2))
    skill = 1 - float(np.mean(error ** 2)) / naive_mse if naive_mse > 0 else None
    return {"settled": len(settled), "skill": skill}
