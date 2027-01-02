"""
Add today's experimental 3-month copper fair-value forecast to its log.

The signal failed its test (see ``src/fair_value.py``). The published forecast
stays naive. Each run also fills in the outcomes that have become known and
prints how the logged forecasts compare with naive.

Run from the repo root:
    python scripts/log_fair_value_forecast.py
"""

from __future__ import annotations

import logging
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.data_ingestion import expected_session, fetch_yfinance  # noqa: E402
from src.fair_value import (  # noqa: E402
    FIRST_SESSION, STATUS, TICKERS, compare_with_naive, model_inputs, read_log, update_log,
)

LOG_PATH = os.path.join(REPO, "forecast_log", "fair_value_3m_experimental.csv")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    as_of = expected_session()
    market = fetch_yfinance(
        tickers=TICKERS,
        start=(FIRST_SESSION - pd.Timedelta(days=30)).date().isoformat(),
        end=(as_of + pd.Timedelta(days=1)).date().isoformat(),
    ).sort_index()
    log = update_log(read_log(LOG_PATH), model_inputs(market, as_of),
                     logged_on=pd.Timestamp.now(tz="UTC").date().isoformat())

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log.to_csv(LOG_PATH, index=False, lineterminator="\n")

    latest = log.iloc[-1]
    print(f"3-month fair-value forecast, {STATUS}. The published forecast is naive.")
    print(f"From {latest['as_of']}: {float(latest['forecast_usd_t']):,.0f} $/t; "
          f"naive {float(latest['naive_usd_t']):,.0f} $/t.")
    result = compare_with_naive(log)
    if result["skill"] is None:
        print(f"Settled forecasts: {result['settled']}; nothing to compare yet.")
    else:
        print(f"Settled forecasts: {result['settled']}; skill against naive "
              f"{result['skill']:+.1%} (above 0 beats naive). Their 63-session windows "
              f"overlap, so they are far fewer independent outcomes.")


if __name__ == "__main__":
    main()
