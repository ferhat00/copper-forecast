"""
cot_data.py
===========
CFTC Commitments of Traders (COT) positioning for COMEX copper.

The report counts positions as of Tuesday and is published on Friday afternoon,
after copper's daily settlement, so a count is first usable the next business
day.  Data come from the CFTC's public reporting API (legacy report, futures and
options combined); no key is needed.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

logger = logging.getLogger(__name__)

COT_URL = "https://publicreporting.cftc.gov/resource/jun7-fc8e.json"
# CFTC contract market code of COMEX copper.  088691 is gold.
COPPER_CONTRACT = "085692"

_FIELDS = {
    "noncomm_long": "noncomm_positions_long_all",
    "noncomm_short": "noncomm_positions_short_all",
    "comm_long": "comm_positions_long_all",
    "comm_short": "comm_positions_short_all",
    "open_interest": "open_interest_all",
}


def fetch_cot_data(start: str = "2010-01-01", end: Optional[str] = None) -> pd.DataFrame:
    """Download weekly copper positioning.

    Parameters
    ----------
    start, end:
        ISO date window on the Tuesday report date.  ``end`` defaults to today.

    Returns
    -------
    pd.DataFrame
        ``commercial_net``, ``noncommercial_net``, ``open_interest`` and
        ``spec_ratio``, indexed by report date.  Empty when the request fails.
    """
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")
    query = {
        "cftc_contract_market_code": COPPER_CONTRACT,
        "$where": f"report_date_as_yyyy_mm_dd between '{start}' and '{end}'",
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": 50000,
    }
    try:
        resp = requests.get(COT_URL, params=query, timeout=30)
        resp.raise_for_status()
        rows = resp.json()
        df = parse_cot_rows(rows)
    except Exception as exc:
        logger.warning("COT: CFTC fetch failed, leaving positioning out — %s", exc)
        return pd.DataFrame()
    logger.info("COT: fetched %d weekly reports for contract %s", len(df), COPPER_CONTRACT)
    return df


def parse_cot_rows(rows: list[dict]) -> pd.DataFrame:
    """Turn the API's report rows into net positions."""
    if not rows:
        return pd.DataFrame()
    index = pd.DatetimeIndex([row["report_date_as_yyyy_mm_dd"][:10] for row in rows])
    raw = pd.DataFrame(
        {name: [float(row[field]) for row in rows] for name, field in _FIELDS.items()},
        index=index,
    ).sort_index()
    out = pd.DataFrame({
        "commercial_net": raw["comm_long"] - raw["comm_short"],
        "noncommercial_net": raw["noncomm_long"] - raw["noncomm_short"],
        "open_interest": raw["open_interest"],
    })
    out["spec_ratio"] = out["noncommercial_net"] / out["open_interest"]
    return out


def release_dates(report_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The day each report is published: Friday, or a day later in a holiday week.

    Delays during US government shutdowns are not modelled.
    """
    holidays = USFederalHolidayCalendar().holidays(
        report_dates.min() - pd.Timedelta(days=7), report_dates.max() + pd.Timedelta(days=7))
    released = []
    for report in report_dates:
        friday = report + pd.Timedelta(days=(4 - report.weekday()) % 7)
        monday = friday - pd.Timedelta(days=4)
        if ((holidays >= monday) & (holidays <= friday)).any():
            friday += pd.offsets.BDay(1)
        released.append(friday)
    return pd.DatetimeIndex(released)


def align_cot_to_daily(cot_df: pd.DataFrame, daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Place each weekly report on the rows where it was already public.

    Parameters
    ----------
    cot_df:
        Output of :func:`fetch_cot_data`, indexed by report date.
    daily_index:
        The target daily date index.

    Returns
    -------
    pd.DataFrame
        Positioning columns on ``daily_index``, carried forward from the business
        day after each release.
    """
    usable = cot_df.copy()
    usable.index = release_dates(cot_df.index) + pd.offsets.BDay(1)
    usable = usable[~usable.index.duplicated(keep="last")]
    return usable.reindex(daily_index, method="ffill")
