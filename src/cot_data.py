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
    usable = ((raw["open_interest"] > 0)
              & raw.abs().lt(float("inf")).all(axis=1))
    if not usable.all():
        logger.warning("COT: rejected %d reports with invalid figures", int((~usable).sum()))
    return out[usable]


def _late_releases() -> dict[pd.Timestamp, pd.Timestamp]:
    """Report date to publication date, for reports the CFTC published late."""
    table = {
        # Shutdown, October 2013 (release 6745-13): no per-report dates, so all
        # count as public when the normal schedule resumed.
        **{d: "2013-11-08" for d in (
            "2013-10-01", "2013-10-08", "2013-10-15", "2013-10-22", "2013-10-29")},
        # Shutdown, 2018-19 (release 7864-19): 1 February, then Tuesdays and
        # Fridays until current.
        "2018-12-24": "2019-02-01", "2018-12-31": "2019-02-05",
        "2019-01-08": "2019-02-08", "2019-01-15": "2019-02-12",
        "2019-01-22": "2019-02-15", "2019-01-29": "2019-02-19",
        "2019-02-05": "2019-02-22", "2019-02-12": "2019-02-26",
        "2019-02-19": "2019-03-01", "2019-02-26": "2019-03-05",
        # ION cyber incident, 2023 (CFTC special announcements).
        "2023-01-31": "2023-02-24", "2023-02-07": "2023-03-03",
        "2023-02-14": "2023-03-08", "2023-02-21": "2023-03-10",
        "2023-02-28": "2023-03-14", "2023-03-07": "2023-03-16",
        "2023-03-14": "2023-03-21",
        # National day of mourning, January 2025.
        "2025-01-07": "2025-01-13",
        # Shutdown, 2025 (CFTC revised schedule of 9 December).
        "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21",
        "2025-10-14": "2025-11-25", "2025-10-21": "2025-12-02",
        "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09",
        "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12",
        "2025-11-25": "2025-12-15", "2025-12-02": "2025-12-17",
        "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
        "2025-12-23": "2025-12-29",
    }
    return {pd.Timestamp(k): pd.Timestamp(v) for k, v in table.items()}


LATE_RELEASES = _late_releases()


def release_dates(report_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The day each report is taken to have become public.

    Friday, or a day later in a holiday week, except the reports the CFTC
    announced as late (``LATE_RELEASES``).  A future delay is not known until it
    is added there.
    """
    holidays = USFederalHolidayCalendar().holidays(
        report_dates.min() - pd.Timedelta(days=7), report_dates.max() + pd.Timedelta(days=7))
    released = []
    for report in report_dates:
        friday = report + pd.Timedelta(days=(4 - report.weekday()) % 7)
        monday = friday - pd.Timedelta(days=4)
        if ((holidays >= monday) & (holidays <= friday)).any():
            friday += pd.offsets.BDay(1)
        released.append(LATE_RELEASES.get(report, friday))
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
    usable = usable.sort_index(kind="stable")
    usable = usable[~usable.index.duplicated(keep="last")]
    return usable.reindex(daily_index, method="ffill")
