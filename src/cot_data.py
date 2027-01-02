"""
cot_data.py
===========
CFTC Commitments of Traders (COT) positioning for COMEX copper.

The report counts positions as of a date before its publication.  A report is
used from the business day after the publication time the CFTC's public
reporting API records for it (legacy report, futures and options combined; no
key is needed).  Reports loaded into that platform in bulk carry the load time,
not their release, so they are left out, as is any report with no time.  History
therefore starts in September 2022.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
import requests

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
        ``spec_ratio`` and ``published`` (New York date), indexed by report date.
        Empty when the request fails.
    """
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")
    query = {
        "$select": "*, :created_at",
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


# The day the CFTC loaded its earlier reports into the API, all at once.
_BULK_LOAD = pd.Timestamp("2022-09-13")


def parse_cot_rows(rows: list[dict]) -> pd.DataFrame:
    """Turn the API's report rows into net positions."""
    if not rows:
        return pd.DataFrame()
    index = pd.DatetimeIndex([row["report_date_as_yyyy_mm_dd"][:10] for row in rows])
    published = pd.to_datetime([row.get(":created_at") for row in rows], utc=True)
    raw = pd.DataFrame(
        {name: [float(row[field]) for row in rows] for name, field in _FIELDS.items()},
        index=index,
    )
    out = pd.DataFrame({
        "commercial_net": raw["comm_long"] - raw["comm_short"],
        "noncommercial_net": raw["noncomm_long"] - raw["noncomm_short"],
        "open_interest": raw["open_interest"],
    })
    out["spec_ratio"] = out["noncommercial_net"] / out["open_interest"]
    out["published"] = published.tz_convert("America/New_York").tz_localize(None).normalize()
    usable = ((raw["open_interest"] > 0)
              & raw.abs().lt(float("inf")).all(axis=1))
    if not usable.all():
        logger.warning("COT: rejected %d reports with invalid figures", int((~usable).sum()))
    usable &= out["published"].notna() & (out["published"] != _BULK_LOAD)
    return out[usable].sort_index()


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
    # Publication comes after copper's settlement, so the next business day.
    usable = cot_df.sort_index()
    usable.index = pd.DatetimeIndex(usable.pop("published")) + pd.offsets.BDay(1)
    usable = usable.sort_index(kind="stable")
    usable = usable[~usable.index.duplicated(keep="last")]
    return usable.reindex(daily_index, method="ffill")
