"""
tests/test_cot_data.py
======================
Copper positioning from the CFTC.

Intent (the repair task): read contract 085692, not gold's 088691, use each
Tuesday count only after its Friday release, and never replace a failed source
with made-up series.  The rows in tests/data are the CFTC's own reports for
085692, 2015-09 to 2020-12.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.cot_data import align_cot_to_daily, parse_cot_rows, release_dates

ROWS = json.loads(
    (Path(__file__).resolve().parent / "data" / "cftc_085692_2015_2020.json").read_text())


def test_net_positions_from_the_reports():
    cot = parse_cot_rows(ROWS)
    row = next(r for r in ROWS if r["report_date_as_yyyy_mm_dd"].startswith("2019-06-18"))
    net = int(row["noncomm_positions_long_all"]) - int(row["noncomm_positions_short_all"])

    assert net == -24097
    assert cot.loc["2019-06-18", "noncommercial_net"] == net
    assert cot.loc["2019-06-18", "spec_ratio"] == net / int(row["open_interest_all"])


def test_a_count_is_used_from_the_business_day_after_its_friday_release():
    aligned = align_cot_to_daily(parse_cot_rows(ROWS), pd.bdate_range("2019-06-24", "2019-07-12"))
    net = aligned["noncommercial_net"]

    # The 25 June count is published on Friday 28 June.
    assert net["2019-06-28"] == -24097
    assert net["2019-07-01"] == -25033
    # Independence Day moves the 2 July count's release to Monday 8 July.
    assert net["2019-07-08"] == -25033
    assert net["2019-07-09"] == -28391


def test_release_dates_are_fridays_or_the_monday_after_a_holiday_week():
    released = release_dates(pd.DatetimeIndex(["2019-06-25", "2019-07-02"]))
    assert list(released) == [pd.Timestamp("2019-06-28"), pd.Timestamp("2019-07-08")]


def test_a_report_with_no_open_interest_is_rejected():
    broken = {**ROWS[0], "open_interest_all": "0"}
    assert list(parse_cot_rows([broken, ROWS[1]]).index) == [
        pd.Timestamp(ROWS[1]["report_date_as_yyyy_mm_dd"][:10])]


def test_no_reports_means_no_columns():
    assert parse_cot_rows([]).empty
