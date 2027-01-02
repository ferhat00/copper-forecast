"""
tests/test_cot_data.py
======================
Copper positioning from the CFTC.

Intent (the repair task): read contract 085692, not gold's 088691, use each
Tuesday count only once it was public, and never replace a failed source with
made-up series.  The rows in tests/data are the CFTC's own reports for 085692,
2015-09 to 2020-12, with the ``:created_at`` its API gives them: it loaded this
history in bulk on 13 September 2022, so that time is not a release date.  The 2023 file (January to mid April)
holds reports stamped as each was published, including those delayed that
February and March.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.cot_data import align_cot_to_daily, fetch_cot_data, parse_cot_rows

DATA = Path(__file__).resolve().parent / "data"
ROWS = json.loads((DATA / "cftc_085692_2015_2020.json").read_text())
ROWS_2023 = json.loads((DATA / "cftc_085692_2023.json").read_text())


def test_the_request_is_one_the_api_accepts(monkeypatch):
    def get(url, params, timeout):
        fields = [field.strip() for field in params["$select"].split(",")]
        # The live API answers 400, "Star selections must come at the start of
        # the select-list", when a star follows a named field.
        assert fields[0] == "*"
        # A star leaves out the publication time, and a report without one is dropped.
        assert ":created_at" in fields
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: ROWS_2023)

    monkeypatch.setattr("src.cot_data.requests.get", get)

    cot = fetch_cot_data("2023-01-01", "2023-04-30")

    assert (cot.index[0], cot.index[-1]) == (pd.Timestamp("2023-01-03"), pd.Timestamp("2023-04-11"))
    assert cot.loc["2023-01-03", "noncommercial_net"] == -4566


def test_net_positions_from_the_reports():
    cot = parse_cot_rows(ROWS_2023)
    row = next(r for r in ROWS_2023 if r["report_date_as_yyyy_mm_dd"].startswith("2023-01-03"))
    net = int(row["noncomm_positions_long_all"]) - int(row["noncomm_positions_short_all"])

    assert net == -4566
    assert cot.loc["2023-01-03", "noncommercial_net"] == net
    assert cot.loc["2023-01-03", "spec_ratio"] == net / int(row["open_interest_all"])


def test_a_report_with_no_release_time_is_left_out_alone():
    untimed = {k: v for k, v in ROWS_2023[1].items() if k != ":created_at"}
    # ROWS[-1] carries the bulk load's time.
    cot = parse_cot_rows([ROWS[-1], ROWS_2023[0], untimed, ROWS_2023[2]])

    assert list(cot.index) == [pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-17")]


def test_a_delayed_report_waits_for_its_publication():
    net = align_cot_to_daily(
        parse_cot_rows(ROWS_2023), pd.bdate_range("2023-01-30", "2023-03-03"))["noncommercial_net"]

    # The 31 January count was published on Friday 24 February, not 3 February.
    assert net["2023-02-06"] == 20902  # still the 24 January count
    assert net["2023-02-24"] == 20902
    assert net["2023-02-27"] == 18435


def test_a_report_with_no_open_interest_is_rejected():
    broken = {**ROWS_2023[0], "open_interest_all": "0"}
    assert list(parse_cot_rows([broken, ROWS_2023[1]]).index) == [pd.Timestamp("2023-01-10")]


def test_no_reports_means_no_columns():
    assert parse_cot_rows([]).empty
