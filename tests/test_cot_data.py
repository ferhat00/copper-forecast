"""
tests/test_cot_data.py
======================
Copper positioning from the CFTC.

Intent (the repair task): read contract 085692, not gold's 088691, use each
Tuesday count only once it was public, and never replace a failed source with
made-up series.  The rows in tests/data are the CFTC's own reports for 085692,
2015-09 to 2020-12, with the ``:created_at`` its API gives them: it loaded this
history in bulk on 13 September 2022.  The 2023 file (January to mid April)
holds reports stamped as each was published, including those delayed that
February and March.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.cot_data import align_cot_to_daily, parse_cot_rows

DATA = Path(__file__).resolve().parent / "data"
ROWS = json.loads((DATA / "cftc_085692_2015_2020.json").read_text())
ROWS_2023 = json.loads((DATA / "cftc_085692_2023.json").read_text())


def test_net_positions_from_the_reports():
    cot = parse_cot_rows(ROWS)
    row = next(r for r in ROWS if r["report_date_as_yyyy_mm_dd"].startswith("2019-06-18"))
    net = int(row["noncomm_positions_long_all"]) - int(row["noncomm_positions_short_all"])

    assert net == -24097
    assert cot.loc["2019-06-18", "noncommercial_net"] == net
    assert cot.loc["2019-06-18", "spec_ratio"] == net / int(row["open_interest_all"])


def test_a_report_is_used_only_after_its_recorded_publication():
    aligned = align_cot_to_daily(parse_cot_rows(ROWS), pd.bdate_range("2022-09-12", "2022-09-16"))
    net = aligned["noncommercial_net"]
    latest = int(ROWS[-1]["noncomm_positions_long_all"]) - int(ROWS[-1]["noncomm_positions_short_all"])

    # Nothing was published by Tuesday the 13th's settlement, whatever the
    # reports' own dates say.
    assert net[:"2022-09-13"].isna().all()
    assert list(net["2022-09-14":]) == [latest] * 3


def test_a_delayed_report_waits_for_its_publication():
    net = align_cot_to_daily(
        parse_cot_rows(ROWS_2023), pd.bdate_range("2023-01-30", "2023-03-03"))["noncommercial_net"]

    # The 31 January count was published on Friday 24 February, not 3 February.
    assert net["2023-02-06"] == 20902  # still the 24 January count
    assert net["2023-02-24"] == 20902
    assert net["2023-02-27"] == 18435


def test_a_report_with_no_open_interest_is_rejected():
    broken = {**ROWS[0], "open_interest_all": "0"}
    assert list(parse_cot_rows([broken, ROWS[1]]).index) == [
        pd.Timestamp(ROWS[1]["report_date_as_yyyy_mm_dd"][:10])]


def test_no_reports_means_no_columns():
    assert parse_cot_rows([]).empty
