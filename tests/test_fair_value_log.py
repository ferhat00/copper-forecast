"""The experimental 3-month fair-value forecast and its dated log.

Intent (the request these guard): "Add a dated live log of the experimental
3-month fair-value forecast from the frozen specification, marked as having
failed its test, so later outcomes can be compared with naive."

tests/data/yahoo_fair_value_2000_2026.csv holds recorded Yahoo closes, August
2000 to December 2026: HG=F (already in $/t), GC=F, CL=F, DX-Y.NYB, USDCNY=X.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fair_value import (compare_with_naive, fair_value_forecasts, model_inputs,
                            read_log, update_log)

CLOSES = pd.read_csv(Path(__file__).parent / "data" / "yahoo_fair_value_2000_2026.csv",
                     index_col="date", parse_dates=True)


def _inputs(as_of: str) -> pd.DataFrame:
    return model_inputs(CLOSES, pd.Timestamp(as_of))


def test_matches_the_figures_of_the_study_that_froze_the_specification():
    # The study's own script, on the same COMEX series: 742 weekly forecasts
    # from 5 January 2012 to 1 October 2026, 10.63% less squared error than
    # naive scaled toward it and 3.46% more without scaling.
    scored = fair_value_forecasts(_inputs("2026-12-31")).loc["2012-01-01":].dropna()

    assert len(scored) == 742
    assert scored.index[[0, -1]].tolist() == [pd.Timestamp("2012-01-05"),
                                              pd.Timestamp("2026-10-01")]
    naive = np.mean(scored["outcome"] ** 2)
    assert 1 - np.mean((scored["outcome"] - scored["forecast"]) ** 2) / naive == \
        pytest.approx(0.1063, abs=5e-5)
    assert 1 - np.mean((scored["outcome"] - scored["raw"]) ** 2) / naive == \
        pytest.approx(-0.0346, abs=5e-5)


def test_a_forecast_does_not_change_when_later_prices_arrive():
    then = fair_value_forecasts(_inputs("2020-06-30"))
    now = fair_value_forecasts(_inputs("2026-12-31"))

    # Every row of the earlier run but its last is also a sampled row later on.
    columns = ["raw", "scale", "forecast"]
    shared = then.index[:-1]
    pd.testing.assert_frame_equal(then.loc[shared, columns], now.loc[shared, columns])


def test_log_dates_each_forecast_and_settles_it_63_sessions_later(tmp_path):
    path = tmp_path / "log.csv"
    first = update_log(read_log(path), _inputs("2026-03-31"), "2026-04-01")
    first.to_csv(path, index=False, lineterminator="\n")
    logged = path.read_text().splitlines()[1]

    early = update_log(read_log(path), _inputs("2026-06-30"), "2026-07-01")
    assert early["outcome_usd_t"].tolist() == ["", ""]
    assert compare_with_naive(early) == {"settled": 0, "skill": None}

    # 1 July 2026 is the 63rd copper session after 31 March.
    later = update_log(read_log(path), _inputs("2026-07-01"), "2026-07-02")
    later.to_csv(path, index=False, lineterminator="\n")

    entry = later.iloc[0]
    assert entry["status"] == "experimental: failed its test"
    assert (entry["as_of"], entry["logged_on"]) == ("2026-03-31", "2026-04-01")
    assert (entry["naive_usd_t"], entry["settled_on"], entry["outcome_usd_t"]) == \
        ("12318.31", "2026-07-01", "13499.99")
    assert path.read_text().splitlines()[1] == logged.removesuffix(",,") + \
        ",2026-07-01,13499.99"
    # ln(13499.99 / 12318.31) = 0.09160 against a forecast of 0.002437.
    result = compare_with_naive(later)
    assert result["settled"] == 1
    assert result["skill"] == pytest.approx(0.0525, abs=5e-5)


def test_a_session_is_logged_once(tmp_path):
    log = update_log(read_log(tmp_path / "log.csv"), _inputs("2026-03-31"), "2026-04-01")

    again = update_log(log, _inputs("2026-03-31"), "2026-04-02")

    pd.testing.assert_frame_equal(again, log)


@pytest.mark.parametrize("break_input, message", [
    (lambda m: m.assign(usd_cny=m["usd_cny"].loc[:"2026-03-13"]), "usd_cny has no close"),
    (lambda m: m.loc["2001-01-01":], "does not start on 2000-08-30"),
    (lambda m: m.loc[:"2026-03-30"], "copper ends 2026-03-30"),
])
def test_no_forecast_from_an_old_or_cut_off_input(break_input, message):
    with pytest.raises(ValueError, match=message):
        model_inputs(break_input(CLOSES), pd.Timestamp("2026-03-31"))
