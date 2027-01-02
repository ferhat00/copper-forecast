"""The copper data feed: rows reach the present and hold only what was known.

Intent (the repair task): "Monthly and daily rows reach the present and contain
only real data known on each date", done when "a test cuts the data at a date and
finds the last feature row unchanged, tests cover an ended, an empty and a failed
source, and monthly rows reach the latest full month".

tests/data holds recorded observations: Yahoo prices (2015-09 to 2020-12,
copper already in $/t), FRED series including the China manufacturing index that
ended in December 2018, INDPRO's ALFRED vintages, CFTC reports for contract
085692, and EIA API v2 rows.
``lumber`` is Yahoo's LBS=F, which returns nothing.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cot_data, data_ingestion
from src.cointegration import add_cointegration_features
from src.config import load_config
from src.feature_engineering import build_features, split_features_targets
from src.regime_detection import RegimeDetector

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
YAHOO = pd.read_csv(DATA / "yahoo_2015_2020.csv", index_col="date", parse_dates=True)
FRED = pd.read_csv(DATA / "fred_2015_2020.csv", index_col="date", parse_dates=True)
COT_ROWS = json.loads((DATA / "cftc_085692_2015_2020.json").read_text())
VINTAGES = pd.read_csv(DATA / "alfred_indpro_2015_2020.csv",
                       parse_dates=["realtime_start", "date"])
FRED_IDS = {**data_ingestion.FRED_SERIES, "china_mfg_prod": "MANMM101CNM657S"}


class _Reply:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.fixture
def sources(monkeypatch):
    """Serve the recorded observations where the network would be."""
    fredapi = pytest.importorskip("fredapi")

    def yahoo(tickers=None, start="2010-01-01", end=None):
        return YAHOO.loc[(YAHOO.index >= start) & (YAHOO.index < (end or "2100"))].copy()

    def fred(self, series_id, observation_start=None, observation_end=None):
        column = next(c for c, sid in FRED_IDS.items() if sid == series_id)
        return FRED[column].dropna().loc[observation_start:observation_end].copy()

    def cftc(url, params, timeout):
        first, last = re.findall(r"'([\d-]+)'", params["$where"])
        assert params["cftc_contract_market_code"] == "085692"  # copper; 088691 is gold
        return _Reply([r for r in COT_ROWS
                       if first <= r["report_date_as_yyyy_mm_dd"][:10] <= last])

    def alfred(self, series_id, realtime_start=None, realtime_end=None):
        assert series_id == "INDPRO"
        return VINTAGES[VINTAGES.realtime_start <= realtime_end].copy()

    monkeypatch.setattr(fredapi.Fred, "get_series_all_releases", alfred)
    monkeypatch.setattr(data_ingestion, "fetch_yfinance", yahoo)
    monkeypatch.setattr(data_ingestion, "FRED_SERIES", FRED_IDS)
    monkeypatch.setattr(fredapi.Fred, "get_series", fred)
    monkeypatch.setattr(cot_data.requests, "get", cftc)
    return monkeypatch


def load(freq, end="2021-01-01", **kwargs):
    kwargs.setdefault("min_rows", 24)
    return data_ingestion.load_data(
        start="2015-09-01", end=end, freq=freq, fred_api_key="0" * 32, **kwargs)


def features(df, template):
    """The notebooks' chain, with the settings of one config template."""
    f = load_config(ROOT / template)["features"]
    df, _ = add_cointegration_features(df)
    feats = build_features(
        df, lags=f["lags"], horizons=f["horizons"], return_lags=f["return_lags"],
        vol_windows=f["vol_windows"], ma_window=f["ma_window"],
        annualisation_factor=f["annualisation_factor"], yoy_periods=f["yoy_periods"],
        include_intraday=f["include_intraday"], horizon_unit=f["horizon_unit"])
    # build_features keeps its own columns; the notebooks carry the terms over.
    return feats.join(df[[c for c in df.columns if c.startswith("ect_")]])


def known_only(row):
    """A feature row without the targets, which are the future by definition."""
    return row[[c for c in row.index if not c.startswith("target_")]]


MONTHLY = "config_monthly.example.yaml"
WEEKLY = "config_weekly.example.yaml"


def test_monthly_rows_reach_the_latest_full_month_with_an_ended_and_an_empty_input(sources, caplog):
    with caplog.at_level(logging.INFO):
        df = load("M")

    assert df.index[-1] == pd.Timestamp("2020-12-31")
    assert len(df) == 64  # September 2015 to December 2020
    assert "china_mfg_prod" not in df and "lumber" not in df
    assert "leaving out china_mfg_prod (ended: last release 2018-12-01)" in caplog.text
    assert "leaving out lumber (no observations)" in caplog.text
    assert "load_data: indpro: 73 rows, last 2020-12-16" in caplog.text
    assert "load_data: china_mfg_prod: 40 rows, last 2018-12-01" in caplog.text
    X = features(df, MONTHLY)
    X = X[[c for c in X.columns if not c.startswith("target_")]].dropna()
    assert X.index[-1] == pd.Timestamp("2020-12-31")
    # Names the loader gives now reach the features.
    assert {"oil_copper_ratio", "usd_cny_level", "infl_be_level"} <= set(X.columns)


def test_a_month_still_running_is_not_a_row(sources):
    assert load("M", end="2020-12-15").index[-1] == pd.Timestamp("2020-11-30")


def test_an_input_that_starts_late_is_left_out_not_the_rows_before_it(sources, caplog):
    served = data_ingestion.fetch_yfinance

    def late_aluminium(**kwargs):
        frame = served(**kwargs)
        frame.loc[:"2018-12-31", "aluminium"] = np.nan
        return frame

    sources.setattr(data_ingestion, "fetch_yfinance", late_aluminium)
    df = load("B")

    assert "aluminium" not in df
    assert df.index[0] == YAHOO["copper_price"].dropna().index[0]
    assert "leaving out aluminium (too short: starts 2019-01-02" in caplog.text


def test_an_input_with_a_long_hole_is_left_out_though_it_is_current(sources, caplog):
    served = data_ingestion.fetch_yfinance

    def holed_aluminium(**kwargs):
        frame = served(**kwargs)
        frame.loc["2016-03-01":"2019-12-31", "aluminium"] = np.nan
        return frame

    sources.setattr(data_ingestion, "fetch_yfinance", holed_aluminium)

    assert "aluminium" not in load("B")
    assert "leaving out aluminium (too short: starts 2015-09-01, covering" in caplog.text


def test_failed_sources_add_nothing(monkeypatch, caplog):
    pytest.importorskip("fredapi")
    served = YAHOO.loc[YAHOO.index < "2021-01-01"]
    monkeypatch.setattr(data_ingestion, "fetch_yfinance", lambda **_: served.copy())
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    # Nothing listens here, so the FRED and CFTC requests fail for real.
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")

    df = load("B")

    assert sorted(df.columns) == sorted(["copper_price", "gold", "aluminium", "oil_wti", "dxy",
                                "usd_cny", "sp500", "vix"])
    assert df.index[-1] == pd.Timestamp("2020-12-31")
    assert "FRED: could not fetch INDPRO" in caplog.text
    assert "COT: CFTC fetch failed" in caplog.text


def test_it_stops_on_a_stale_copper_price_or_too_few_rows(sources):
    with pytest.raises(ValueError, match="copper price ends 2020-12-31"):
        load("B", end="2021-03-01")
    with pytest.raises(ValueError, match="64 rows, fewer than the minimum of 65"):
        load("M", min_rows=65)


@pytest.mark.parametrize("freq", ["B", "M"])
def test_with_no_end_date_the_session_just_closed_is_requested(sources, freq):
    evening = pd.Timestamp("2020-12-31 18:30", tz="America/New_York")
    closed = data_ingestion._latest_closed_date
    sources.setattr(data_ingestion, "_latest_closed_date", lambda now=None: closed(evening))
    served = data_ingestion.fetch_yfinance

    def yahoo(start, end=None, tickers=None):
        # Yahoo's end is exclusive, and an omitted one is that day's date.
        return served(start=start, end=end or "2020-12-31")

    sources.setattr(data_ingestion, "fetch_yfinance", yahoo)

    assert load(freq, end=None).index[-1] == pd.Timestamp("2020-12-31")

    # A source that has not yet got that session still stops the load.
    sources.setattr(data_ingestion, "fetch_yfinance",
                    lambda start, end=None, tickers=None: served(start=start, end="2020-12-31"))
    with pytest.raises(ValueError, match="before the last completed session 2020-12-31"):
        load(freq, end=None)


def test_industrial_production_moves_on_its_release_day(sources):
    daily = load("B")["indpro"]
    vintage = VINTAGES[VINTAGES.realtime_start <= "2019-02-15"].groupby("date")["value"].last()

    # The Federal Reserve published January 2019 on Friday 15 February: the
    # 0.6 % fall it reported (against December in that same vintage) is on the
    # next trading day, not before.
    step = vintage["2019-01-01"] / vintage["2018-12-01"]
    assert step < 0.999
    assert daily["2019-02-19"] / daily["2019-02-15"] == pytest.approx(step, rel=1e-12)


def test_a_re_based_index_is_not_a_fall_in_output():
    # ALFRED: April 2021 as published on 14 May (2012 = 100) and on 28 May (2017 = 100).
    releases = pd.DataFrame(
        [("2021-05-14", "2021-03-01", 105.6005), ("2021-05-14", "2021-04-01", 106.3251),
         ("2021-05-28", "2021-03-01", 99.5614), ("2021-05-28", "2021-04-01", 99.6397),
         ("2021-06-15", "2021-05-01", 99.9202)],
        columns=["realtime_start", "date", "value"])
    releases[["realtime_start", "date"]] = releases[["realtime_start", "date"]].apply(pd.to_datetime)

    known = data_ingestion._as_known(releases)

    assert known["2021-05-17"] == 106.3251
    assert known["2021-05-31"] == pytest.approx(105.6005 * 99.6397 / 99.5614)
    assert known["2021-06-16"] == pytest.approx(known["2021-05-31"] * 99.9202 / 99.6397)


def test_a_report_the_cftc_published_late_waits_for_its_publication(sources):
    net = load("B")["noncommercial_net"]
    rows = {r["report_date_as_yyyy_mm_dd"][:10]:
            int(r["noncomm_positions_long_all"]) - int(r["noncomm_positions_short_all"])
            for r in COT_ROWS}

    # 24 December 2018 was published on 1 February 2019, after the shutdown.
    assert net["2018-12-31"] == rows["2018-12-18"]
    assert net["2019-02-01"] == rows["2018-12-18"]
    assert net["2019-02-04"] == rows["2018-12-24"]


def test_a_missing_final_session_stops_the_load(sources):
    served = data_ingestion.fetch_yfinance
    sources.setattr(data_ingestion, "fetch_yfinance", lambda **kw: served(**kw).iloc[:-1])

    with pytest.raises(ValueError, match="before the last completed session 2020-12-31"):
        load("B")


@pytest.mark.parametrize("now, session", [
    ("2026-12-31 17:00", "2026-12-30"),  # still trading
    ("2026-12-31 19:00", "2026-12-31"),
    ("2027-01-01 19:00", "2026-12-31"),  # New Year's Day
    ("2027-01-03 12:00", "2026-12-31"),  # Sunday
])
def test_the_session_expected_as_of_now(now, session):
    at = pd.Timestamp(now, tz="America/New_York")
    assert data_ingestion.expected_session(now=at) == pd.Timestamp(session)


def test_bad_prints_are_rejected_not_computed_with(sources, caplog):
    served = data_ingestion.fetch_yfinance

    def with_bad(**kwargs):
        frame = served(**kwargs)
        frame.loc["2019-06-25", "gold"] = 0.0
        frame.loc["2019-06-26", "dxy"] = np.inf
        frame.loc["2019-06-27", "copper_price"] = 0.0
        return frame

    sources.setattr(data_ingestion, "fetch_yfinance", with_bad)
    df = load("B")

    # Bridged from the day before, as any short market gap is.
    assert df.loc["2019-06-25", "gold"] == YAHOO.loc["2019-06-24", "gold"]
    assert df.loc["2019-06-26", "dxy"] == YAHOO.loc["2019-06-25", "dxy"]
    assert pd.Timestamp("2019-06-27") not in df.index
    assert "load_data: gold: rejected 1 invalid values" in caplog.text


def test_an_empty_positioning_reply_is_reported(sources, caplog):
    sources.setattr(cot_data.requests, "get", lambda url, params, timeout: _Reply([]))

    assert "noncommercial_net" not in load("B")
    assert "leaving out positioning (no observations)" in caplog.text


def test_a_value_is_not_carried_through_a_long_hole(sources):
    import fredapi

    served = fredapi.Fred.get_series

    def with_hole(self, series_id, **kwargs):
        series = served(self, series_id, **kwargs)
        if series_id == "DFII10":
            series = series.drop(series.loc["2019-03-01":"2019-05-31"].index)
        return series

    sources.setattr(fredapi.Fred, "get_series", with_hole)
    yields = load("B")["real_yield_10y"]

    assert yields["2019-03-08"] == FRED["real_yield_10y"]["2019-02-28"]
    assert np.isnan(yields["2019-04-15"])


def test_a_release_after_the_last_row_does_not_keep_an_ended_input(sources, caplog):
    import fredapi

    served = fredapi.Fred.get_series

    def resuming(self, series_id, **kwargs):
        series = served(self, series_id, **kwargs)
        if series_id == "DFII10":
            series = series.drop(series.loc["2019-03-01":"2019-05-31"].index)
        return series

    sources.setattr(fredapi.Fred, "get_series", resuming)
    # 3 June's yield is published on 4 June, after the last row of this run.
    df = load("B", end="2019-06-04")

    assert "real_yield_10y" not in df
    assert "leaving out real_yield_10y (ended: last release 2019-03-01)" in caplog.text


def test_every_anchor_gets_its_error_correction_term_whatever_the_test_says(sources):
    df, results = add_cointegration_features(load("B"))

    assert not all(r["is_cointegrated"] for r in results.values())
    assert {"ect_gold", "ect_aluminium", "ect_oil", "ect_dxy", "ect_cny"} <= set(df.columns)


@pytest.mark.parametrize("notebook", [
    "copper_forecast_kaggle.ipynb", "copper_forecast_kaggle_monthly.ipynb",
    "copper_forecast_monthly.ipynb", "copper_forecast_kaggle_weekly.ipynb",
])
def test_a_notebook_ignores_an_old_cache_and_follows_the_basis_switch(
        notebook, tmp_path, monkeypatch):
    import hashlib
    import os
    import pickle

    cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    cell = next("".join(c["source"]) for c in cells if "_cache_inputs = (" in "".join(c["source"]))
    code = cell.split("\n# Phase-4 alt-data")[0].split("\nprint(f'Dataset shape")[0]
    code = code.replace('"/kaggle/working/', 'f"{OUT}/').replace('f"/kaggle/working/', 'f"{OUT}/')
    code = code.replace('ff"{OUT}/', 'f"{OUT}/')
    cfg = dict(start_date="2010-01-01", end_date=None, freq="M", include_cot=False,
               cache_dir=str(tmp_path), include_lme_inventory=False,
               include_shfe_inventory=False, include_chile_supply=False,
               fred_api_key=None, eia_api_key=None, alpha_vantage_api_key=None,
               bcch_api_key=None)
    asked = []
    space = {"CFG": cfg, "YCFG": load_config(ROOT / MONTHLY), "os": os, "OUT": tmp_path.as_posix(),
             "load_data": lambda **kwargs: asked.append(kwargs) or YAHOO.tail(3)}

    # The key an earlier loader used for these settings.
    inputs = next(code.split("_cache_inputs = ")[1].split("\n)\n")[0] + "\n)" for _ in [0])
    old_key = hashlib.md5(eval(inputs, space).encode()).hexdigest()[:8]
    for kind in ("monthly", "weekly"):
        (tmp_path / f"data_cache_{kind}_{old_key}.pkl").write_bytes(pickle.dumps("old"))

    exec(code, space)

    assert len(asked) == 1
    assert not asked[0].get("include_lme_basis", False)

    # A cache the current loader wrote is reused until the loader changes.
    exec(code, space)
    assert len(asked) == 1
    monkeypatch.setattr(data_ingestion, "LOADER_VERSION", "the next one")
    exec(code, space)
    assert len(asked) == 2


def test_a_daily_yield_is_known_the_next_day(sources):
    yields = FRED["real_yield_10y"]
    assert load("B").loc["2019-06-25", "real_yield_10y"] == yields["2019-06-24"]
    assert yields["2019-06-24"] != yields["2019-06-25"]


def test_daily_rows_carry_copper_positioning_once_released(sources):
    net = load("B")["noncommercial_net"]
    # Copper's 25 June 2019 count, public on Friday 28 June.
    assert net["2019-06-28"] == -24097
    assert net["2019-07-01"] == -25033


@pytest.mark.parametrize("freq, template, cut, last_row", [
    ("M", MONTHLY, "2020-07-01", "2020-06-30"),
    ("B", WEEKLY, "2019-07-01", "2019-06-28"),
])
def test_cutting_the_data_leaves_the_last_feature_row_unchanged(
        sources, freq, template, cut, last_row):
    pytest.importorskip("hmmlearn")

    def row(end):
        df = load(freq, end=end)
        X = features(df, template)
        detector = RegimeDetector(n_regimes=2).fit(X)
        X = detector.add_regime_features(X)
        return df.loc[last_row], known_only(X.loc[last_row])

    raw_cut, features_cut = row(cut)
    raw_full, features_full = row("2021-01-01")

    assert features_cut["regime"] >= 0
    # Whole rows: a column only one run has is a difference too.
    pd.testing.assert_series_equal(raw_cut.sort_index(), raw_full.sort_index())
    pd.testing.assert_series_equal(features_cut.sort_index(), features_full.sort_index())


@pytest.mark.parametrize("freq, template, cut", [
    ("M", MONTHLY, "2020-07-01"),
    ("B", WEEKLY, "2019-07-01"),
])
def test_regime_labels_do_not_change_when_later_data_arrive(sources, freq, template, cut):
    pytest.importorskip("hmmlearn")

    def labels(end):
        X = features(load(freq, end=end), template)
        return RegimeDetector(n_regimes=2).fit(X).predict(X)

    early = labels(cut).dropna()
    full = labels("2021-01-01").reindex(early.index)

    assert (early >= 0).any()  # monthly column names are read, not rejected
    pd.testing.assert_series_equal(early, full)


def test_a_regime_label_reads_no_later_row(sources):
    pytest.importorskip("hmmlearn")
    # Daily rows: the recorded months are too few for the label ever to switch.
    X = features(load("B"), WEEKLY)
    detector = RegimeDetector(n_regimes=2).fit(X)
    full = detector.predict(X)

    # Days on which decoding the whole sequence at once gives another label.
    for day in ("2018-03-16", "2018-04-30", "2018-06-25", "2018-07-13"):
        assert detector.predict(X.loc[:day]).loc[day] == full.loc[day]


def test_eia_v2_rows_are_read_for_petroleum_and_electricity(monkeypatch):
    replies = json.loads((DATA / "eia_v2_2026.json").read_text())

    def get(url, params, timeout):
        return _Reply(replies[url.removeprefix("https://api.eia.gov/v2/seriesid/")])

    monkeypatch.setattr("requests.get", get)
    df = data_ingestion.fetch_eia(
        series={"eia_crude_stocks": "PET.WTTSTUS1.W",
                "eia_indl_elec_sales": "ELEC.SALES.US-IND.M"},
        start="2026-01-01", end="2026-12-31", api_key="k")

    assert df.loc["2026-12-25", "eia_crude_stocks"] == 1487856
    assert df.loc["2026-10-01", "eia_indl_elec_sales"] == 88392.29108


@pytest.mark.parametrize("template, notebook", [
    (MONTHLY, "copper_forecast_kaggle_monthly.ipynb"),
    (WEEKLY, "copper_forecast_kaggle_weekly.ipynb"),
])
def test_a_config_template_has_what_its_notebook_reads_and_no_key(template, notebook):
    cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    required = set(re.findall(r"YCFG\['(\w+)'\]\['(\w+)'\]", code))
    config = load_config(ROOT / template)

    assert required
    assert [(s, k) for s, k in required if k not in config[s]] == []
    for section in ("fred", "eia", "alpha_vantage", "bcch"):
        assert config[section]["api_key"] is None
