"""The copper data feed: rows reach the present and hold only what was known.

Intent (the repair task): "Monthly and daily rows reach the present and contain
only real data known on each date", done when "a test cuts the data at a date and
finds the last feature row unchanged, tests cover an ended, an empty and a failed
source, and monthly rows reach the latest full month".

tests/data holds recorded observations: Yahoo prices (2015-09 to 2020-12,
copper already in $/t), FRED series including the China manufacturing index that
ended in December 2018, CFTC reports for contract 085692, and EIA API v2 rows.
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
from src.cointegration import compute_ect
from src.config import load_config
from src.feature_engineering import build_features, split_features_targets
from src.regime_detection import RegimeDetector

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
YAHOO = pd.read_csv(DATA / "yahoo_2015_2020.csv", index_col="date", parse_dates=True)
FRED = pd.read_csv(DATA / "fred_2015_2020.csv", index_col="date", parse_dates=True)
COT_ROWS = json.loads((DATA / "cftc_085692_2015_2020.json").read_text())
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
    window = 36 if f["horizon_unit"] == "m" else 252
    anchors = ["gold", "aluminium", "oil_wti", "dxy", "usd_cny"]
    df = df.assign(**{f"ect_{a}": compute_ect(df["copper_price"], df[a], window=window)
                      for a in anchors})
    feats = build_features(
        df, lags=f["lags"], horizons=f["horizons"], return_lags=f["return_lags"],
        vol_windows=f["vol_windows"], ma_window=f["ma_window"],
        annualisation_factor=f["annualisation_factor"], yoy_periods=f["yoy_periods"],
        include_intraday=f["include_intraday"], horizon_unit=f["horizon_unit"])
    feats = feats.join(df[[f"ect_{a}" for a in anchors]])
    return feats[[c for c in feats.columns
                  if not c.startswith("target_") and c != "copper_price"]]


MONTHLY = "config_monthly.example.yaml"
WEEKLY = "config_weekly.example.yaml"


def test_monthly_rows_reach_the_latest_full_month_with_an_ended_and_an_empty_input(sources, caplog):
    with caplog.at_level(logging.INFO):
        df = load("M")

    assert df.index[-1] == pd.Timestamp("2020-12-31")
    assert len(df) == 64  # September 2015 to December 2020
    assert "china_mfg_prod" not in df and "lumber" not in df
    assert "leaving out china_mfg_prod (ended: last observation 2018-12-01)" in caplog.text
    assert "leaving out lumber (no observations)" in caplog.text
    assert "load_data: indpro: 65 rows, last 2021-01-01" in caplog.text
    assert "load_data: china_mfg_prod: 40 rows, last 2018-12-01" in caplog.text
    X = features(df, MONTHLY).dropna()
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


def test_a_monthly_figure_appears_only_after_its_release(sources):
    daily = load("B")
    monthly = load("M")

    # INDPRO, December 2018: 102.9434.  January 2019: 102.342, published
    # mid-February, 15 business days after the month ends.
    assert daily.loc["2019-02-20", "indpro"] == 102.9434
    assert daily.loc["2019-02-21", "indpro"] == 102.342
    assert monthly.loc["2019-01-31", "indpro"] == 102.9434
    assert monthly.loc["2019-02-28", "indpro"] == 102.342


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
        return df.loc[last_row], X.loc[last_row]

    raw_cut, features_cut = row(cut)
    raw_full, features_full = row("2021-01-01")

    assert features_cut["regime"] >= 0
    pd.testing.assert_series_equal(raw_cut, raw_full[raw_cut.index])
    pd.testing.assert_series_equal(features_cut, features_full[features_cut.index])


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
