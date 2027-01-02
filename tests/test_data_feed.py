"""The copper data feed: rows reach the present and hold only what was known.

Intent (the repair task): "Monthly and daily rows reach the present and contain
only real data known on each date", done when "a test cuts the data at a date and
finds the last feature row unchanged, tests cover an ended, an empty and a failed
source, and monthly rows reach the latest full month".

tests/data holds recorded observations: Yahoo prices (2015-09 to 2020-12,
copper already in $/t), FRED series including the China manufacturing index that
ended in December 2018, INDPRO's ALFRED vintages (observations from 2014;
replayed through fredapi, which is not proof of the keyed API), CFTC reports for contract
085692 with their ``:created_at``, and EIA API v2 rows.
``lumber`` is Yahoo's LBS=F, which returns nothing.
"""
from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest
import yaml

from src import cot_data, data_ingestion
from src.altdata import attach_altdata_features
from src.cointegration import add_cointegration_features
from src.config import load_config
from src.feature_engineering import (build_features, comparison_rows, live_inputs,
                                     naive_forecast, split_features_targets)
from src.regime_detection import RegimeDetector, default_regime_features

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

    def alfred(url):
        """The recorded releases in the XML ALFRED answers with, for fredapi to parse."""
        query = parse_qs(urlsplit(url).query)
        assert query["series_id"] == ["INDPRO"]
        known = VINTAGES[VINTAGES.realtime_start <= query["realtime_end"][0]]
        return io.BytesIO(("<observations>" + "".join(
            f'<observation realtime_start="{r.realtime_start:%Y-%m-%d}" '
            f'date="{r.date:%Y-%m-%d}" value="{r.value}"/>'
            for r in known.itertuples()) + "</observations>").encode())

    monkeypatch.setattr(fredapi.fred, "urlopen", alfred)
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
# Monthly rows held back so that 39 rows up to the cutoff can feed the regime fit.
REGIME_SHORT = 14
WEEKLY = "config_weekly.example.yaml"


def test_monthly_rows_reach_the_latest_full_month_with_an_ended_and_an_empty_input(sources, caplog):
    with caplog.at_level(logging.INFO):
        df = load("M")

    assert df.index[-1] == pd.Timestamp("2020-12-31")
    assert len(df) == 64  # September 2015 to December 2020
    assert "china_mfg_prod" not in df and "lumber" not in df
    assert "leaving out china_mfg_prod (ended: last release 2018-12-01)" in caplog.text
    assert "leaving out lumber (no observations)" in caplog.text
    # 73 recorded releases; the first, 15 May 2015, carries no month a year back.
    assert "load_data: indpro_yoy: 72 rows, last 2020-12-16" in caplog.text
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
    expected = data_ingestion.expected_session
    sources.setattr(data_ingestion, "expected_session",
                    lambda end=None, now=None: expected(end, evening))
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


def test_industrial_production_growth_moves_on_its_release_day(sources):
    growth = load("B")["indpro_yoy"]

    # January 2019 against January 2018, both as the Federal Reserve published
    # them on Friday 15 February 2019 (109.4447 and 105.4371).  The next trading
    # day is Tuesday the 19th; until then the December figure stands.
    assert growth["2019-02-15"] == pytest.approx(109.9487 / 105.7698 - 1, rel=1e-12)
    assert growth["2019-02-19"] == pytest.approx(109.4447 / 105.4371 - 1, rel=1e-12)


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
    # Copper closed at 12:45 Chicago time the day after Thanksgiving.
    ("2020-11-27 15:00", "2020-11-27"),
    # Globex trades briefly on Thanksgiving, which is not a trade date.
    ("2026-11-26 19:00", "2026-11-25"),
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
               holdout_size=12, horizons=[1, 3],
               include_shfe_inventory=False, include_chile_supply=False,
               fred_api_key=None, eia_api_key=None, alpha_vantage_api_key=None,
               bcch_api_key=None)
    def two_frames():
        frozen = YAHOO.tail(3).copy()
        frozen.attrs["training_cutoff"] = frozen.index[0]
        return frozen, YAHOO.tail(2)

    asked = []
    space = {"CFG": cfg, "YCFG": load_config(ROOT / MONTHLY), "os": os, "OUT": tmp_path.as_posix(),
             "load_data": lambda **kwargs: asked.append(kwargs) or two_frames()}

    # The key an earlier loader used for these settings.
    inputs = next(code.split("_cache_inputs = ")[1].split("\n)\n")[0] + "\n)" for _ in [0])
    old_key = hashlib.md5(eval(inputs, space).encode()).hexdigest()[:8]
    for kind in ("monthly", "weekly"):
        (tmp_path / f"data_cache_{kind}_{old_key}.pkl").write_bytes(pickle.dumps("old"))

    exec(code, space)

    assert len(asked) == 1
    assert not asked[0].get("include_lme_basis", False)
    assert asked[0]["holdout_rows"] == 15

    # A cache the current loader wrote is reused until the loader changes.
    exec(code, space)
    assert len(asked) == 1
    assert space["TRAIN_CUTOFF"] == YAHOO.index[-3] and len(space["df_live"]) == 2
    monkeypatch.setattr(data_ingestion, "LOADER_VERSION", "the next one")
    exec(code, space)
    assert len(asked) == 2


def test_the_monthly_review_fixes_its_inputs_at_the_training_cutoff(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "monthly_review", ROOT / "scripts" / "run_monthly_review.py")
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    asked = {}

    def stop_at_the_load(**kwargs):
        asked.update(kwargs)
        raise StopIteration

    monkeypatch.setattr(review, "load_data", stop_at_the_load)
    shutil.copy(ROOT / MONTHLY, tmp_path / "config_monthly.yaml")
    monkeypatch.setattr(review, "REPO", str(tmp_path))

    with pytest.raises(StopIteration):
        review.main()

    # The template's 24-month holdout plus its 12-month longest horizon.
    assert asked["holdout_rows"] == 36


def test_a_daily_yield_is_known_the_next_day(sources):
    yields = FRED["real_yield_10y"]
    assert load("B").loc["2019-06-25", "real_yield_10y"] == yields["2019-06-24"]
    assert yields["2019-06-24"] != yields["2019-06-25"]


def test_rows_older_than_the_cftcs_publication_carry_no_positioning(sources, caplog):
    df = load("B")

    # These 2015-2020 reports carry only the time the CFTC bulk-loaded them.
    assert "noncommercial_net" not in df
    assert "leaving out positioning (no observations)" in caplog.text


def run_cells(notebook, space, *starts):
    """Run the notebook's own cells holding each of these lines, in one namespace."""
    cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for start in starts:
        exec(next(cell for cell in code if start in cell), space)
    return space


def feature_cells(notebook, df_raw, settings, **names):
    space = {"CFG": settings, "df_raw": df_raw, "np": np, "pd": pd,
             "TRAIN_CUTOFF": df_raw.attrs["training_cutoff"],
             "add_cointegration_features": add_cointegration_features,
             "build_features": build_features, "RegimeDetector": RegimeDetector,
             "split_features_targets": split_features_targets,
             "plot_regime_overlay": lambda *_: SimpleNamespace(show=lambda: None), **names}
    return run_cells(notebook, space, "df_aug, coint_results = add_cointegration_features(",
                     "regime_detector = RegimeDetector(", "feats = build_features(",
                     "X, y_ret, y_price = split_features_targets(")


def notebook_inputs(notebook, df_raw, settings):
    """The matrix a notebook's own feature cells give its models."""
    return feature_cells(notebook, df_raw, settings)["X"]


def model_names():
    """What the notebooks' split and forecast cells import."""
    from src.models import (EnsembleModel, LGBMModel, LinearModel, NaiveModel,
                            QuantileForecaster, XGBoostModel)
    from src.models_scaled import recentre_interval
    from src.scenario_analysis import ScenarioEngine
    return dict(NaiveModel=NaiveModel, LinearModel=LinearModel, XGBoostModel=XGBoostModel,
                LGBMModel=LGBMModel, EnsembleModel=EnsembleModel,
                QuantileForecaster=QuantileForecaster, ScenarioEngine=ScenarioEngine,
                HAS_PROPHET=False, comparison_rows=comparison_rows,
                live_inputs=live_inputs, naive_forecast=naive_forecast,
                recentre_interval=recentre_interval,
                plot_forecast_with_ci=lambda *_: SimpleNamespace(
                    show=lambda: None, update_layout=lambda **_: None))


SPLIT = "used = comparison_rows("
LIVE = "live = live_inputs("


def settings_of(notebook):
    if notebook == "copper_forecast.ipynb":
        return dict(all_horizons=[1, 5, 22, 66], forecast_horizon=22, holdout_size=60,
                    lags=[1, 5, 22])
    f = load_config(ROOT / MONTHLY)["features"]
    # The recording is 64 months and the regime fit needs 40 of them, so the
    # notebook's holdout is shortened to fit.
    return dict(f, holdout_size=4, primary_horizon=3)


@pytest.mark.parametrize("notebook, freq, cut, holdout_rows, cutoff, last", [
    # The 127th trading day from the end of June 2019; 22 sessions lack a target.
    ("copper_forecast.ipynb", "B", "2019-07-01", 126, "2018-12-27", "2019-05-29"),
    # Four months before June 2020, which leaves the regime fit its 40 months.
    ("copper_forecast_monthly.ipynb", "M", "2020-07-01", 4, "2020-02-29", "2020-03-31"),
])
def test_cutting_the_data_leaves_a_notebooks_last_input_row_unchanged(
        sources, notebook, freq, cut, holdout_rows, cutoff, last):
    pytest.importorskip("hmmlearn")
    served = data_ingestion.fetch_yfinance

    def aluminium_stops_later(**kwargs):
        frame = served(**kwargs)
        frame.loc["2020-08-01":, "aluminium"] = np.nan
        return frame

    sources.setattr(data_ingestion, "fetch_yfinance", aluminium_stops_later)
    settings = settings_of(notebook)
    early = load(freq, end=cut, holdout_rows=holdout_rows)
    # The same training cutoff, seen from a later run.
    later = len(load(freq).loc[cut:])
    full = load(freq, holdout_rows=holdout_rows + later)
    assert early.attrs["training_cutoff"] == pd.Timestamp(cutoff)
    assert full.attrs["training_cutoff"] == pd.Timestamp(cutoff)

    row = notebook_inputs(notebook, early, settings).iloc[-1]
    assert row.name == pd.Timestamp(last)
    assert row["regime"] >= 0
    # Whole rows: a column only one run has is a difference too.
    pd.testing.assert_series_equal(
        row.sort_index(), notebook_inputs(notebook, full, settings).loc[row.name].sort_index())


def split_settings(notebook):
    """Each notebook's settings, with windows that fit the recording."""
    if notebook == "copper_forecast.ipynb":
        return dict(settings_of(notebook), forecast_horizon=5, ci_alpha=0.5)
    return dict(settings_of(notebook), horizons=[1, 3], ci_alpha=0.5,
                xgb_device="cpu", xgb_tree_method="hist", lgb_device="cpu")


@pytest.mark.parametrize("notebook, freq, holdout_rows", [
    ("copper_forecast.ipynb", "B", 126),
    ("copper_forecast_monthly.ipynb", "M", 7),
])
def test_a_notebook_trains_to_the_cutoff_and_forecasts_from_the_latest_date(
        sources, notebook, freq, holdout_rows):
    pytest.importorskip("hmmlearn")
    settings = split_settings(notebook)
    df_raw, df_live = load(freq, holdout_rows=holdout_rows, return_live=True)
    cutoff = df_raw.attrs["training_cutoff"]

    space = feature_cells(notebook, df_raw, settings, df_live=df_live, **model_names())
    labelled = space["X"]
    run_cells(notebook, space, SPLIT)

    assert space["X_dev"].index.equals(labelled.index[labelled.index <= cutoff])
    # The configured test window, not every row since the cutoff.
    assert space["X_hold"].index.equals(labelled.index[-settings["holdout_size"]:])
    assert space["X_hold"].index[0] > cutoff

    # The interval cells centre their band on the selected model's holdout
    # forecast; naive's, a zero return, is the one the notebooks fall back to.
    naive = {"y_pred": np.zeros(len(space["X_hold"]))}
    space.update(X_dev_pruned=space["X_dev"], X_hold_pruned=space["X_hold"],
                 oos_results={"Naive": naive}, best_oos="Naive", best_oos_name="Naive")
    run_cells(notebook, space, "q_preds_ret = recentre_interval(")
    ranges = space["forecast_df" if freq == "B" else "ci_walk"]
    dated = df_raw["copper_price"].loc[space["X_hold"].index]
    np.testing.assert_allclose(
        ranges["median"], dated * np.exp(space["q_preds_ret"]["median"].values))

    # The monthly cell above ends with its coverage check; the daily one has its own cell.
    if freq == "B":
        run_cells(notebook, space, "# Coverage check:")
    ahead = settings["forecast_horizon" if freq == "B" else "primary_horizon"]
    low, high = (dated * np.exp(space["q_preds_ret"][q].values) for q in ("lower", "upper"))
    at_horizon = df_raw["copper_price"].shift(-ahead).loc[dated.index]
    covered = ((at_horizon >= low) & (at_horizon <= high)).mean()
    # The recording separates the two: scoring the starting price gives another share.
    assert covered != ((dated >= low) & (dated <= high)).mean()
    assert space["inside"] == pytest.approx(covered)

    space.update(USE_PRUNED=False, kept_cols=None, oos_models={"Naive": space["NaiveModel"]()},
                 X_dev_pruned=space["X_dev"], X_pruned_full=space["X"])
    run_cells(notebook, space, LIVE)

    assert space["live"].index[-1] == pd.Timestamp("2020-12-31")
    assert space["live"]["copper_price"].iloc[-1] == df_live["copper_price"].iloc[-1]


@pytest.mark.parametrize("notebook, freq, holdout_rows", [
    ("copper_forecast.ipynb", "B", 126),
    ("copper_forecast_monthly.ipynb", "M", 7),
])
def test_an_input_gone_only_from_the_latest_rows_is_left_out_of_the_final_fit(
        sources, notebook, freq, holdout_rows):
    pytest.importorskip("hmmlearn")
    settings = split_settings(notebook)
    aluminium_stops(sources, "2020-10-01")
    df_raw, df_live = load(freq, holdout_rows=holdout_rows, return_live=True)
    names = model_names()
    space = feature_cells(notebook, df_raw, settings, df_live=df_live, **names)
    run_cells(notebook, space, SPLIT)
    # Ridge refuses a row whose columns are not the ones it was fitted on, which
    # the naive model would accept.
    model = names["LinearModel"]()
    space.update(USE_PRUNED=False, kept_cols=None, oos_models={"Linear": model},
                 best_oos="Linear", best_oos_name="Linear",
                 X_dev_pruned=space["X_dev"], X_pruned_full=space["X"])

    run_cells(notebook, space, LIVE)

    fitted = list(model._pipe.feature_names_in_)
    assert "alu_copper_spread_pct" in space["X"] and "alu_copper_spread_pct" not in fitted
    assert fitted == list(space["live"][[c for c in space["X"] if c in space["live"]]])
    assert space["live"]["copper_price"].iloc[-1] == YAHOO.loc["2020-12-31", "copper_price"]
    assert np.isfinite(space["forecast_price"])


@pytest.mark.parametrize("notebook, freq, holdout_rows, bars_after_cutoff", [
    # Twenty days into the 61 between the daily cutoff and its 60-day test window.
    ("copper_forecast.ipynb", "B", 126, 20),
    # Right after the monthly cutoff, before every month of its window.
    ("copper_forecast_monthly.ipynb", "M", 7, 1),
])
def test_an_input_gone_before_the_test_window_leaves_the_naive_forecast(
        sources, capsys, notebook, freq, holdout_rows, bars_after_cutoff):
    pytest.importorskip("hmmlearn")
    settings = split_settings(notebook)
    healthy = load(freq, holdout_rows=holdout_rows)
    stops = healthy.index[healthy.index.get_loc(healthy.attrs["training_cutoff"])
                          + bars_after_cutoff]
    aluminium_stops(sources, stops.replace(day=1) if freq == "M" else stops)
    df_raw, df_live = load(freq, holdout_rows=holdout_rows, return_live=True)
    space = feature_cells(notebook, df_raw, settings, df_live=df_live, **model_names())

    # Rows between the cutoff and the window survive; none of them is scored.
    with pytest.raises(RuntimeError, match="Comparison unavailable: 0 usable rows"):
        run_cells(notebook, space, SPLIT)

    price = YAHOO.loc["2020-12-31", "copper_price"]
    assert (f"Naive forecast from 2020-12-31, with no out-of-sample comparison to select "
            f"a model: price unchanged at {price:,.0f}") in capsys.readouterr().out


def test_the_regime_is_fitted_only_on_rows_up_to_the_cutoff(sources):
    pytest.importorskip("hmmlearn")
    notebook = "copper_forecast_monthly.ipynb"
    df_raw = load("M", holdout_rows=REGIME_SHORT)
    space = feature_cells(notebook, df_raw, settings_of(notebook))
    feats = space["feats_prelim"]
    wanted = default_regime_features(feats.columns)
    # Two states need 40 rows: one short up to the cutoff, plenty after it.
    assert len(feats[wanted].loc[:df_raw.attrs["training_cutoff"]].dropna()) == 39

    assert space["regime_labels"] is None


def test_a_monthly_forecast_ignores_the_month_still_running(sources):
    served = data_ingestion.fetch_yfinance

    def gold_stops(**kwargs):
        frame = served(**kwargs)
        frame.loc["2020-12-01":, "gold"] = np.nan
        return frame

    sources.setattr(data_ingestion, "fetch_yfinance", gold_stops)

    _, live = load("M", end="2020-12-30", holdout_rows=12, return_live=True)

    assert live.index[-1] == pd.Timestamp("2020-11-30")
    assert live["gold"].iloc[-1] == YAHOO.loc["2020-11-30", "gold"]


def test_a_column_first_filled_after_the_cutoff_does_not_remove_training_rows():
    # Recorded prices; the second column starts after the cutoff.
    prices = YAHOO.loc["2019-01-01":"2019-12-31", "copper_price"].dropna()
    feats = pd.DataFrame({
        "copper_price": prices,
        "level": np.log(prices),
        "late": np.log(prices).where(prices.index > "2019-10-01"),
        "target_ret_5d": np.log(prices.shift(-5) / prices),
        "target_price_5d": prices.shift(-5),
    })

    X, _, _ = split_features_targets(
        feats, horizon=5, coverage_until=pd.Timestamp("2019-09-30"))

    assert list(X.columns) == ["level"]
    assert X.index[0] == prices.index[0]


def test_the_monthly_review_compares_on_rows_after_the_cutoff(sources, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "monthly_review", ROOT / "scripts" / "run_monthly_review.py")
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    config = yaml.safe_load((ROOT / MONTHLY).read_text(encoding="utf-8"))
    # A holdout and horizons short enough for the recording.
    config["cv"]["holdout_months"] = 4
    config["features"]["horizons"] = [1, 3]
    (tmp_path / "config_monthly.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    sources.setattr(review, "REPO", str(tmp_path))
    sources.setenv("FRED_API_KEY", "0" * 32)
    served, given = review.load_data, {}

    def recorded(**kwargs):
        frame = served(**dict(kwargs, end="2021-01-01"))
        given["cutoff"] = frame.attrs["training_cutoff"]
        return frame

    def stop_at_the_comparison(models, X, y, **kwargs):
        given.update(kwargs, X=X)
        raise StopIteration

    sources.setattr(review, "load_data", recorded)
    sources.setattr(review, "compare_models", stop_at_the_comparison)

    with pytest.raises(StopIteration):
        review.main()

    X, trained = given["X"], given["initial_train_size"]
    assert X.index[trained - 1] <= given["cutoff"] < X.index[trained]
    assert len(X) - trained == 4


def aluminium_stops(sources, after):
    served = data_ingestion.fetch_yfinance

    def stopped(**kwargs):
        frame = served(**kwargs)
        frame.loc[after:, "aluminium"] = np.nan
        return frame

    sources.setattr(data_ingestion, "fetch_yfinance", stopped)


def test_a_forecast_takes_its_features_and_price_from_the_latest_date(sources, caplog):
    aluminium_stops(sources, "2020-08-01")
    frozen, live = load("B", holdout_rows=126, return_live=True)
    assert "aluminium" in frozen and "aluminium" not in live
    assert "aluminium: kept at the training cutoff but blank on the latest row" in caplog.text

    rows = live_inputs(live, ["alu_copper_spread_pct", "dxy_level"], lags=[1], horizons=[22])

    assert rows.index[-1] == pd.Timestamp("2020-12-31")
    assert "alu_copper_spread_pct" not in rows and "dxy_level" in rows
    assert rows["copper_price"].iloc[-1] == YAHOO.loc["2020-12-31", "copper_price"]
    with pytest.raises(ValueError, match="2020-12-31 has no value for dxy_level"):
        live_inputs(live.assign(dxy=live["dxy"].where(live.index < "2020-12-31")),
                    ["dxy_level"], lags=[1], horizons=[22])


def test_an_expired_input_stays_blank_in_monthly_rows(sources):
    aluminium_stops(sources, "2020-06-06")

    aluminium = load("M", holdout_rows=12)["aluminium"]

    assert aluminium.notna()["2020-05-31"]
    # Bridged for a week after 5 June, then out of date on each month's last row.
    assert aluminium["2020-06-30":].isna().all()


def test_a_daily_series_is_not_carried_as_monthly_when_it_thins_out(sources):
    import fredapi
    served = fredapi.Fred.get_series

    def thinning(self, series_id, **kwargs):
        series = served(self, series_id, **kwargs)
        if series_id == "DFII10":
            # Every observation before October 2015, then the first of each month.
            series = pd.concat([series[:"2015-09-30"],
                                series["2015-10-01":].groupby(pd.Grouper(freq="MS")).head(1)])
        return series

    sources.setattr(fredapi.Fred, "get_series", thinning)

    assert "real_yield_10y" not in load("B")


def test_the_copper_curve_is_downloaded_only_when_asked(sources):
    asked = []
    sources.setattr(data_ingestion, "fetch_comex_copper_basis",
                    lambda *args, **kwargs: asked.append(args) or pd.DataFrame())

    load("B", include_lme_basis=True)
    assert not asked
    load("B", include_lme_basis=True, lme_basis_try_comex=True)
    assert len(asked) == 1


def test_the_latest_row_is_given_only_inputs_that_still_arrive(sources):
    aluminium_stops(sources, "2020-08-01")

    assert "aluminium" not in load("B")
    assert "aluminium" in load("B", holdout_rows=126)


def test_a_basis_the_loader_rejected_stays_out(sources, tmp_path):
    # Five quotes: far short of the share of rows an input needs.
    (tmp_path / "basis.csv").write_text(
        "date,cash,three_month\n" + "".join(
            f"{day:%Y-%m-%d},{price:.4f},{price * 1.002:.4f}\n"
            for day, price in YAHOO["copper_price"].tail(5).items()), encoding="utf-8")
    settings = {"sources": {"lme_cash_3m_basis": True,
                            "lme_basis_csv": str(tmp_path / "basis.csv")}}
    df = load("M", include_lme_basis=True, lme_basis_csv=str(tmp_path / "basis.csv"))
    assert "copper_basis_pct" not in df

    assert "copper_basis_pct" not in attach_altdata_features(df, settings, start="2015-09-01")


def test_a_holdout_does_not_choose_the_columns():
    yahoo = YAHOO.dropna(subset=["copper_price"]).iloc[:600]
    frame = yahoo[["copper_price", "gold"]].copy()
    # Aluminium's recorded prices, present only on the final rows.
    frame["aluminium"] = yahoo["aluminium"].where(frame.index >= frame.index[-150])
    frame["target_ret_1d"] = np.log(frame["copper_price"]).diff().shift(-1)
    frame["target_price_1d"] = frame["copper_price"].shift(-1)

    X, _, _ = split_features_targets(
        frame, horizon=1, min_col_coverage=0.2, coverage_until=frame.index[-151])

    assert list(X.columns) == ["gold"]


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
def test_a_config_template_has_what_its_notebook_reads_and_no_key(
        template, notebook, tmp_path, monkeypatch):
    for name in ("FRED_API_KEY", "EIA_API_KEY", "ALPHA_VANTAGE_API_KEY", "BCCH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    cell = next("".join(c["source"]) for c in cells
                if c["cell_type"] == "code" and "\nCFG = {" in "".join(c["source"]))
    settings = load_config(ROOT / template)
    space = {"YCFG": settings, "os": os, "REPO_DIR": str(tmp_path), "XGB_DEVICE": "cpu",
             "XGB_METHOD": "hist", "LGB_DEVICE": "cpu",
             "_yaml_secret": lambda section: settings.get(section, {}).get("api_key")}
    monkeypatch.chdir(tmp_path)

    exec(cell, space)

    assert space["CFG"]["horizons"] == settings["features"]["horizons"]
    assert [k for k in ("fred_api_key", "eia_api_key", "alpha_vantage_api_key")
            if space["CFG"][k] is not None] == []
    for section in ("fred", "eia", "alpha_vantage", "bcch"):
        assert settings[section]["api_key"] is None
