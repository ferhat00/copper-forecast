"""
Selection against naive, scaling toward naive, and the overlap-aware direction test.

Intent (the request these guard): "a copper model is selected only when it beats
naive out of sample; otherwise the forecast is naive"; "a constant +50% forecast
and any model with negative skill fail both gates"; "the scaling factor does not
change when later outcomes change"; "correct pesaran_timmermann for overlapping
outcomes, as the other tests do".

Data: the IMF's monthly copper price (FRED series PCOPPUSDM), 2000-2026.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import (  # noqa: E402
    clark_west,
    compare_models,
    compute_metrics,
    diebold_mariano,
    model_confidence_set,
    naive_scale,
    nested_cv_select,
    pesaran_timmermann,
    scale_toward_naive,
    select_best_model,
    white_reality_check,
)
from src.models import BaseForecaster, LinearModel, NaiveModel  # noqa: E402
from src.models_scaled import ScaledForecaster, recentre_interval  # noqa: E402

GATES = ["diebold_mariano", "clark_west"]
FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "copper_monthly_imf.csv")


def _copper(horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Past 1- and h-month log returns, and the h-month forward log return."""
    price = pd.read_csv(FIXTURE, index_col=0, parse_dates=True).iloc[:, 0]
    log_price = np.log(price)
    X = pd.DataFrame({"ret_1": log_price.diff(), "ret_h": log_price.diff(horizon)})
    y = log_price.shift(-horizon) - log_price
    keep = X.notna().all(axis=1) & y.notna()
    return X[keep], y[keep]


class Momentum(BaseForecaster):
    """Forecasts ``multiple`` times the last month's return."""

    multiple = 1.0

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.multiple * X["ret_1"].to_numpy(float)

    @property
    def name(self):
        return f"Momentum x{self.multiple:g}"


class Overdone(Momentum):
    multiple = 5.0


class Contrarian(Momentum):
    multiple = -1.0


class VeryContrarian(Momentum):
    multiple = -5.0


class PlusHalf(BaseForecaster):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), 0.5)

    @property
    def name(self):
        return "Always +50%"


def _summary(y, forecasts: dict, horizon: int) -> pd.DataFrame:
    rows = {"Naive (RW)": np.zeros(len(y)), **forecasts}
    table = {}
    for name, pred in rows.items():
        row = compute_metrics(y, pred, horizon=horizon, periods_per_year=12)
        row["deflated_sharpe"] = 0.5
        row["dm_pvalue_vs_naive"] = diebold_mariano(y, pred, horizon=horizon)["p_value"]
        row["cw_pvalue_vs_naive"] = clark_west(y, pred, horizon=horizon)["p_value"]
        table[name] = row
    return pd.DataFrame(table).T


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", GATES)
def test_constant_plus_50_percent_is_refused(gate):
    X, y = _copper(12)
    summary = _summary(y, {"Always +50%": PlusHalf().predict(X)}, horizon=12)
    # Its two-sided Diebold-Mariano p-value alone would let it through.
    assert summary.loc["Always +50%", "dm_pvalue_vs_naive"] < 0.10
    assert summary.loc["Always +50%", "rmse_skill"] < -1

    sel = select_best_model(summary, gate_test=gate)

    assert sel["best"] == "Naive (RW)"
    assert sel["fell_back"] and sel["qualified"] == []


@pytest.mark.parametrize("gate", GATES)
def test_negative_skill_is_refused_even_when_its_test_passes(gate):
    X, y = _copper(1)
    summary = _summary(y, {"Overdone": Overdone().predict(X)}, horizon=1)
    column = "cw_pvalue_vs_naive" if gate == "clark_west" else "dm_pvalue_vs_naive"
    assert summary.loc["Overdone", column] < 0.10
    assert summary.loc["Overdone", "rmse_skill"] < 0

    assert select_best_model(summary, gate_test=gate)["best"] == "Naive (RW)"


@pytest.mark.parametrize("gate", GATES)
def test_model_that_beats_naive_is_selected(gate):
    X, y = _copper(1)
    # The IMF series is a monthly average, so last month's move carries over.
    summary = _summary(y, {"Momentum": 0.3 * Momentum().predict(X)}, horizon=1)

    sel = select_best_model(summary, gate_test=gate)

    assert sel["best"] == "Momentum" and not sel["fell_back"]


def test_diebold_mariano_gate_is_one_sided():
    summary = pd.DataFrame(
        {"rmse_skill": [0.0, 0.02], "deflated_sharpe": [0.5, 0.6],
         "dm_pvalue_vs_naive": [1.0, 0.15]},
        index=["Naive (RW)", "A"])
    # Two-sided 0.15 is one-sided 0.075.
    assert select_best_model(summary, alpha=0.10)["best"] == "A"
    assert select_best_model(summary, alpha=0.07)["best"] == "Naive (RW)"


@pytest.mark.parametrize("missing", ["rmse_skill", "cw_pvalue_vs_naive"])
def test_gate_that_cannot_be_checked_gives_naive(missing):
    summary = pd.DataFrame(
        {"rmse_skill": [0.2], "deflated_sharpe": [0.9], "cw_pvalue_vs_naive": [0.001]},
        index=["Stacking(Naive (RW)+Ridge)"]).drop(columns=missing)

    assert select_best_model(summary, gate_test="clark_west")["best"] == "Naive (RW)"


@pytest.mark.parametrize("gate", GATES)
def test_nested_selection_falls_back_to_naive(gate):
    X, y = _copper(1)

    # Neither factory is naive, and scaled versions of these two are all zeros.
    res = nested_cv_select([Contrarian, VeryContrarian], X, y, n_outer_splits=3,
                           horizon=1, periods_per_year=12, gate_test=gate)

    assert res["chosen_per_fold"] == ["Naive (RW)"] * 3
    assert res["pooled"]["rmse_skill"] == 0.0


# ---------------------------------------------------------------------------
# Scaling toward naive
# ---------------------------------------------------------------------------


def test_naive_scale_is_least_squares_clipped_to_0_1():
    p = np.tile([0.02, -0.02], 20)
    assert naive_scale(0.25 * p, p) == pytest.approx(0.25)
    assert naive_scale(3.0 * p, p) == 1.0
    assert naive_scale(-p, p) == 0.0
    assert naive_scale(p[:29], p[:29]) == 0.0  # too few settled forecasts


def test_factor_uses_only_outcomes_known_on_that_date():
    horizon, start = 3, 100
    X, y = _copper(horizon)
    cv = pd.DataFrame({"y_true": y, "y_pred": Overdone().predict(X),
                       "fold": np.arange(len(y)) // start})

    def factor(frame):
        return scale_toward_naive(frame, horizon=horizon)["factor"].iloc[start]

    def with_outcome(row):
        changed = cv.copy()
        changed.iloc[row, changed.columns.get_loc("y_true")] += 10 * changed["y_pred"].iloc[row]
        return changed

    assert 0 < factor(cv) < 1
    # Row start-3 is realised on the forecast date; row start-2 a month later.
    assert factor(with_outcome(start - horizon)) != factor(cv)
    later = cv.copy()
    later.iloc[start - horizon + 1:, later.columns.get_loc("y_true")] = 5.0
    assert factor(later) == factor(cv)


def test_compare_models_scaled_forecasts_ignore_later_outcomes():
    horizon, cut = 3, 200
    X, y = _copper(horizon)
    later = y.copy()
    later.iloc[cut - horizon + 1:] = -later.iloc[cut - horizon + 1:] + 1.0

    def scaled(target):
        _, cv = compare_models([NaiveModel(), Overdone()], X, target,
                               initial_train_size=60, step_size=1,
                               horizon=horizon, periods_per_year=12)
        return cv["Scaled(Momentum x5)"]["y_pred"].loc[:X.index[cut]]

    pd.testing.assert_series_equal(scaled(y), scaled(later))
    assert scaled(y).abs().sum() > 0


def test_compare_models_scores_raw_and_scaled_and_leads_with_skill():
    X, y = _copper(1)

    summary, _ = compare_models([NaiveModel(), Overdone()], X, y,
                                initial_train_size=60, step_size=3,
                                horizon=1, periods_per_year=12)

    assert list(summary.index) == ["Naive (RW)", "Momentum x5", "Scaled(Momentum x5)"]
    assert summary.columns[0] == "rmse_skill"
    assert summary.loc["Naive (RW)", "rmse_skill"] == 0.0
    assert summary.loc["Scaled(Momentum x5)", "rmse_skill"] > 0 > summary.loc["Momentum x5", "rmse_skill"]


def test_scaled_forecaster_fits_the_row_compare_models_scored():
    X, y = _copper(3)
    X, y = X.iloc[:243], y.iloc[:243]
    _, cv = compare_models([Overdone()], X, y, initial_train_size=60, step_size=3,
                           horizon=3, periods_per_year=12)
    scored = cv["Scaled(Momentum x5)"]
    last = scored[scored["fold"] == scored["fold"].max()]
    # The block the last fold was fitted on: its 3-month labels end before it.
    start = X.index.get_loc(last.index[0])

    model = ScaledForecaster(Overdone(), horizon=3, oof_initial_size=60, oof_step=3)
    model.fit(X.iloc[:start - 2], y.iloc[:start - 2])

    assert model.name == "Scaled(Momentum x5)"
    assert 0 < model.factor_ < 1
    np.testing.assert_allclose(model.predict(X.loc[last.index]), last["y_pred"])


def test_factor_is_learned_from_fits_on_every_earlier_row():
    """The factor must come from the same kind of fit as the forecast it scales."""
    X, y = _copper(1)
    first_rows = []

    class Recording(LinearModel):
        def fit(self, X, y):
            first_rows.append(X.index[0])
            return super().fit(X, y)

    ScaledForecaster(Recording(), oof_initial_size=60, oof_step=12).fit(X, y)

    assert len(first_rows) > 2
    assert set(first_rows) == {X.index[0]}


def test_identical_losses_stay_together_in_the_confidence_set():
    """A factor of 0 makes a scaled row an exact copy of naive."""
    X, y = _copper(1)
    losses = pd.DataFrame({
        "Naive (RW)": y ** 2,
        "Scaled(Momentum x5)": y ** 2,
        "Momentum x5": (y - Overdone().predict(X)) ** 2,
    })

    included = model_confidence_set(losses, n_boot=300)["included"]

    assert "Naive (RW)" in included
    assert "Scaled(Momentum x5)" in included
    assert "Momentum x5" not in included


def test_reality_check_finds_nothing_in_copies_of_the_benchmark():
    _, y = _copper(1)
    naive = (y ** 2).to_numpy()

    result = white_reality_check(naive, np.column_stack([naive, naive]), n_boot=300)

    assert result["p_value"] == 1.0


def test_scaled_forecaster_too_short_to_learn_gives_naive():
    X, y = _copper(1)
    model = ScaledForecaster(Overdone()).fit(X.iloc[:20], y.iloc[:20])

    np.testing.assert_array_equal(model.predict(X.iloc[20:23]), np.zeros(3))


def test_recentre_interval_keeps_width_around_the_point():
    band = pd.DataFrame({"lower": [-0.1], "median": [0.02], "upper": [0.15]})

    out = recentre_interval(band, 0.0)

    np.testing.assert_allclose(out.to_numpy(), [[-0.12, 0.0, 0.13]])


# ---------------------------------------------------------------------------
# Direction test with overlapping outcomes
# ---------------------------------------------------------------------------


def test_pesaran_timmermann_widens_for_overlapping_outcomes():
    X, y = _copper(12)
    pred = X["ret_h"]

    one_step = pesaran_timmermann(y, pred)
    overlapping = pesaran_timmermann(y, pred, horizon=12)

    assert one_step["hit_rate"] == overlapping["hit_rate"]
    assert abs(overlapping["pt_stat"]) < 0.6 * abs(one_step["pt_stat"])
