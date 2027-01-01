"""
models_scaled.py
================
Scale any forecaster toward the naive (random-walk) forecast.

A factor of 1 keeps the model's forecast, 0 is naive.  The factor is learned at
``fit`` time from the model's own walk-forward forecasts inside the training
block, so every outcome behind it is already known when the forecast is made.
"""

from __future__ import annotations

import copy
import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.evaluation import naive_scale, walk_forward_cv
from src.models import BaseForecaster, NaiveModel

logger = logging.getLogger(__name__)


class ScaledForecaster(BaseForecaster):
    """A forecaster whose predictions are scaled toward naive.

    Parameters
    ----------
    model:
        Unfitted forecaster; it is copied, never fitted in place.
    horizon:
        Label horizon in rows, used to purge the inner walk-forward.
    oof_initial_size, oof_step:
        Inner walk-forward geometry.  By default the first half of the training
        block is the initial window and the rest is covered in about 10 folds.
    rolling_window:
        Passed to :func:`src.evaluation.walk_forward_cv`.
    min_settled:
        Fewer inner forecasts than this gives a factor of 0.
    """

    def __init__(
        self,
        model: BaseForecaster,
        horizon: int = 1,
        oof_initial_size: Optional[int] = None,
        oof_step: Optional[int] = None,
        rolling_window: Optional[int] = None,
        min_settled: int = 30,
    ) -> None:
        self.model = copy.deepcopy(model)
        self.horizon = horizon
        self.oof_initial_size = oof_initial_size
        self.oof_step = oof_step
        self.rolling_window = rolling_window
        self.min_settled = min_settled
        self.factor_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ScaledForecaster":
        initial = self.oof_initial_size or max(len(X) // 2, 1)
        step = self.oof_step or max((len(X) - initial) // 10, 1)
        try:
            cv = walk_forward_cv(
                copy.deepcopy(self.model), X, y, initial_train_size=initial,
                step_size=step, rolling_window=self.rolling_window,
                horizon=self.horizon)
            self.factor_ = naive_scale(cv["y_true"], cv["y_pred"], self.min_settled)
        except Exception as exc:
            logger.warning("%s: no inner forecasts (%s) — using naive", self.name, exc)
            self.factor_ = 0.0
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.factor_ is None:
            raise RuntimeError("Model not fitted yet.")
        return self.factor_ * np.asarray(self.model.predict(X), dtype=float)

    def predict_interval(self, X: pd.DataFrame, alpha: float = 0.80) -> pd.DataFrame:
        """The model's band, same width, centred on the scaled forecast."""
        if self.factor_ is None:
            raise RuntimeError("Model not fitted yet.")
        band = self.model.predict_interval(X, alpha=alpha)
        return recentre_interval(band, self.factor_ * band["median"])

    @property
    def name(self) -> str:
        return f"Scaled({self.model.name})"


def with_scaled(models: list, horizon: int = 1, **kwargs) -> list:
    """The models followed by a :class:`ScaledForecaster` of each non-naive one."""
    return list(models) + [
        ScaledForecaster(m, horizon=horizon, **kwargs)
        for m in models if not isinstance(m, NaiveModel)
    ]


def recentre_interval(band: pd.DataFrame, point) -> pd.DataFrame:
    """Shift a ``lower``/``median``/``upper`` band so its median is ``point``.

    Keeps a published band around the selected model's forecast when the band
    comes from a different model.
    """
    shift = np.asarray(point, dtype=float) - band["median"].to_numpy(dtype=float)
    return band[["lower", "median", "upper"]].add(shift, axis=0)
