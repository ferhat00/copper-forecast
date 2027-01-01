"""
regime_detection.py
===================
Hidden Markov Model (HMM) based market regime detection for copper.

Identifies latent market states (e.g. bull / bear / sideways) from
observable features like returns, volatility, and price z-score.
Regime labels are added as categorical features for downstream models.

Labels use past data only: each date's label comes from a model fitted on the
rows before its block, filtered (never smoothed) up to that date.  A label
therefore does not change when later data arrive.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def default_regime_features(columns) -> list[str]:
    """The one-step return, middle volatility window and z-score in ``columns``.

    Works for daily (``..._22d``) and monthly (``..._6m``) names.  The return
    comes first because regimes are ordered by its mean.
    """
    returns = [c for c in columns if re.fullmatch(r"copper_ret_1[dm]", c)]
    vols = sorted(
        (c for c in columns if re.fullmatch(r"copper_vol_\d+[dm]", c)),
        key=lambda c: int(re.search(r"\d+", c).group()))
    zscores = [c for c in columns if re.fullmatch(r"copper_zscore_\d+[dm]", c)]
    return returns[:1] + vols[len(vols) // 2:][:1] + zscores[:1]


class RegimeDetector:
    """Gaussian HMM regime detector.

    Parameters
    ----------
    n_regimes:
        Number of hidden states (default 3: bear / sideways / bull).
    features:
        Column names to use as observable features for the HMM.  None picks
        them with :func:`default_regime_features`.
    random_state:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        features: Optional[list[str]] = None,
        random_state: int = 42,
    ) -> None:
        self.n_regimes = n_regimes
        self.features = features
        self.random_state = random_state
        self._train: Optional[pd.DataFrame] = None

    def fit(self, X: pd.DataFrame) -> "RegimeDetector":
        """Choose the features and remember the training rows.

        Parameters
        ----------
        X:
            Feature matrix; must contain the regime features.

        Returns
        -------
        self
        """
        wanted = self.features or default_regime_features(X.columns)
        avail = [f for f in wanted if f in X.columns]
        if not avail:
            raise ValueError(f"None of the regime features {wanted} found in X columns")
        train = X[avail].dropna()
        if len(train) < self.n_regimes * 20:
            raise ValueError(
                f"Too few observations ({len(train)}) for {self.n_regimes} regimes"
            )
        self._used_features = avail
        self._train = train
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Label each row of ``X`` from that row and earlier ones only.

        Rows in ``X`` after the training window also see the training rows as
        history.

        Returns
        -------
        pd.Series
            Regime labels (0 = most bearish, N-1 = most bullish); NaN where input
            features are NaN or there is too little history to fit.
        """
        if self._train is None:
            raise RuntimeError("RegimeDetector has not been fitted yet")

        history = X[self._used_features].dropna()
        if len(history) and history.index[0] > self._train.index[-1]:
            history = pd.concat([self._train, history])
        return self._walk_forward(history).reindex(X.index)

    def _walk_forward(self, history: pd.DataFrame) -> pd.Series:
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError as exc:
            raise ImportError("hmmlearn is required for RegimeDetector") from exc

        obs = history.to_numpy(float)
        labels = np.full(len(obs), np.nan)
        first = self.n_regimes * 20
        # Refit yearly on monthly rows and quarterly on daily ones.  Blocks are
        # counted from the first row, so later data never move them.
        spacing = history.index.to_series().diff().iloc[1:first].median()
        block = 12 if pd.notna(spacing) and spacing.days > 20 else 63

        for start in range(first, len(obs), block):
            model = GaussianHMM(
                n_components=self.n_regimes,
                covariance_type="full",
                n_iter=100,
                random_state=self.random_state,
                tol=1e-4,
            )
            model.fit(obs[:start])
            states = _filtered_states(model, obs[:start + block])
            past = states[:start]
            means = [obs[:start][past == k, 0].mean() if (past == k).any() else 0.0
                     for k in range(self.n_regimes)]
            rank = np.argsort(np.argsort(means, kind="stable"), kind="stable")
            labels[start:start + block] = rank[states[start:]]

        return pd.Series(labels, index=history.index)

    def add_regime_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add regime label and one-hot dummies to the feature matrix.

        Parameters
        ----------
        X:
            Feature matrix.

        Returns
        -------
        pd.DataFrame
            ``X`` augmented with ``regime`` (-1 = unknown) and one-hot columns
            ``regime_0``, ``regime_1``, etc.
        """
        # -1, not NaN, so rows without a label are not dropped downstream.
        regime = self.predict(X).fillna(-1)
        X_aug = X.copy()
        X_aug["regime"] = regime

        for i in range(self.n_regimes):
            X_aug[f"regime_{i}"] = (regime == i).astype(float)

        return X_aug


def _filtered_states(model, obs: np.ndarray) -> np.ndarray:
    """Most likely state at each row given the rows up to it.

    ``hmmlearn``'s ``predict`` and ``predict_proba`` both read the whole
    sequence, so the forward pass is done here.
    """
    log_emission = model._compute_log_likelihood(obs)
    belief = model.startprob_
    states = np.empty(len(obs), dtype=int)
    for t, row in enumerate(log_emission):
        if t:
            belief = belief @ model.transmat_
        emission = np.exp(row - row.max())
        belief = belief * emission
        total = belief.sum()
        # Every reachable state ruled out: fall back to the emission alone.
        belief = belief / total if total > 0 else emission
        states[t] = int(belief.argmax())
    return states
