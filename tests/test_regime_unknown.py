"""A day with no regime label yet is not a market state of its own.

Intent (the repair task): "label each date from past data only"; a warm-up row
is unknown and goes to the model that saw every regime.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import LinearModel, NaiveModel
from src.models_regime import RegimeRouter, RegimeWeightedEnsemble

PRICES = pd.read_csv(Path(__file__).parent / "data" / "yahoo_2015_2020.csv",
                     index_col="date", parse_dates=True)["copper_price"].dropna()


def data():
    returns = np.log(PRICES / PRICES.shift(1))
    X = pd.DataFrame({"ret": returns, "vol": returns.rolling(22).std()}).dropna().iloc[:400]
    y = np.log(PRICES.shift(-5) / PRICES).reindex(X.index)
    X["regime"] = np.where(np.arange(len(X)) < 100, -1, np.arange(len(X)) // 100 % 2)
    return X, y


def test_the_router_fits_no_model_for_unknown_rows():
    X, y = data()
    router = RegimeRouter(model_factory=LinearModel).fit(X, y)

    assert router._known_regimes == {0, 1}


def test_the_ensemble_gives_unknown_rows_no_weights_of_their_own():
    X, y = data()
    ensemble = RegimeWeightedEnsemble([LinearModel(), NaiveModel()],
                                      min_regime_samples=20,
                                      oof_initial_size=30).fit(X, y)

    assert -1 not in ensemble._regime_weights
