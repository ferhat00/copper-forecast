"""
feature_engineering.py
=======================
Builds the modelling feature matrix from the raw price/macro DataFrame.

Features produced
-----------------
Price-derived
    copper_ret_{n}d        : n-day log return of copper price
    copper_vol_{n}d        : rolling n-day realised volatility (annualised)
    copper_zscore_200d     : z-score of copper price relative to 200-day MA
    rsi_14                 : 14-day Wilder RSI
    macd                   : MACD line (12-26 EMA difference)
    macd_signal            : 9-day EMA of MACD
    bb_width               : Bollinger Band width (2σ / mid)

Cross-asset
    gold_copper_ratio      : Gold/copper ratio (economic health signal)
    oil_copper_ratio       : Oil/copper ratio
    alu_copper_spread_pct  : % spread between aluminium and copper (subst. signal)
    dxy_ret_{n}d           : n-day DXY return (n = 1, 5, 22)
    sp500_ret_{n}d         : n-day S&P 500 return (n = 1, 5, 22)

Fundamental/macro
    indpro_yoy             : Year-on-year growth in industrial production
    real_yield_change_{n}d : n-day change in real 10Y yield (n = 1, 5, 22)
    infl_be_level          : Inflation breakeven level

Calendar
    month_sin / month_cos  : Cyclical encoding of calendar month
    cny_flag               : Binary flag for Chinese New Year trading week

Lagged features
    {feature}_lag_{n}      : 1, 5, 22-day lags of all numeric features

Target
    target_ret_{h}d        : h-day forward log return (forecast horizon)
    target_price_{h}d      : h-day forward copper price
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np
import pandas as pd

from .cointegration import DEFAULT_PAIRS, add_cointegration_features

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LAGS = [1, 5, 22]
DEFAULT_HORIZONS = [1, 5, 22, 66]   # 1-day, 1-week, 1-month, 3-month ahead

# Economically-motivated core feature set for the short monthly sample.  These
# are *base-name prefixes* — matched against each column after its ``_lag_<n>``
# suffix is stripped, so all lag variants of a kept concept come along.  Used by
# :func:`curate_features` to fight the curse of dimensionality (≈140 columns on
# ≈430 monthly rows) ahead of regularised-linear models.
CURATED_PREFIXES = (
    # Copper's own price dynamics
    "copper_ret", "copper_vol", "copper_zscore",
    # Physical balance — the strongest fundamental copper driver
    "lme_copper_inv", "shfe_copper_inv", "chile_cu_exports",
    # Macro / monetary backdrop
    "real_yield", "infl_be", "indpro_yoy",
    # USD & cross-asset relative value
    "dxy", "usd_cny", "gold_copper_ratio", "oil_copper_ratio",
    "alu_copper_spread", "sp500_ret",
    # Cointegration error-correction terms (mean-reversion signal)
    "ect_",
    # Seasonality
    "month_sin", "month_cos",
)


def _strip_lag(col: str) -> str:
    """Drop a trailing ``_lag_<n>`` suffix so the base concept can be matched."""
    return re.sub(r"_lag_\d+$", "", col)


def curate_features(
    X: pd.DataFrame,
    prefixes: Optional[tuple[str, ...]] = None,
    keep_regime: bool = True,
) -> pd.DataFrame:
    """Subset a feature matrix to an economically-motivated core (+ lag variants).

    Keeps a column when its lag-stripped base name starts with any entry in
    ``prefixes`` (default :data:`CURATED_PREFIXES`).  Degrades gracefully — a
    prefix that matches nothing is simply skipped — so it is safe across the
    daily and monthly feature schemas.  Regime one-hot / label columns are
    retained by default so regime-aware models keep working.

    Parameters
    ----------
    X:
        Feature matrix from :func:`split_features_targets`.
    prefixes:
        Base-name prefixes to keep.  None -> :data:`CURATED_PREFIXES`.
    keep_regime:
        Also keep ``regime`` / ``regime_<k>`` columns.

    Returns
    -------
    pd.DataFrame
        Column-subset of ``X`` (original column order preserved).  Falls back to
        the full matrix with a warning if the curation would keep nothing.
    """
    pref = prefixes if prefixes is not None else CURATED_PREFIXES
    keep = []
    for c in X.columns:
        base = _strip_lag(c)
        if base.startswith(pref):
            keep.append(c)
        elif keep_regime and (base == "regime" or base.startswith("regime_")):
            keep.append(c)
    if not keep:
        logger.warning("curate_features kept 0 columns — returning full matrix")
        return X
    logger.info("curate_features: kept %d/%d columns", len(keep), X.shape[1])
    return X[keep]

# Chinese New Year approximate dates (week of the holiday)
# Extend as needed; the flag covers ±3 trading days around the date
CNY_DATES = [
    "2010-02-14", "2011-02-03", "2012-01-23", "2013-02-10", "2014-01-31",
    "2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16",
    "2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01",
    "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17",
]

# ---------------------------------------------------------------------------
# Technical helpers
# ---------------------------------------------------------------------------


def _wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series]:
    """Return (MACD line, signal line)."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def _bollinger_width(series: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.Series:
    """Bollinger Band width = (upper - lower) / mid."""
    mid = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    return (upper - lower) / mid.replace(0, np.nan)


def _quarter_end_flag(index: pd.DatetimeIndex) -> pd.Series:
    """Flag last 5 business days of each quarter."""
    flag = pd.Series(0.0, index=index)
    # Find quarter-end business days
    for year in index.year.unique():
        for month in [3, 6, 9, 12]:
            qe = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.BMonthEnd(0)
            for delta in range(5):
                ts = qe - pd.offsets.BDay(delta)
                if ts in flag.index:
                    flag[ts] = 1.0
    return flag


def _us_holiday_flag(index: pd.DatetimeIndex) -> pd.Series:
    """Flag trading days adjacent to US federal holidays (day before + after)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar

    flag = pd.Series(0.0, index=index)
    cal = USFederalHolidayCalendar()
    holidays = cal.holidays(start=index.min(), end=index.max())
    for h in holidays:
        for delta in [-1, 0, 1]:
            ts = h + pd.offsets.BDay(delta)
            if ts in flag.index:
                flag[ts] = 1.0
    return flag


def _options_expiry_flag(index: pd.DatetimeIndex) -> pd.Series:
    """Flag 3rd Friday of each month (Comex options expiry) and the day before."""
    flag = pd.Series(0.0, index=index)
    for year in index.year.unique():
        for month in range(1, 13):
            # Find 3rd Friday: first day of month, advance to Friday, then +2 weeks
            first = pd.Timestamp(year=year, month=month, day=1)
            # Days until Friday (weekday=4)
            days_to_friday = (4 - first.weekday()) % 7
            first_friday = first + pd.Timedelta(days=days_to_friday)
            third_friday = first_friday + pd.Timedelta(weeks=2)
            for delta in [0, -1]:
                ts = third_friday + pd.offsets.BDay(delta)
                if ts in flag.index:
                    flag[ts] = 1.0
    return flag


def _cny_flag(index: pd.DatetimeIndex) -> pd.Series:
    """Binary flag: 1 during the ±3 trading-day window around CNY."""
    flag = pd.Series(0, index=index, dtype=float)
    for d in CNY_DATES:
        centre = pd.Timestamp(d)
        for delta in range(-3, 4):
            ts = centre + pd.offsets.BDay(delta)
            if ts in flag.index:
                flag[ts] = 1.0
    return flag


def _har_rv_forecast(
    log_returns: pd.Series,
    min_window: int = 252,
) -> pd.Series:
    """Compute a HAR-RV (Heterogeneous Autoregressive Realised Variance) 1-step forecast.

    The HAR model (Corsi 2009) decomposes realised variance into daily,
    weekly, and monthly components and forecasts next-day variance via OLS:

        RV_t+1 = beta_0 + beta_d * RV_d_t + beta_w * RV_w_t + beta_m * RV_m_t + eps

    Parameters
    ----------
    log_returns:
        Daily log-return series (already computed).
    min_window:
        Minimum number of rows in the rolling OLS fit (default 252 = 1 year).

    Returns
    -------
    pd.Series
        Next-day realised-variance forecast, annualised and square-rooted
        to a volatility (same scale as ``copper_vol_{n}d`` features).
        NaN for rows before the first valid OLS window.
    """
    rv_daily = log_returns ** 2  # daily RV = squared return

    rv_weekly = rv_daily.rolling(5).mean()    # 1-week avg RV
    rv_monthly = rv_daily.rolling(22).mean()  # 1-month avg RV

    forecast = pd.Series(np.nan, index=log_returns.index)
    n = len(log_returns)

    for i in range(min_window, n):
        # Regressor matrix for the training window
        slice_end = i
        slice_start = max(0, i - min_window)

        rv_d = rv_daily.iloc[slice_start:slice_end].values
        rv_w = rv_weekly.iloc[slice_start:slice_end].values
        rv_m = rv_monthly.iloc[slice_start:slice_end].values

        # Align targets: predict next-day RV
        target = rv_daily.iloc[slice_start + 1: slice_end + 1].values

        # Build design matrix; drop rows with NaN
        X_mat = np.column_stack([np.ones(len(rv_d)), rv_d, rv_w, rv_m])
        mask = np.isfinite(X_mat).all(axis=1) & np.isfinite(target)
        if mask.sum() < 30:
            continue

        X_fit = X_mat[mask]
        y_fit = target[mask]

        try:
            # OLS via least squares
            coeffs, _, _, _ = np.linalg.lstsq(X_fit, y_fit, rcond=None)
        except np.linalg.LinAlgError:
            continue

        # Predict next step using the last available values
        last_x = np.array([1.0,
                            rv_d[-1] if np.isfinite(rv_d[-1]) else 0.0,
                            rv_w.iloc[-1] if hasattr(rv_w, 'iloc') else rv_w[-1],
                            rv_m.iloc[-1] if hasattr(rv_m, 'iloc') else rv_m[-1]])

        if not np.isfinite(last_x).all():
            continue

        rv_hat = float(coeffs @ last_x)
        # Convert variance forecast to annualised volatility (same units as copper_vol)
        forecast.iloc[i] = np.sqrt(max(rv_hat, 0.0) * 252)

    return forecast


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def build_features(
    df: pd.DataFrame,
    lags: Optional[list[int]] = None,
    horizons: Optional[list[int]] = None,
    primary_horizon: int = 22,
    return_lags: Optional[list[int]] = None,
    vol_windows: Optional[list[int]] = None,
    ma_window: int = 200,
    annualisation_factor: float = float(np.sqrt(252)),
    yoy_periods: int = 252,
    include_intraday: bool = True,
    horizon_unit: str = "d",
    vol_normalise_targets: bool = False,
    vol_target_window: Optional[int] = None,
) -> pd.DataFrame:
    """Construct the full feature matrix from the raw DataFrame.

    Parameters
    ----------
    df:
        Output of :func:`src.data_ingestion.load_data`.
    lags:
        List of look-back periods to use for lagged features.
    horizons:
        Forward horizons for which to compute target variables. Units are
        rows (= business days for the daily pipeline, = months for monthly).
    primary_horizon:
        The main forecast horizon; its target columns are not lagged.
    return_lags:
        Window sizes for ``copper_ret_{n}{unit}`` and ``dxy_ret_{n}{unit}``
        cross-asset return features. Defaults to the daily set ``[1, 5, 22]``;
        the monthly notebook should pass ``[1, 3, 6, 12]``.
    vol_windows:
        Rolling-window sizes for ``copper_vol_{n}{unit}``. Defaults to the
        daily set ``[5, 22, 66]``.
    ma_window:
        Window for the price moving-average / z-score feature
        (``copper_zscore_{N}{unit}``).
    annualisation_factor:
        Multiplier on the rolling std of returns. ``sqrt(252)`` for daily,
        ``sqrt(12)`` for monthly.
    yoy_periods:
        Number of rows representing one year — 252 for daily, 12 for monthly.
        Used for ``indpro_yoy``.
    include_intraday:
        When False (monthly mode), skip RSI/MACD/Bollinger/HAR-RV/CNY/options-
        expiry/quarter-end-flag/US-holiday-flag features that are meaningless
        on monthly bars.
    horizon_unit:
        Suffix used in target/feature column names. ``"d"`` (default) preserves
        the historical schema; the monthly notebook passes ``"m"``.
    vol_normalise_targets:
        When True, additionally emit ``target_retvol_{h}{u}`` columns: the
        forward log-return divided by an *ex-ante* (trailing) volatility
        estimate scaled to the horizon, ``sigma_t * sqrt(h)``.  The denominator
        uses only returns up to ``t`` (no look-ahead), so it is in the
        information set at forecast time.  Vol-scaling stabilises the target
        variance across calm / turbulent regimes — better-conditioned loss for
        GBMs and a cleaner Sharpe interpretation for the signal-led use case.
        The original ``target_ret_{h}{u}`` columns are always kept.
    vol_target_window:
        Look-back window (rows) for the per-period volatility used in the
        vol-normalised target.  Defaults to ``vol_windows[0]`` (or 22).

    Returns
    -------
    pd.DataFrame
        Feature matrix with targets appended.  Rows with NaN features
        are dropped only after lag construction.
    """
    if lags is None:
        lags = DEFAULT_LAGS
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    if return_lags is None:
        return_lags = [1, 5, 22]
    if vol_windows is None:
        vol_windows = [5, 22, 66]

    u = horizon_unit
    cp = df["copper_price"]
    idx = df.index
    series: dict[str, pd.Series] = {}

    # -----------------------------------------------------------------------
    # Price-derived features
    # -----------------------------------------------------------------------
    for n in return_lags:
        series[f"copper_ret_{n}{u}"] = np.log(cp / cp.shift(n))

    for n in vol_windows:
        series[f"copper_vol_{n}{u}"] = (
            np.log(cp / cp.shift(1)).rolling(n).std() * annualisation_factor
        )

    ma = cp.rolling(ma_window).mean()
    std = cp.rolling(ma_window).std()
    series[f"copper_zscore_{ma_window}{u}"] = (cp - ma) / std.replace(0, np.nan)

    if include_intraday:
        series["rsi_14"] = _wilder_rsi(cp)
        macd_line, signal_line = _macd(cp)
        series["macd"] = macd_line
        series["macd_signal"] = signal_line
        series["bb_width"] = _bollinger_width(cp)
        # HAR-RV 1-step-ahead volatility forecast (Corsi 2009)
        _daily_ret = np.log(cp / cp.shift(1))
        series["har_rv_forecast"] = _har_rv_forecast(_daily_ret)

    # -----------------------------------------------------------------------
    # Cross-asset features
    # -----------------------------------------------------------------------
    if "gold" in df.columns:
        series["gold_copper_ratio"] = df["gold"] / cp.replace(0, np.nan)

    if "oil_wti" in df.columns:
        series["oil_copper_ratio"] = df["oil_wti"] / cp.replace(0, np.nan)

    if "aluminium" in df.columns:
        series["alu_copper_spread_pct"] = (df["aluminium"] - cp) / cp.replace(0, np.nan)

    if "dxy" in df.columns:
        series["dxy_level"] = df["dxy"]
        for n in return_lags:
            series[f"dxy_ret_{n}{u}"] = np.log(df["dxy"] / df["dxy"].shift(n))

    if "usd_cny" in df.columns:
        series["usd_cny_level"] = df["usd_cny"]

    if "sp500" in df.columns:
        for n in return_lags:
            series[f"sp500_ret_{n}{u}"] = np.log(df["sp500"] / df["sp500"].shift(n))

    # -----------------------------------------------------------------------
    # Macro / fundamental features
    # -----------------------------------------------------------------------
    if "indpro_yoy" in df.columns:
        # load_data's rate compares two months of one release.
        series["indpro_yoy"] = df["indpro_yoy"]
    elif "indpro" in df.columns:
        series["indpro_yoy"] = df["indpro"].pct_change(yoy_periods)

    if "real_yield_10y" in df.columns:
        series["real_yield_level"] = df["real_yield_10y"]
        for n in return_lags:
            series[f"real_yield_change_{n}{u}"] = df["real_yield_10y"].diff(n)

    if "inflation_be_10y" in df.columns:
        series["infl_be_level"] = df["inflation_be_10y"]

    # ── Monthly-only fundamental features (gracefully skipped if absent) ─────
    for inv_col in ("lme_copper_inv", "shfe_copper_inv"):
        if inv_col in df.columns:
            series[f"{inv_col}_chg_3"] = df[inv_col].pct_change(3)
            series[f"{inv_col}_level"] = df[inv_col]
    if "chile_cu_exports" in df.columns:
        series["chile_cu_exports_yoy"] = df["chile_cu_exports"].pct_change(yoy_periods)

    # -----------------------------------------------------------------------
    # Calendar features
    # -----------------------------------------------------------------------
    month = idx.month
    series["month_sin"] = pd.Series(np.sin(2 * np.pi * month / 12), index=idx)
    series["month_cos"] = pd.Series(np.cos(2 * np.pi * month / 12), index=idx)
    if include_intraday:
        series["cny_flag"] = _cny_flag(idx)
        series["quarter_end_flag"] = _quarter_end_flag(idx)
        series["us_holiday_flag"] = _us_holiday_flag(idx)
        series["options_expiry_flag"] = _options_expiry_flag(idx)

    # Build base DataFrame in one concat to avoid fragmentation
    base_df = pd.concat(series, axis=1)
    base_df.columns = list(series.keys())

    # -----------------------------------------------------------------------
    # Lagged features — build all at once via concat
    # -----------------------------------------------------------------------
    lag_frames: list[pd.DataFrame] = [base_df]
    base_cols = list(base_df.columns)
    for lag in lags:
        shifted = base_df[base_cols].shift(lag)
        shifted.columns = [f"{c}_lag_{lag}" for c in base_cols]
        lag_frames.append(shifted)

    # -----------------------------------------------------------------------
    # Target variables (forward returns / prices) — built via concat
    # -----------------------------------------------------------------------
    target_series: dict[str, pd.Series] = {}
    if vol_normalise_targets:
        # Ex-ante per-period volatility (known at t): trailing std of 1-step
        # log returns.  Scaled by sqrt(h) to approximate the h-step vol.
        _vt_win = vol_target_window or (vol_windows[0] if vol_windows else 22)
        _sigma1 = np.log(cp / cp.shift(1)).rolling(_vt_win).std()
    for h in horizons:
        fwd_ret = np.log(cp.shift(-h) / cp)
        target_series[f"target_ret_{h}{u}"] = fwd_ret
        target_series[f"target_price_{h}{u}"] = cp.shift(-h)
        if vol_normalise_targets:
            denom = (_sigma1 * np.sqrt(h)).replace(0, np.nan)
            target_series[f"target_retvol_{h}{u}"] = fwd_ret / denom
    target_series["copper_price"] = cp

    target_df = pd.concat(target_series, axis=1)
    target_df.columns = list(target_series.keys())

    lag_frames.append(target_df)
    feats = pd.concat(lag_frames, axis=1)
    return feats


def split_features_targets(
    feats: pd.DataFrame,
    horizon: int = 22,
    drop_nan: bool = True,
    horizon_unit: str = "d",
    target_kind: str = "ret",
    min_col_coverage: float = 0.0,
    coverage_until: Optional[pd.Timestamp] = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separate features, target return series, and target price series.

    Parameters
    ----------
    feats:
        Output of :func:`build_features`.
    horizon:
        Forecast horizon to use as the target.
    drop_nan:
        If True, drop rows where any feature or target is NaN.
    target_kind:
        ``"ret"`` (default) returns the raw forward log-return target
        ``target_ret_{h}{u}``.  ``"retvol"`` returns the vol-normalised target
        ``target_retvol_{h}{u}`` (requires ``build_features(...,
        vol_normalise_targets=True)``).  ``y_price`` is unchanged either way.
    min_col_coverage:
        Coverage guard against short-history columns.  The final row mask keeps
        only rows where *every* feature is non-NaN, so a single series that
        starts late (e.g. an inventory feed with only a few recent years)
        collapses the whole matrix to its own short intersection.  When
        ``> 0``, any feature whose non-NaN coverage over the target-available
        window is below this fraction is dropped (with a warning) *before* the
        row mask, so it can't truncate the long-history core.  Default ``0.0``
        preserves the original behaviour.  Trade-off: a higher value keeps more
        rows but fewer columns; a lower value keeps more columns but truncates
        to the shortest survivor.

    coverage_until:
        The training cutoff.  Only rows up to it decide which columns are empty
        or cover too little, so later rows do not choose the columns.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (excludes target columns and raw price).
    y_ret : pd.Series
        Forward (optionally vol-normalised) return target.
    y_price : pd.Series
        Forward price target.
    """
    if target_kind not in {"ret", "retvol"}:
        raise ValueError(f"target_kind must be 'ret' or 'retvol', got {target_kind!r}")
    target_ret_col = f"target_{target_kind}_{horizon}{horizon_unit}"
    if target_ret_col not in feats.columns:
        raise KeyError(
            f"{target_ret_col!r} not found — pass vol_normalise_targets=True to "
            f"build_features when target_kind='retvol'")
    target_price_col = f"target_price_{horizon}{horizon_unit}"

    # Exclude all target columns and raw copper_price from features
    target_cols = [c for c in feats.columns if c.startswith("target_")] + ["copper_price"]
    feature_cols = [c for c in feats.columns if c not in target_cols]

    X = feats[feature_cols]
    if "regime" in X.columns:
        # A date too early to have a regime label is still a usable row.
        X = X.assign(regime=X["regime"].fillna(-1))
    y_ret = feats[target_ret_col]
    y_price = feats[target_price_col]

    if drop_nan:
        # Drop columns that are entirely NaN (e.g. a failed API fetch) so they
        # don't cause every row to be eliminated by the row-wise all() check.
        X = X.loc[:, X.loc[:coverage_until].notna().any()]

        target_ok = y_ret.notna() & y_price.notna()

        # Coverage guard: drop short-history columns before the row-wise all()
        # so one late-starting series can't collapse the long-history core.
        if min_col_coverage > 0.0 and target_ok.any():
            # Which targets exist depends on prices after the cutoff.
            seen = X.loc[target_ok] if coverage_until is None else X.loc[:coverage_until]
            coverage = seen.notna().mean()
            keep = coverage[coverage >= min_col_coverage].index
            dropped = [c for c in X.columns if c not in keep]
            if dropped:
                logger.warning(
                    "split_features_targets: dropping %d low-coverage column(s) "
                    "(<%.0f%% over target window): %s",
                    len(dropped), min_col_coverage * 100.0,
                    ", ".join(dropped[:10]) + (" …" if len(dropped) > 10 else ""),
                )
            X = X[keep]

        mask = X.notna().all(axis=1) & target_ok
        X = X[mask]
        y_ret = y_ret[mask]
        y_price = y_price[mask]

    return X, y_ret, y_price


def live_inputs(
    df_live: pd.DataFrame,
    columns,
    regime_detector=None,
    **build_kwargs,
) -> pd.DataFrame:
    """Feature rows for a forecast from the latest date.

    ``df_live`` is ``load_data``'s latest-date frame.  The result carries those
    of ``columns`` that it can still supply, the targets and ``copper_price``, so
    a forecast's features and price come from one row.  Raises when the last row
    lacks one of them.
    """
    columns = list(columns)
    pairs = [p for p in DEFAULT_PAIRS if any(c.startswith(f"ect_{p[1]}") for c in columns)]
    df_aug, _ = add_cointegration_features(df_live, pairs=pairs, diagnose=False)
    feats = build_features(df_aug, **build_kwargs)
    carry = [c for c in df_aug.columns
             if (c.startswith("ect_") or c == "copper_basis_pct") and c not in feats.columns]
    feats = feats.join(df_aug[carry])
    if regime_detector is not None:
        feats["regime"] = regime_detector.predict(feats)
        for i in range(regime_detector.n_regimes):
            feats[f"regime_{i}"] = (feats["regime"] == i).astype(float)
    use = [c for c in columns if c in feats.columns]
    blank = [c for c in use if pd.isna(feats[c].iloc[-1])]
    if blank:
        raise ValueError(
            f"live forecast: {feats.index[-1]:%Y-%m-%d} has no value for {', '.join(blank)}")
    keep = use + [c for c in feats.columns if c.startswith("target_") or c == "copper_price"]
    return feats[list(dict.fromkeys(keep))]


def comparison_rows(index: pd.DatetimeIndex, cutoff: pd.Timestamp, holdout_size: int) -> np.ndarray:
    """Rows a model comparison uses: training up to ``cutoff``, then the last
    ``holdout_size`` rows after it.

    The rows left out between the two are where training outcomes mature.
    """
    after = np.flatnonzero(index > cutoff)
    keep = np.array(index <= cutoff)
    keep[after[max(len(after) - holdout_size, 0):]] = True
    return keep


def live_only_forecast(
    df_live: pd.DataFrame,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    regime_detector=None,
    **build_kwargs,
) -> str:
    """The latest-date forecast for a run whose comparison has no test rows."""
    from .models import EnsembleModel, LGBMModel, XGBoostModel

    live = live_inputs(df_live, X_dev.columns, regime_detector=regime_detector, **build_kwargs)
    columns = [c for c in X_dev.columns if c in live.columns]
    model = EnsembleModel([XGBoostModel(), LGBMModel()])
    model.fit(X_dev[columns], y_dev)
    predicted = float(model.predict(live[columns].iloc[-1:])[0])
    price = float(live["copper_price"].iloc[-1])
    line = (f"Forecast from {live.index[-1]:%Y-%m-%d}, not compared out of sample: "
            f"price {price:,.0f}, {y_dev.name} {predicted:+.4f}")
    # Only a plain log return converts to a price; a volatility-scaled one does not.
    if str(y_dev.name).startswith("target_ret_"):
        line += f", implied price {price * np.exp(predicted):,.0f}"
    return line
