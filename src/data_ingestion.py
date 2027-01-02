"""
data_ingestion.py
=================
Downloads and aligns the series the features are built from.

Inputs (``load_data`` keeps the list short on purpose; add one only when
``build_features`` or a model reads it):

=================== ============================= ===============================
column              source                        used for
=================== ============================= ===============================
copper_price        Yahoo HG=F ($/lb to $/t)      target, returns, volatility
gold                Yahoo GC=F                    gold/copper ratio, ECT
aluminium           Yahoo ALI=F (from 2014)       substitute-metal spread, ECT
oil_wti             Yahoo CL=F                    oil/copper ratio, ECT
dxy                 Yahoo DX-Y.NYB                dollar level and returns, ECT
usd_cny             Yahoo USDCNY=X                yuan level, ECT
sp500               Yahoo ^GSPC                   equity returns
vix                 Yahoo ^VIX                    volatility forecasting
indpro_yoy          FRED INDPRO vintages (key)    industrial production growth
real_yield_10y      FRED DFII10 (needs a key)     real yield level and changes
inflation_be_10y    FRED T10YIE (needs a key)     inflation breakeven
commercial_net etc. CFTC contract 085692 (daily)  copper positioning
=================== ============================= ===============================

Alpha Vantage, EIA, exchange inventory, Chile export and futures-basis columns
are loaded only when asked for.

Each series is placed on the date it is taken to be known.  Industrial
production growth is the ratio of two observation months within the ALFRED
vintage of that date, and positioning uses the publication time the CFTC's API
records.  Other revised series hold the provider's current values at an assumed
publication lag.  An input that is empty, has ended, or covers too little of the
rows is left out with a warning, judged at the last row or, with
``holdout_rows``, at the training cutoff.  A source that fails contributes
nothing (never a made-up series), and ``load_data`` stops when the copper price
is missing, lacks the last completed session or is too short.

``freq="B"`` (default) returns one row per copper trading day.  ``freq="M"``
returns one row per complete month, dated at month end (last for prices, mean for
yields and VIX).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional
from urllib.parse import quote_plus

import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ticker map
# ---------------------------------------------------------------------------

YFINANCE_TICKERS: dict[str, str] = {
    "copper_price": "HG=F",      # COMEX front month, $/lb (converted to $/t)
    "gold":         "GC=F",
    "aluminium":    "ALI=F",
    "oil_wti":      "CL=F",
    "dxy":          "DX-Y.NYB",
    "usd_cny":      "USDCNY=X",
    "sp500":        "^GSPC",
    "vix":          "^VIX",
}

# ---------------------------------------------------------------------------
# Monthly aggregation rules
# ---------------------------------------------------------------------------
# When ``load_data(freq="M")`` is requested, daily series are resampled to
# month-end. Most price-like columns take the last value of the month; rate
# and spread columns take the monthly mean. Macro series that already arrive
# at monthly frequency pass through (their value is preserved by ``last``).

MONTHLY_AGG_MEAN: set[str] = {"real_yield_10y", "inflation_be_10y", "vix"}


def _resample_to_month_end(
    df: pd.DataFrame,
    overrides: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """Resample a daily DataFrame to month-end using per-column rules.

    Default rule: ``last``. Columns listed in ``MONTHLY_AGG_MEAN`` use ``mean``.
    ``overrides`` can override either default on a per-column basis with values
    in {"last", "mean", "sum", "first"}.
    """
    if df.empty:
        return df
    overrides = overrides or {}
    rules: dict[str, list[str]] = {"last": [], "mean": [], "sum": [], "first": []}
    for col in df.columns:
        rule = overrides.get(col)
        if rule is None:
            rule = "mean" if col in MONTHLY_AGG_MEAN else "last"
        if rule not in rules:
            raise ValueError(f"Unknown monthly aggregation rule '{rule}' for {col}")
        rules[rule].append(col)

    parts: list[pd.DataFrame] = []
    for rule, cols in rules.items():
        if not cols:
            continue
        sub = df[cols].resample("ME")
        agg = getattr(sub, rule)()
        parts.append(agg)
    out = pd.concat(parts, axis=1)
    return out[df.columns]  # preserve original column order


# ---------------------------------------------------------------------------
# Release dates
# ---------------------------------------------------------------------------
# Business days between the END of the period an observation describes (the month
# for monthly series, the observation date otherwise) and the first date it could
# be known.  Set at or after the usual release day; a release delayed further, as
# during a US government shutdown, is not modelled.  Series not listed are market
# prices, known the same day.
PUBLICATION_LAGS: dict[str, int] = {
    "real_yield_10y":       1,    # H.15, next business day
    "inflation_be_10y":     1,
    "eia_gas_storage":      5,    # weekly reports, the following week
    "eia_crude_stocks":     5,
    "eia_crude_prod":       5,
    "eia_refinery_util":    5,
    "eia_indl_elec_sales":  45,   # Electric Power Monthly, about two months on
    "eia_comm_elec_sales":  45,
    "eia_total_elec_sales": 45,
    "eia_total_elec_gen":   45,
    "lme_copper_inv":       1,
    "shfe_copper_inv":      1,
    "chile_cu_exports":     30,
    **{f"av_{name}": 30 for name in (
        "copper", "aluminum", "zinc", "nickel", "lead", "tin",
        "iron_ore", "coal", "wti", "brent", "natural_gas")},
}

# FRED series that are revised after publication.  Each row takes them from the
# ALFRED vintage that existed then.  Daily market rates are not revised.
FRED_VINTAGE_SERIES: set[str] = {"INDPRO"}

# Bumped when the loader's output changes, so notebook caches are rebuilt.
LOADER_VERSION = "4"

_EXCHANGE_TZ = "America/New_York"
# Time after the exchange's close for Yahoo to finish the day's bar.
_BAR_DELAY = pd.Timedelta(hours=1)

# Price columns where zero or less is a bad print.  Crude oil is not listed: it
# settled below zero on 20 April 2020.
_POSITIVE_COLUMNS = ("copper_price", "gold", "aluminium", "dxy", "usd_cny", "sp500", "vix")


def _session_closes(first: pd.Timestamp, last: pd.Timestamp) -> pd.Series:
    """Closing time of each copper (HG) trade date in the range, indexed by date."""
    # The HG calendar also lists the shortened Globex days on US holidays.  They
    # belong to the next trade date and have no daily bar, so keep trade dates
    # only, at HG's own closing time (early closes included).
    closes = mcal.get_calendar("HG").schedule(first, last)["market_close"]
    trade_dates = mcal.get_calendar("CME_TradeDate").schedule(first, last).index
    return closes[closes.index.isin(trade_dates)]


def expected_session(end: Optional[str] = None, now: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    """The last completed copper session before ``end`` (default: as of now)."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    last = now.tz_convert(_EXCHANGE_TZ).tz_localize(None).normalize()
    if end:
        last = min(last, pd.Timestamp(end).normalize() - pd.Timedelta(days=1))
    closes = _session_closes(last - pd.Timedelta(days=14), last)
    return closes[closes + _BAR_DELAY <= now].index[-1]


def _next_session(day: pd.Timestamp) -> pd.Timestamp:
    return _session_closes(day + pd.Timedelta(days=1), day + pd.Timedelta(days=14)).index[0]


def cache_tag(end: Optional[str] = None) -> str:
    """Part of a notebook's data cache key: loader version and as-of session."""
    return f"loader{LOADER_VERSION}-{expected_session(end):%Y%m%d}"


FRED_SERIES: dict[str, str] = {
    "indpro_yoy":       "INDPRO",   # year-over-year growth of the monthly index
    "real_yield_10y":   "DFII10",   # 10-year TIPS yield
    "inflation_be_10y": "T10YIE",   # 10-year breakeven inflation
}

# An input has ended when its newest observation is older than this many calendar
# days, by how often it reports.  Monthly allows for a release two months late.
_MAX_AGE_DAYS = {"daily": 14, "weekly": 31, "monthly": 130}
_MIN_OBSERVATIONS = 24
# An input must be known on at least this share of the copper rows; one that
# starts later would cut the rows before it from the feature matrix.
_MIN_COVERAGE = 0.8
_MIN_ROWS = {"B": 252, "M": 60}

# How often each input reports; columns not listed are daily.  Declared, so that
# later observations cannot re-date or expire earlier ones.
_PERIODS: dict[str, str] = {
    **dict.fromkeys(("eia_gas_storage", "eia_crude_stocks", "eia_crude_prod",
                     "eia_refinery_util"), "weekly"),
    **dict.fromkeys(("indpro_yoy", "chile_cu_exports", "eia_indl_elec_sales",
                     "eia_comm_elec_sales", "eia_total_elec_sales",
                     "eia_total_elec_gen"), "monthly"),
    **{f"av_{name}": "monthly" for name in (
        "copper", "aluminum", "zinc", "nickel", "lead", "tin",
        "iron_ore", "coal", "wti", "brent", "natural_gas")},
}


def _max_age(column: str) -> int:
    return _MAX_AGE_DAYS[_PERIODS.get(column, "daily")]


def _as_released(observations: pd.Series, lag_bd: int) -> pd.Series:
    """Re-date observations from the period they describe to their release date."""
    obs = observations.dropna().sort_index()
    if lag_bd == 0 or obs.empty:
        return obs
    period_end = obs.index
    if _PERIODS.get(obs.name) == "monthly":
        period_end = period_end + pd.offsets.MonthEnd(0)
    obs.index = period_end + pd.offsets.BDay(lag_bd)
    return obs[~obs.index.duplicated(keep="last")]


def _on_rows(released: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """The newest released value on each row, blank once it is out of date."""
    if released.empty:
        return pd.Series(float("nan"), index=calendar)
    values = released.reindex(calendar, method="ffill")
    published = released.index.to_series().reindex(calendar, method="ffill")
    age = (calendar.to_series() - published).dt.days
    return values.where(age <= _max_age(released.name))


def _input_problem(released: pd.Series, values: pd.Series) -> Optional[str]:
    """Why this input must be left out as of the last row, or None when usable."""
    if released.empty:
        return "no observations"
    last_row = values.index[-1]
    if (last_row - released.index[-1]).days > _max_age(released.name):
        return f"ended: last release {released.index[-1]:%Y-%m-%d}"
    if len(released) < _MIN_OBSERVATIONS:
        return f"too short: {len(released)} observations"
    covered = values.notna().mean()
    if covered < _MIN_COVERAGE:
        return (f"too short: starts {released.index[0]:%Y-%m-%d}, "
                f"covering {covered:.0%} of the rows")
    return None


def _valid_prices(market: pd.DataFrame) -> pd.DataFrame:
    """Blank infinite values everywhere and non-positive values in price columns."""
    clean = market.replace([float("inf"), float("-inf")], float("nan"))
    for col in (c for c in _POSITIVE_COLUMNS if c in clean.columns):
        clean[col] = clean[col].where(clean[col] > 0)
    rejected = (market.notna() & clean.isna()).sum()
    for col, count in rejected[rejected > 0].items():
        logger.warning("load_data: %s: rejected %d invalid values", col, count)
    return clean


# ---------------------------------------------------------------------------
# Alpha Vantage — monthly LME / World Bank commodity prices
# (free tier: 25 req/day; function names match AV commodity API)
# ---------------------------------------------------------------------------

ALPHA_VANTAGE_COMMODITIES: dict[str, str] = {
    # ── Base metals (LME spot, monthly, World Bank source) ────────────────────
    "av_copper":           "COPPER",          # LME copper $/metric ton
    "av_aluminum":         "ALUMINUM",        # LME aluminum $/metric ton — substitute metal
    "av_zinc":             "ZINC",            # LME zinc $/metric ton — galvanising / construction
    "av_nickel":           "NICKEL",          # LME nickel $/metric ton — battery metals / co-mined
    "av_lead":             "LEAD",            # LME lead $/metric ton — battery / construction
    "av_tin":              "TIN",             # LME tin $/metric ton — solder / electronics
    # ── Bulk commodities ─────────────────────────────────────────────────────
    "av_iron_ore":         "IRON_ORE",        # Iron ore $/dry metric ton — steel/construction demand
    "av_coal":             "COAL",            # Australian thermal coal $/metric ton — smelter energy
    # ── Energy (monthly cross-check with FRED/yfinance) ──────────────────────
    "av_wti":              "CRUDE_OIL_WTI",   # WTI crude $/bbl
    "av_brent":            "CRUDE_OIL_BRENT", # Brent crude $/bbl
    "av_natural_gas":      "NATURAL_GAS",     # Henry Hub $/MMBtu
}

# ---------------------------------------------------------------------------
# EIA — electricity & energy data relevant to copper demand / cost
# (free API key; API v2 accepts these series IDs on its /seriesid/ route)
# ---------------------------------------------------------------------------

EIA_COPPER_SERIES: dict[str, str] = {
    # ── Industrial electricity consumption (primary Cu demand proxy) ──────────
    "eia_indl_elec_sales":  "ELEC.SALES.US-IND.M",   # US industrial electricity retail sales (M kWh, monthly)
    "eia_comm_elec_sales":  "ELEC.SALES.US-COM.M",   # US commercial electricity retail sales (M kWh)
    "eia_total_elec_sales": "ELEC.SALES.US-ALL.M",   # US total electricity retail sales (M kWh)
    "eia_total_elec_gen":   "ELEC.GEN.ALL-US-99.M",  # US total net electricity generation (k MWh)
    # ── Natural gas storage (weekly; energy cost / smelting signal) ──────────
    "eia_gas_storage":      "NG.NW2_EPG0_SWO_R48_BCF.W",  # Lower-48 nat gas storage (BCF, weekly)
    # ── Crude oil / petroleum supply signals ─────────────────────────────────
    "eia_crude_stocks":     "PET.WTTSTUS1.W",         # Weekly US total crude oil stocks (Mbbl)
    "eia_crude_prod":       "PET.WCRFPUS2.W",         # Weekly US crude oil production (Mb/d)
    "eia_refinery_util":    "PET.WPULEUS3.W",         # US refinery utilisation % (weekly)
}

# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def fetch_yfinance(
    tickers: Optional[dict[str, str]] = None,
    start: str = "2010-01-01",
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Download adjusted close prices from yfinance.

    Parameters
    ----------
    tickers:
        Mapping of {column_name: yfinance_ticker}.  Defaults to
        ``YFINANCE_TICKERS``.
    start:
        ISO date string for the start of the download window.
    end:
        ISO date string for the end of the window.  Defaults to today.

    Returns
    -------
    pd.DataFrame
        Daily close prices with column names from the ``tickers`` mapping.
    """
    if tickers is None:
        tickers = YFINANCE_TICKERS
    if end is None:
        end = date.today().isoformat()

    raw = yf.download(
        list(tickers.values()),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]

    # Rename columns
    rev = {v: k for k, v in tickers.items()}
    prices = prices.rename(columns=rev)

    # Copper is quoted in $/lb — convert to $/t (1 short ton = 2 204.62 lb)
    if "copper_price" in prices.columns:
        prices["copper_price"] = prices["copper_price"] * 2204.62

    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    logger.info("yfinance: downloaded %d rows for %d tickers", len(prices), len(tickers))
    return prices


def _mask_key(exc: Exception, key: str) -> str:
    """Return the text of *exc* with every occurrence of *key* masked.

    ``requests`` quotes the full URL, query string included, in its HTTP and
    connection errors, and a notebook saved with its output publishes whatever
    was logged.
    """
    text = str(exc)
    for form in {key, quote_plus(key)}:
        text = text.replace(form, "<redacted>")
    return text


def fetch_fred(
    series: Optional[dict[str, str]] = None,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    fred_api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Download macro series from FRED.

    Parameters
    ----------
    series:
        Mapping of {column_name: fred_series_id}.  Defaults to
        ``FRED_SERIES``.
    start:
        ISO date string.
    end:
        ISO date string.  Defaults to today.
    fred_api_key:
        FRED API key.  If *None* the function tries the environment variable
        ``FRED_API_KEY``.

    Returns
    -------
    pd.DataFrame
        Observations at their reference dates, except the revised series in
        ``FRED_VINTAGE_SERIES``, which come back as year-over-year growth indexed
        by the day it was known (see :func:`_yearly_growth`).  Empty, or without
        a column, for whatever could
        not be fetched.
    """
    import os

    if series is None:
        series = FRED_SERIES
    if end is None:
        end = date.today().isoformat()
    # ALFRED refuses a vintage date still in the future where it is kept.
    yesterday = (date.today() - timedelta(days=1)).isoformat()

    key = fred_api_key or os.environ.get("FRED_API_KEY")

    frames: dict[str, pd.Series] = {}
    if key:
        try:
            from fredapi import Fred
            fred = Fred(api_key=key)
            for col, sid in series.items():
                try:
                    if sid in FRED_VINTAGE_SERIES:
                        s = _yearly_growth(fred.get_series_all_releases(
                            sid, realtime_start=start, realtime_end=min(end, yesterday)))
                    else:
                        s = fred.get_series(sid, observation_start=start, observation_end=end)
                    s.name = col
                    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                    frames[col] = s
                    logger.info("FRED: fetched %s (%d obs)", sid, len(s))
                except Exception as exc:
                    logger.warning("FRED: could not fetch %s — %s", sid, _mask_key(exc, key))
        except ImportError:
            logger.warning("fredapi not installed; skipping FRED")

    if not key:
        logger.warning("No FRED API key — skipping FRED series")
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames.values(), axis=1, sort=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df


def _yearly_growth(releases: pd.DataFrame) -> pd.Series:
    """Year-over-year growth of a revised series, as it stood on each release day.

    ``releases`` is ALFRED's ``realtime_start``, ``date``, ``value`` rows.  Both
    months of each ratio come from the same vintage, so revisions and re-basing
    do not look like output.  Indexed by the business day after each release.
    """
    rows = releases.dropna(subset=["value"])
    vintage: dict[pd.Timestamp, float] = {}
    growth: dict[pd.Timestamp, float] = {}
    for released, group in rows.groupby("realtime_start", sort=True):
        vintage.update({pd.Timestamp(d): float(v) for d, v in zip(group["date"], group["value"])})
        newest = max(vintage)
        year_ago = newest - pd.DateOffset(years=1)
        if year_ago in vintage:
            known = pd.Timestamp(released) + pd.offsets.BDay(1)
            growth[known] = vintage[newest] / vintage[year_ago] - 1
    return pd.Series(growth, dtype=float)


def fetch_alpha_vantage(
    commodities: Optional[dict[str, str]] = None,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Download monthly commodity spot prices from Alpha Vantage.

    Uses the Alpha Vantage Physical Commodity API (COPPER, ALUMINUM, ZINC, …).
    Free tier allows 25 requests/day; all series are monthly.

    Parameters
    ----------
    commodities:
        Mapping of {column_name: av_function_name}.  Defaults to
        ``ALPHA_VANTAGE_COMMODITIES``.
    start:
        ISO date string for the earliest observation to keep.
    end:
        ISO date string for the latest observation.  Defaults to today.
    api_key:
        Alpha Vantage API key.  Falls back to ``ALPHA_VANTAGE_API_KEY``
        environment variable.  If absent, the function is skipped and an
        empty DataFrame is returned.

    Returns
    -------
    pd.DataFrame
        Monthly observations at their reference dates.
    """
    import os
    import time

    try:
        import requests
    except ImportError:
        logger.warning("requests not installed; skipping Alpha Vantage fetch")
        return pd.DataFrame()

    if commodities is None:
        commodities = ALPHA_VANTAGE_COMMODITIES
    if end is None:
        end = date.today().isoformat()

    key = api_key or os.environ.get("ALPHA_VANTAGE_API_KEY")
    if not key:
        logger.warning("No Alpha Vantage API key — skipping AV commodity fetch")
        return pd.DataFrame()

    base_url = "https://www.alphavantage.co/query"
    frames: dict[str, pd.Series] = {}

    for col, function in commodities.items():
        try:
            resp = requests.get(
                base_url,
                params={"function": function, "interval": "monthly", "apikey": key},
                timeout=15,
            )
            resp.raise_for_status()
            payload = resp.json()

            if "data" not in payload:
                logger.warning("AV %s: unexpected response — %s", function, list(payload.keys()))
                continue

            records = [
                (row["date"], float(row["value"]))
                for row in payload["data"]
                if row.get("value") not in (None, ".", "")
            ]
            if not records:
                logger.warning("AV %s: no usable records", function)
                continue

            idx, vals = zip(*records)
            s = pd.Series(vals, index=pd.DatetimeIndex(idx), name=col)
            s = s.sort_index()
            s = s.loc[start:end]
            frames[col] = s
            logger.info("AV: fetched %s (%d obs)", function, len(s))

            # Respect free-tier rate limit (5 req/min → 12 s between calls)
            time.sleep(12)

        except Exception as exc:
            logger.warning("AV: could not fetch %s — %s", function, _mask_key(exc, key))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames.values(), axis=1, sort=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df


def fetch_eia(
    series: Optional[dict[str, str]] = None,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Download energy / electricity series from the EIA API.

    Uses the EIA API v2 ``/seriesid/`` route.  Weekly and monthly series are
    both accepted.

    Parameters
    ----------
    series:
        Mapping of {column_name: eia_series_id}.  Defaults to
        ``EIA_COPPER_SERIES``.
    start:
        ISO date string for the earliest observation to keep.
    end:
        ISO date string for the latest observation.  Defaults to today.
    api_key:
        EIA API key (register free at https://www.eia.gov/opendata/).
        Falls back to ``EIA_API_KEY`` environment variable.  If absent,
        returns an empty DataFrame.

    Returns
    -------
    pd.DataFrame
        Observations at their reference dates.
    """
    import os

    try:
        import requests
    except ImportError:
        logger.warning("requests not installed; skipping EIA fetch")
        return pd.DataFrame()

    if series is None:
        series = EIA_COPPER_SERIES
    if end is None:
        end = date.today().isoformat()

    key = api_key or os.environ.get("EIA_API_KEY")
    if not key:
        logger.warning("No EIA API key — skipping EIA fetch")
        return pd.DataFrame()

    base_url = "https://api.eia.gov/v2/seriesid/"
    frames: dict[str, pd.Series] = {}

    for col, sid in series.items():
        try:
            resp = requests.get(base_url + sid, params={"api_key": key}, timeout=15)
            resp.raise_for_status()
            rows = resp.json().get("response", {}).get("data") or []

            records = []
            for row in rows:
                # Petroleum and gas routes name the figure "value"; the
                # electricity routes name it after the measure.
                value = next((row[k] for k in ("value", "sales", "generation")
                              if row.get(k) is not None), None)
                if value is not None:
                    records.append((pd.to_datetime(row["period"]), float(value)))

            if not records:
                logger.warning("EIA %s: no usable records", sid)
                continue

            idx, vals = zip(*sorted(records))
            s = pd.Series(list(vals), index=pd.DatetimeIndex(list(idx)), name=col)
            s = s.loc[start:end]
            frames[col] = s
            logger.info("EIA: fetched %s (%d obs)", sid, len(s))

        except Exception as exc:
            logger.warning("EIA: could not fetch %s — %s", sid, _mask_key(exc, key))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames.values(), axis=1, sort=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df


def fetch_metal_inventory(
    metal: str = "copper",
    exchange: str = "lme",
    start: str = "1990-01-01",
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Download physical-metal warehouse inventories from LME or SHFE.

    Uses ``akshare`` (free, no key) which scrapes EastMoney / SMM. Designed
    for the monthly model — output is daily and the caller resamples to
    month-end.

    Returns an empty DataFrame on any failure so the pipeline degrades
    gracefully when ``akshare`` is missing or the upstream is rate-limited.
    """
    try:
        import akshare as ak  # type: ignore
    except ImportError:
        logger.warning("akshare not installed; skipping %s %s inventory", exchange, metal)
        return pd.DataFrame()

    if end is None:
        end = date.today().isoformat()

    metal = metal.lower()
    exchange = exchange.lower()
    try:
        if exchange == "lme":
            raw = ak.futures_inventory_99(exchange="LME", symbol=metal.capitalize())
        elif exchange == "shfe":
            raw = ak.futures_inventory_em(symbol="铜")  # SHFE copper, name in CN
        else:
            logger.warning("Unknown inventory exchange '%s'", exchange)
            return pd.DataFrame()
    except Exception as exc:
        logger.warning("%s %s inventory fetch failed: %s", exchange, metal, exc)
        return pd.DataFrame()

    if raw is None or len(raw) == 0:
        return pd.DataFrame()

    # akshare returns a DataFrame with date and inventory columns; map
    # defensively because column names vary by version
    raw = raw.copy()
    date_col = next((c for c in raw.columns if "日期" in str(c) or str(c).lower() in {"date", "datetime"}), None)
    val_col = next((c for c in raw.columns if "库存" in str(c) or "inventory" in str(c).lower() or "stocks" in str(c).lower()), None)
    if date_col is None or val_col is None:
        logger.warning("%s inventory: could not infer date/value columns from %s", exchange, list(raw.columns))
        return pd.DataFrame()

    out = raw[[date_col, val_col]].rename(columns={date_col: "date", val_col: f"{exchange}_{metal}_inv"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).set_index("date").sort_index()
    out = out.loc[start:end]
    logger.info("%s %s inventory: %d obs", exchange, metal, len(out))
    return out


# COMEX copper futures month codes (Yahoo Finance contract symbols, e.g. HGZ25.CMX).
_COMEX_MONTH_CODES = {1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
                      7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z"}


def _comex_copper_symbol(year: int, month: int) -> str:
    """Yahoo Finance symbol for the COMEX copper (HG) contract of a delivery month."""
    return f"HG{_COMEX_MONTH_CODES[month]}{year % 100:02d}.CMX"


def _assemble_curve_basis(contracts: dict, tenor_months: int = 3) -> pd.DataFrame:
    """Build a front-vs-deferred copper basis from individual futures contracts.

    Pure (network-free) assembly logic.  For each date it picks the nearest
    not-yet-in-delivery contract (the *front*) and the nearest contract at least
    ``tenor_months`` further out (the *deferred*), both quoted on that date, and
    forms the curve-implied carry.

    Parameters
    ----------
    contracts:
        Mapping ``(year, month) -> pd.Series`` of close prices ($/lb) indexed by
        date, one entry per delivery month.
    tenor_months:
        Target tenor of the deferred leg (~3 months for a cash-to-3M proxy).

    Returns
    -------
    DataFrame with ``copper_cash_3m_spread`` ($/tonne) and ``copper_basis_pct``
    (``deferred/front - 1``), indexed by date.  Empty if no date carries both a
    front and a deferred quote.
    """
    deliveries = sorted(contracts.keys())
    empty = pd.DataFrame(columns=["copper_cash_3m_spread", "copper_basis_pct"])
    if not deliveries:
        return empty
    wide = pd.DataFrame({d: contracts[d] for d in deliveries}).sort_index()
    deliv_start = {d: pd.Timestamp(d[0], d[1], 1) for d in deliveries}

    rows = {}
    for ts, row in wide.iterrows():
        avail = [d for d in deliveries if pd.notna(row[d]) and deliv_start[d] > ts]
        if not avail:
            continue
        front = avail[0]                                    # nearest unexpired
        target = deliv_start[front] + pd.DateOffset(months=tenor_months)
        deferred = next((d for d in avail if deliv_start[d] >= target), None)
        if deferred is None or deferred == front:
            continue
        pf, pdef = float(row[front]), float(row[deferred])
        if pf <= 0:
            continue
        rows[ts] = ((pdef - pf) * 2204.62, pdef / pf - 1.0)   # $/lb -> $/t spread
    if not rows:
        return empty
    out = pd.DataFrame.from_dict(
        rows, orient="index", columns=["copper_cash_3m_spread", "copper_basis_pct"])
    out.index = pd.DatetimeIndex(out.index).tz_localize(None)
    return out.sort_index()


def fetch_comex_copper_basis(
    start: str = "2010-01-01",
    end: Optional[str] = None,
    tenor_months: int = 3,
) -> pd.DataFrame:
    """Real COMEX copper futures-curve basis (front vs ~3-month-deferred HG).

    Assembles a genuine traded carry from individual COMEX copper contracts on
    Yahoo Finance.  IMPORTANT: Yahoo serves only a shallow window of per-contract
    history (often a few weeks per contract), so in practice this populates only
    the recent period.  Returns an empty DataFrame on any failure.
    """
    if end is None:
        end = date.today().isoformat()
    try:
        sy, ey = int(str(start)[:4]), int(str(end)[:4])
    except Exception:
        sy, ey = 2010, date.today().year
    symbols = {}
    for yr in range(sy, ey + 2):                 # +1y ahead for the live curve
        for mo in range(1, 13):
            symbols[_comex_copper_symbol(yr, mo)] = (yr, mo)
    try:
        raw = yf.download(list(symbols), start=start, end=end,
                          auto_adjust=False, progress=False)
    except Exception as exc:
        logger.warning("COMEX copper curve download failed: %s", exc)
        return pd.DataFrame(columns=["copper_cash_3m_spread", "copper_basis_pct"])
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=["copper_cash_3m_spread", "copper_basis_pct"])
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    contracts = {}
    for sym, deliv in symbols.items():
        if sym in close.columns:
            s = close[sym].dropna()
            if len(s):
                contracts[deliv] = s
    basis = _assemble_curve_basis(contracts, tenor_months=tenor_months)
    if len(basis):
        basis = basis.loc[start:end]
        logger.info("COMEX copper basis: %d dates assembled from %d contracts with data",
                    len(basis), len(contracts))
    return basis


def fetch_lme_cash_3m(
    start: str = "2010-01-01",
    end: Optional[str] = None,
    csv_path: Optional[str] = None,
    try_comex: bool = True,
    tenor_months: int = 3,
) -> pd.DataFrame:
    """LME copper cash-to-3-month term structure (the futures *basis*).

    Returns two daily columns:
      - ``copper_cash_3m_spread`` : 3-month minus cash price ($/tonne). Positive
        => contango; negative => backwardation (physical tightness / low stocks).
      - ``copper_basis_pct``      : that spread as a fraction of cash — the
        curve's own implied return to the 3-month point, and the input to
        :class:`src.models.FuturesBasisBenchmark`.

    Resolution order:
      1. ``csv_path`` — a user-supplied CSV with a date index and ``cash`` +
         ``three_month`` (aliases ``spot`` / ``p3m`` / ``3m``) columns.  Use
         this to drop in a real licensed LME feed.
      2. COMEX futures-curve basis (``try_comex``) — a *real* traded carry from
         individual COMEX copper (HG) contracts via :func:`fetch_comex_copper_basis`.
         Yahoo serves only a shallow window of per-contract history, so this
         usually populates the recent period only.

    With neither, the result is empty.  A free deep-history copper
    cash-and-3-month curve is not publicly available, so a historical backtest of
    the basis needs ``csv_path`` (a licensed feed).

    Parameters
    ----------
    start, end:
        ISO date window.  ``end`` defaults to today.
    csv_path:
        Optional path to a real cash / 3-month CSV (see above).
    try_comex:
        If True (default), attempt the COMEX futures-curve basis.  Set False to
        skip the network call.
    tenor_months:
        Deferred-leg tenor for the COMEX curve basis (~3 months).
    """
    if end is None:
        end = date.today().isoformat()

    # 1) Real data drop-in -------------------------------------------------
    if csv_path:
        try:
            raw = pd.read_csv(csv_path, parse_dates=[0], index_col=0).sort_index()
            lc = {str(c).lower(): c for c in raw.columns}
            cash_col = next((lc[k] for k in ("cash", "spot") if k in lc), None)
            p3m_col = next((lc[k] for k in ("three_month", "p3m", "3m", "month3") if k in lc), None)
            if cash_col is not None and p3m_col is not None:
                cash = raw[cash_col].astype(float)
                p3m = raw[p3m_col].astype(float)
                usable = (cash > 0) & (p3m > 0) & (cash < float("inf")) & (p3m < float("inf"))
                if not usable.all():
                    logger.warning("LME cash-3M: dropping %d rows with no positive price",
                                   int((~usable).sum()))
                    cash, p3m = cash[usable], p3m[usable]
                out = pd.DataFrame({
                    "copper_cash_3m_spread": p3m - cash,
                    "copper_basis_pct": (p3m - cash) / cash,
                })
                out.index = pd.DatetimeIndex(out.index).tz_localize(None)
                out = out.loc[start:end]
                logger.info("LME cash-3M: loaded %d rows from %s", len(out), csv_path)
                return out
            logger.warning("LME cash-3M CSV %s lacks cash/three_month columns; "
                           "falling back", csv_path)
        except Exception as exc:
            logger.warning("LME cash-3M CSV load failed (%s); falling back", exc)

    # 2) Real COMEX futures-curve basis (front vs ~3-month-deferred HG) -----
    if try_comex:
        try:
            comex = fetch_comex_copper_basis(start, end, tenor_months=tenor_months)
            if comex is not None and int(comex["copper_basis_pct"].notna().sum()) >= 5:
                logger.info("Copper basis: using real COMEX futures curve (%d dates)", len(comex))
                return comex
            logger.warning("COMEX copper basis unavailable or too shallow")
        except Exception as exc:
            logger.warning("COMEX copper basis failed (%s)", exc)

    logger.warning("Copper basis: no real feed available; leaving it out. "
                   "Pass csv_path / lme_basis_csv for one.")
    return pd.DataFrame()


def fetch_chile_copper_exports(
    start: str = "1990-01-01",
    end: Optional[str] = None,
    bcch_api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Download Chilean copper export volume from Banco Central de Chile.

    Uses the BCCh SieteRest web service (free with registration). Returns an
    empty DataFrame if the key is missing or the upstream is unreachable.
    """
    import os

    try:
        import requests
    except ImportError:
        logger.warning("requests not installed; skipping BCCh fetch")
        return pd.DataFrame()

    key = bcch_api_key or os.environ.get("BCCH_API_KEY")
    if not key:
        logger.info("No BCCh API key — skipping Chile copper export fetch")
        return pd.DataFrame()

    if end is None:
        end = date.today().isoformat()

    # Series F019.PEC.MIN.M.M = monthly copper export volumes (USD millions)
    base_url = "https://si3.bcentral.cl/SieteRestWS/SieteRestWS.ashx"
    params = {
        "user": "",  # BCCh requires user/pass; placeholder, override via key
        "pass": key,
        "function": "GetSeries",
        "timeseries": "F019.PEC.MIN.M.M",
        "firstdate": start,
        "lastdate": end,
    }
    try:
        resp = requests.get(base_url, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning("BCCh fetch failed: %s", _mask_key(exc, key))
        return pd.DataFrame()

    obs = payload.get("Series", {}).get("Obs") or []
    if not obs:
        logger.warning("BCCh returned no observations")
        return pd.DataFrame()

    records = []
    for o in obs:
        try:
            dt = pd.to_datetime(o["indexDateString"], dayfirst=True, errors="coerce")
            v = float(o["value"])
            if pd.notna(dt):
                records.append((dt, v))
        except (KeyError, TypeError, ValueError):
            continue

    if not records:
        return pd.DataFrame()

    s = pd.Series(dict(records), name="chile_cu_exports").sort_index()
    return s.to_frame()


def load_data(
    start: str = "2010-01-01",
    end: Optional[str] = None,
    fred_api_key: Optional[str] = None,
    include_cot: bool = True,
    nasdaq_api_key: Optional[str] = None,
    alpha_vantage_api_key: Optional[str] = None,
    eia_api_key: Optional[str] = None,
    freq: str = "B",
    bcch_api_key: Optional[str] = None,
    include_lme_inventory: bool = False,
    include_shfe_inventory: bool = False,
    include_chile_supply: bool = False,
    include_lme_basis: bool = False,
    lme_basis_csv: Optional[str] = None,
    monthly_agg_overrides: Optional[dict[str, str]] = None,
    min_rows: Optional[int] = None,
    holdout_rows: int = 0,
    return_live: bool = False,
    lme_basis_try_comex: bool = False,
) -> pd.DataFrame:
    """Fetch the inputs and place each on the rows where it is taken to be known.

    Parameters
    ----------
    start:
        First row (ISO date).
    end:
        Data are taken from before this date.  Defaults to now; a session still
        trading is not a row.
    fred_api_key, alpha_vantage_api_key, eia_api_key:
        Keys for those sources; each is skipped without one (FRED also reads
        ``FRED_API_KEY``).
    include_cot:
        Add CFTC copper positioning (daily only, no key needed).
    nasdaq_api_key:
        Ignored: positioning now comes from the CFTC directly.  Still accepted so
        saved notebooks keep running.
    min_rows:
        Stop with an error below this many rows (default 252 daily, 60 monthly).

    Returns
    -------
    pd.DataFrame
        One row per copper trading day, or per complete month.

    holdout_rows:
        Final rows with no say in which inputs are kept.  A comparison passes
        its holdout plus the longest horizon, which fixes the columns at the
        training cutoff.  Zero chooses the inputs for the latest row.  The
        cutoff row's date is ``df.attrs["training_cutoff"]``.
    return_live:
        Also return a second frame from the same download whose inputs are
        chosen at the latest row, for forecasting from that date.
    lme_basis_try_comex:
        Without a usable basis CSV, build the basis from the COMEX curve.

    Raises
    ------
    ValueError
        If the copper price is missing or lacks the last completed session, or
        there are too few rows.
    """
    if freq not in {"B", "M"}:
        raise ValueError(f"freq must be 'B' (business-daily) or 'M' (monthly); got {freq!r}")
    expected = expected_session(end)
    # Yahoo's end is exclusive and defaults to the computer's date, which can
    # still be the date of a session that has closed.
    price_end = end or (expected + pd.Timedelta(days=1)).date().isoformat()
    # Early observations so the first rows already have a released value.
    warmup = (pd.Timestamp(start) - pd.DateOffset(months=4)).date().isoformat()

    market = fetch_yfinance(start=start, end=price_end)
    market = _valid_prices(market.loc[market.index <= expected].sort_index())
    if "copper_price" not in market.columns or market["copper_price"].dropna().empty:
        raise ValueError("load_data: no copper price from Yahoo (HG=F)")
    copper = market["copper_price"].dropna()
    calendar = copper.index
    _log_series("copper_price", copper)
    if calendar[-1] < expected:
        raise ValueError(
            f"load_data: copper price ends {calendar[-1]:%Y-%m-%d}, before the last "
            f"completed session {expected:%Y-%m-%d}")

    sources = [fetch_fred(start=warmup, end=end, fred_api_key=fred_api_key)]
    if alpha_vantage_api_key:
        sources.append(fetch_alpha_vantage(start=warmup, end=end, api_key=alpha_vantage_api_key))
    if eia_api_key:
        sources.append(fetch_eia(start=warmup, end=end, api_key=eia_api_key))
    if include_lme_basis:
        sources.append(fetch_lme_cash_3m(start=start, end=price_end, csv_path=lme_basis_csv,
                                         try_comex=lme_basis_try_comex))
    if freq == "M":
        for wanted, exchange in ((include_lme_inventory, "lme"), (include_shfe_inventory, "shfe")):
            if wanted:
                sources.append(fetch_metal_inventory(
                    metal="copper", exchange=exchange, start=warmup, end=end))
        if include_chile_supply:
            sources.append(fetch_chile_copper_exports(
                start=warmup, end=end, bcch_api_key=bcch_api_key))

    # Daily frame on copper's trading days.  A market gap is bridged for up to a
    # week; the target itself is never filled.
    filled = market.ffill(limit=5)
    columns: dict[str, pd.Series] = {"copper_price": copper}
    inputs = [(col, market[col], filled[col]) for col in market.columns if col != "copper_price"]
    for frame in sources:
        inputs += [(col, frame[col], None) for col in frame.columns]

    # Rows after the cutoff have no say in which inputs are kept.
    rows = calendar
    if freq == "M":
        # A month is complete once no session of it remains.
        following = _next_session(expected)
        rows = calendar[calendar + pd.offsets.MonthEnd(0) < following]
        rows = rows[~rows.to_period("M").duplicated(keep="last")]
    if not 0 <= holdout_rows < len(rows):
        raise ValueError(f"load_data: holdout_rows must be below the {len(rows)} rows")
    cutoff = rows[-1 - holdout_rows]
    # The row a forecast starts from; in monthly mode the running month is not one.
    latest = rows[-1]
    live = dict(columns)

    for col, raw, on_market_days in inputs:
        observations = raw.replace([float("inf"), float("-inf")], float("nan")).dropna().sort_index()
        released = _as_released(observations.rename(col), PUBLICATION_LAGS.get(col, 0))
        released = released.loc[:calendar[-1]]
        _log_series(col, observations)
        if on_market_days is not None:
            values = on_market_days.loc[calendar]
        else:
            values = _on_rows(released, calendar)
        problem = _input_problem(released.loc[:cutoff], values.loc[:cutoff])
        if problem:
            logger.warning("load_data: leaving out %s (%s)", col, problem)
        else:
            columns[col] = values
            if pd.isna(values.loc[latest]):
                logger.warning(
                    "load_data: %s: kept at the training cutoff but blank on the latest row "
                    "(last observation %s)", col, f"{observations.index[-1]:%Y-%m-%d}")
        if return_live and not _input_problem(released.loc[:latest], values.loc[:latest]):
            live[col] = values

    if include_cot and freq == "B":
        from src.cot_data import align_cot_to_daily, fetch_cot_data
        cot = fetch_cot_data(start=warmup, end=end)
        if cot.empty:
            logger.warning("load_data: leaving out positioning (no observations)")
        else:
            _log_series("positioning", cot["noncommercial_net"])
            aligned = align_cot_to_daily(cot, calendar)
            # Raw data, not a model feature, so earlier rows may be blank.
            public = cot["published"][cot["published"] < calendar[-1]]
            if public.empty:
                logger.warning(
                    "load_data: leaving out positioning (none published by the last row)")
            elif (calendar[-1] - public.max()).days > _MAX_AGE_DAYS["weekly"]:
                logger.warning("load_data: leaving out positioning (ended: last release %s)",
                               f"{public.max():%Y-%m-%d}")
            else:
                for col in aligned.columns:
                    columns[col] = live[col] = aligned[col]

    def assemble(chosen: dict[str, pd.Series]) -> pd.DataFrame:
        frame = pd.DataFrame(chosen, index=calendar)
        if freq != "M":
            return frame
        monthly = _resample_to_month_end(frame, overrides=monthly_agg_overrides)
        # The aggregation skips blanks, which would bring back an input that
        # was already out of date on the month's last row.
        closing = frame.groupby(frame.index.to_period("M")).tail(1)
        closing.index = closing.index + pd.offsets.MonthEnd(0)
        monthly = monthly.where(closing.reindex(monthly.index).notna())
        return monthly.loc[monthly.index < following].dropna(subset=["copper_price"])

    df = assemble(columns)

    minimum = _MIN_ROWS[freq] if min_rows is None else min_rows
    if len(df) < minimum:
        raise ValueError(f"load_data: {len(df)} rows, fewer than the minimum of {minimum}")

    logger.info("Combined dataset (%s): %d rows × %d columns, %s to %s",
                freq, *df.shape, df.index[0].date(), df.index[-1].date())
    df.attrs["training_cutoff"] = cutoff + pd.offsets.MonthEnd(0) if freq == "M" else cutoff
    return (df, assemble(live)) if return_live else df


def _log_series(name: str, observations: pd.Series) -> None:
    last = f"{observations.index[-1]:%Y-%m-%d}" if len(observations) else "never"
    logger.info("load_data: %s: %d rows, last %s", name, len(observations), last)
