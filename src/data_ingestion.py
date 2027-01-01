"""
data_ingestion.py
=================
Downloads and harmonises raw price / macro data from:
  - yfinance  (copper futures & spot ETF, base metals, copper miners, steel
               producers, energy, currencies, equity indices, interest rates,
               broad commodities, construction/industrial demand proxies,
               energy-transition plays, and shipping / dry-bulk freight)
  - FRED API  (industrial production, capacity utilisation, construction,
               manufacturing orders, monetary policy, credit conditions,
               inflation, trade, labour market, and commodity spot prices)

The ``load_data`` entry point supports two output frequencies:
  - ``freq="B"`` (default) — daily business-day calendar, backwards-compatible
  - ``freq="M"`` — month-end calendar with rule-based aggregation
    (last for prices/FX/equities/futures, mean for yields/spreads/rates,
    pass-through for already-monthly macro series)
"""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from typing import Optional
from urllib.parse import quote_plus

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ticker map
# ---------------------------------------------------------------------------

YFINANCE_TICKERS: dict[str, str] = {
    # ── Target ───────────────────────────────────────────────────────────────
    "copper_price":        "HG=F",        # COMEX copper front-month ($/lb → $/t)

    # ── Precious metals (futures) ─────────────────────────────────────────────
    "gold":                "GC=F",        # Gold futures ($/oz) — safe-haven / USD proxy
    "silver":              "SI=F",        # Silver futures — industrial + safe-haven
    "platinum":            "PL=F",        # Platinum futures — auto catalysts / industrial
    "palladium":           "PA=F",        # Palladium futures — auto / supply-constrained

    # ── Base metals (futures & ETFs) ─────────────────────────────────────────
    "aluminium":           "ALI=F",       # CME Aluminium futures ($/t) — substitute metal
    "base_metals_etf":     "DBB",         # Invesco DB Base Metals ETF (Al + Zn + Cu basket)
    "copper_etf":          "CPER",        # US Copper Index Fund (spot Cu exposure)
    "rare_earth":          "REMX",        # VanEck Rare Earth/Strategic Metals ETF

    # ── Copper miners & diversified miners ───────────────────────────────────
    "copper_miners_etf":   "COPX",        # Global X Copper Miners ETF (pure-play)
    "metals_mining_etf":   "XME",         # SPDR S&P Metals & Mining ETF (broad)
    "global_miners_etf":   "PICK",        # iShares MSCI Global Metals & Mining ETF
    "fcx":                 "FCX",         # Freeport-McMoRan — world's largest public Cu miner
    "scco":                "SCCO",        # Southern Copper Corp (Peru / Mexico operations)
    "bhp":                 "BHP",         # BHP Group — Olympic Dam + Escondida
    "rio":                 "RIO",         # Rio Tinto — Kennecott + Oyu Tolgoi
    "vale":                "VALE",        # Vale S.A. — Cu + Ni (Brazil / global)
    "teck":                "TECK",        # Teck Resources — QB2 (Canada/Chile)
    "glencore":            "GLNCY",       # Glencore ADR — major Cu trader & miner
    "anglo_american":      "NGLOY",       # Anglo American ADR — Los Bronces, Collahuasi
    "antofagasta":         "ANFGF",       # Antofagasta plc OTC — pure-play Cu, Chile
    "ivanhoe":             "IVN.TO",      # Ivanhoe Mines — Kamoa-Kakula (DRC)
    "first_quantum":       "FM.TO",       # First Quantum Minerals — Cobre Panama
    "lundin":              "LUNMF",       # Lundin Mining OTC — Chapada, Candelaria
    "ero_copper":          "ERO",         # Ero Copper Corp — Brazil

    # ── Steel & iron-ore complex (downstream Cu demand signal) ───────────────
    "us_steel":            "X",           # US Steel Corp
    "nucor":               "NUE",         # Nucor — largest US electric-arc steelmaker
    "cleveland_cliffs":    "CLF",         # Cleveland-Cliffs — US steel + iron ore
    "arcelormittal":       "MT",          # ArcelorMittal — global steel benchmark
    "ternium":             "TX",          # Ternium — Latin America steel (overlaps Cu regions)

    # ── Aluminium producers (substitute metal / energy cost signal) ──────────
    "alcoa":               "AA",          # Alcoa Corporation

    # ── Gold miners (risk-off / miner sentiment) ─────────────────────────────
    "gold_miners_etf":     "GDX",         # VanEck Gold Miners ETF
    "silver_etf":          "SLV",         # iShares Silver Trust

    # ── Energy (input costs for mining & smelting) ───────────────────────────
    "oil_wti":             "CL=F",        # WTI crude front-month ($/bbl)
    "oil_brent":           "BZ=F",        # Brent crude ($/bbl) — global benchmark
    "nat_gas":             "NG=F",        # Henry Hub natural gas — smelter energy cost
    "heating_oil":         "HO=F",        # Heating oil / diesel — mining fleet fuel
    "coal_arch":           "ARCH",        # Arch Resources — metallurgical coal
    "coal_btu":            "BTU",         # Peabody Energy — thermal + met coal
    "coal_amr":            "AMR",         # Alpha Metallurgical — hard coking coal (steel)

    # ── Currencies — major ────────────────────────────────────────────────────
    "dxy":                 "DX-Y.NYB",   # US Dollar Index (ICE) — primary Cu price driver
    "eur_usd":             "EURUSD=X",   # Euro / USD
    "gbp_usd":             "GBPUSD=X",   # British Pound / USD
    "usd_jpy":             "USDJPY=X",   # USD / Japanese Yen — risk-on/off sentiment
    "usd_chf":             "USDCHF=X",   # USD / Swiss Franc — safe-haven proxy

    # ── Currencies — commodity & EM (supply-country & consumer-country FX) ───
    "aud_usd":             "AUDUSD=X",   # Australian Dollar — major Cu & Au exporter
    "nzd_usd":             "NZDUSD=X",   # New Zealand Dollar — commodity currency
    "usd_cad":             "USDCAD=X",   # USD / Canadian Dollar — Teck, resources
    "usd_cny":             "USDCNY=X",   # USD / Chinese Renminbi — #1 Cu consumer
    "usd_cnh":             "USDCNH=X",   # USD / Offshore CNH — market-rate CNY
    "usd_clp":             "USDCLP=X",   # USD / Chilean Peso — #1 Cu-producing nation
    "usd_pen":             "USDPEN=X",   # USD / Peruvian Sol — #2 Cu-producing nation
    "usd_zar":             "USDZAR=X",   # USD / South African Rand — mining economy
    "usd_brl":             "USDBRL=X",   # USD / Brazilian Real — Vale, mining
    "usd_mxn":             "USDMXN=X",  # USD / Mexican Peso — SCCO operations
    "usd_nok":             "USDNOK=X",  # USD / Norwegian Krone — oil/commodity proxy
    "usd_rub":             "USDRUB=X",  # USD / Russian Ruble — Norilsk Nickel signal

    # ── Equity indices — global demand ────────────────────────────────────────
    "sp500":               "^GSPC",       # S&P 500 — US economic health
    "nasdaq":              "^IXIC",       # Nasdaq Composite — risk appetite
    "shanghai":            "000001.SS",   # Shanghai Composite — China demand signal
    "hang_seng":           "^HSI",        # Hang Seng — HK/China financial proxy
    "ftse":                "^FTSE",       # FTSE 100 — UK + major miners (BHP, RIO, GLEN)
    "dax":                 "^GDAXI",      # DAX — German industrial demand
    "nikkei":              "^N225",       # Nikkei 225 — Japan industrial demand
    "em_etf":              "EEM",         # iShares MSCI Emerging Markets ETF
    "china_etf":           "FXI",         # iShares China Large-Cap ETF
    "latam_etf":           "ILF",         # iShares Latin America 40 ETF (CL, PE, BR)

    # ── Volatility / risk sentiment ───────────────────────────────────────────
    "vix":                 "^VIX",        # CBOE VIX — near-term market fear gauge
    "vix_3m":              "^VIX3M",      # 3-Month VIX — term structure of fear

    # ── Interest rates (Treasury yields) ─────────────────────────────────────
    "t3m_yield":           "^IRX",        # 3-Month T-Bill yield
    "t5y_yield":           "^FVX",        # 5-Year Treasury yield
    "t10y_yield":          "^TNX",        # 10-Year Treasury yield — global benchmark
    "t30y_yield":          "^TYX",        # 30-Year Treasury yield

    # ── Broad commodity indices ───────────────────────────────────────────────
    "commodity_idx":       "DBC",         # Invesco DB Commodity Index
    "gsci_etf":            "GSG",         # iShares S&P GSCI Commodity Index ETF
    "lumber":              "LBS=F",       # Lumber futures — construction activity
    "wheat":               "ZW=F",        # Wheat futures — agri / energy cost linkage
    "corn":                "ZC=F",        # Corn futures — ethanol / energy linkage

    # ── Construction & infrastructure demand ─────────────────────────────────
    "homebuilders_etf":    "XHB",         # SPDR S&P Homebuilders ETF — wiring & plumbing
    "construction_etf":    "PKB",         # Invesco Building & Construction ETF
    "caterpillar":         "CAT",         # Caterpillar — mining & construction equipment

    # ── Industrials (electrical & manufacturing Cu demand) ───────────────────
    "industrials_etf":     "XLI",         # Industrial Select Sector SPDR ETF

    # ── Energy transition (structural long-run Cu demand driver) ─────────────
    "clean_energy_etf":    "ICLN",        # iShares Global Clean Energy ETF
    "lithium_etf":         "LIT",         # Global X Lithium & Battery Tech ETF
    "solar_etf":           "TAN",         # Invesco Solar ETF
    "tesla":               "TSLA",        # Tesla — EV Cu intensity bellwether

    # ── Shipping & dry-bulk freight ───────────────────────────────────────────
    "dry_bulk_etf":        "BDRY",        # Breakwave Dry Bulk Shipping ETF (BDI proxy)
    "star_bulk":           "SBLK",        # Star Bulk Carriers — Capesize dry bulk
    "golden_ocean":        "GOGL",        # Golden Ocean Group — Capesize dry bulk
    "genco":               "GNK",         # Genco Shipping & Trading — dry bulk
    "eagle_bulk":          "EGLE",        # Eagle Bulk Shipping — Supramax dry bulk
    "diana_shipping":      "DSX",         # Diana Shipping — dry bulk
    "safe_bulkers":        "SB",          # Safe Bulkers — Panamax dry bulk
    "zim":                 "ZIM",         # ZIM Integrated Shipping — container
    "matson":              "MATX",        # Matson — Trans-Pacific container (US↔China)

    # ── Additional miners, royalty & streaming ────────────────────────────────
    "newmont":             "NEM",         # Newmont Corp — world's largest gold miner, Cu by-product
    "wheaton":             "WPM",         # Wheaton Precious Metals — Cu/Au/Ag streaming royalties
    "franco_nevada":       "FNV",         # Franco-Nevada — diversified royalty/streaming
    "norilsk":             "NILSY",       # Norilsk Nickel ADR — world's #1 Ni + major Cu producer
    "kinross":             "KGC",         # Kinross Gold — Cu+Au operations (Americas/Africa)
    "agnico":              "AEM",         # Agnico Eagle — gold+copper miner

    # ── Steel ─────────────────────────────────────────────────────────────────
    "steel_etf":           "SLX",         # VanEck Steel ETF — pure-play steel industry

    # ── Uranium / nuclear (long-run Cu grid demand) ───────────────────────────
    "uranium_etf":         "URA",         # Global X Uranium ETF — nuclear energy transition
    "uranium_miners":      "URNM",        # Sprott Uranium Miners ETF

    # ── Broad commodity ───────────────────────────────────────────────────────
    "commodity_broad2":    "PDBC",        # Invesco Optimum Yield Diversified Commodity ETF
}

# ---------------------------------------------------------------------------
# Monthly aggregation rules
# ---------------------------------------------------------------------------
# When ``load_data(freq="M")`` is requested, daily series are resampled to
# month-end. Most price-like columns take the last value of the month; rate
# and spread columns take the monthly mean. Macro series that already arrive
# at monthly frequency pass through (their value is preserved by ``last``).

MONTHLY_AGG_MEAN: set[str] = {
    # FRED yields, spreads, rates — mean smooths thin-day spikes
    "real_yield_10y", "real_yield_5y",
    "inflation_be_10y", "inflation_be_5y",
    "yield_spread_10y2y", "yield_spread_10y3m",
    "fed_funds_rate",
    "hy_oas", "ig_oas",
    "fin_conditions",
    # yfinance Treasury-yield proxies (noisy intraday)
    "t3m_yield", "t5y_yield", "t10y_yield", "t30y_yield",
    # VIX-family — mean better captures the regime than the last day
    "vix", "vix_3m",
}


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


def _bd_lag_to_months(lag_bd: int) -> int:
    """Convert a business-day publication lag to whole months (rounded up)."""
    if lag_bd <= 0:
        return 0
    return max(1, math.ceil(lag_bd / 21))


# ---------------------------------------------------------------------------
# FRED publication lags
# ---------------------------------------------------------------------------
# Maps each FRED series column name → number of *business days* to shift
# the data forward before forward-filling to daily.  This prevents
# look-ahead bias: a monthly series released ~30 business days after the
# reference period must be shifted so models only see it after release.
#
# Categories:
#   Monthly (≈ 30 BD lag) : INDPRO, CPI, TCU, unemployment, housing etc.
#   Weekly  (≈  5 BD lag) : NFCI, EIA natural-gas/crude stocks.
#   Daily   (   0 BD lag) : Breakeven yields, credit spreads, TIPS yields.
FRED_PUBLICATION_LAGS: dict[str, int] = {
    # Monthly releases — typically published 2–6 weeks after reference month
    "indpro":              30,
    "indpro_mfg":          30,
    "capacity_util":       30,
    "capacity_util_mfg":   30,
    "housing_starts":      30,
    "building_permits":    30,
    "construction_spend":  35,
    "res_construction":    35,
    "mfg_employment":      5,    # released with NFP (~first Friday, ~5 BD lag)
    "mfg_new_orders":      35,
    "mfg_unfilled_orders": 35,
    "durable_goods":       25,
    "auto_sales":          5,
    "us_m2":               30,
    "unemployment":        5,    # released with NFP
    "nonfarm_payrolls":    5,
    "labor_force_part":    5,
    "cpi":                 15,
    "core_cpi":            15,
    "ppi_all":             15,
    "ppi_metals":          15,
    "core_pce":            30,
    "retail_sales":        15,
    "consumer_sentiment":  10,
    "inventory_sales":     45,
    "trade_balance":       35,
    "china_mfg_prod":      45,
    "china_pmi_nbs":        2,    # NBS releases on the last day of the reference month
    "copper_lme_monthly":  30,
    # Weekly releases — typically published ~5 BD after reference week
    "fin_conditions":      5,    # NFCI
    "eia_gas_storage":     5,
    "eia_crude_stocks":    5,
    "eia_crude_prod":      5,
    "eia_refinery_util":   5,
    # EIA monthly electricity series
    "eia_indl_elec_sales": 45,
    "eia_comm_elec_sales": 45,
    "eia_total_elec_sales":45,
    "eia_total_elec_gen":  45,
    # Alpha Vantage monthly (LME World Bank)
    "av_copper":           45,
    "av_aluminum":         45,
    "av_zinc":             45,
    "av_nickel":           45,
    "av_lead":             45,
    "av_tin":              45,
    "av_iron_ore":         45,
    "av_coal":             45,
    "av_wti":              45,
    "av_brent":            45,
    "av_natural_gas":      45,
}
# All other series not listed above are treated as daily (lag = 0).


FRED_SERIES: dict[str, str] = {
    # ── US Industrial Activity ────────────────────────────────────────────────
    "indpro":              "INDPRO",          # Industrial Production Index (total)
    "indpro_mfg":          "IPMAN",           # Industrial Production: Manufacturing
    "capacity_util":       "TCU",             # Total Industry Capacity Utilization (%)
    "capacity_util_mfg":   "MCUMFNS",         # Manufacturing Capacity Utilization (%)

    # ── Construction & Real Estate (wiring, plumbing, HVAC = Cu demand) ──────
    "housing_starts":      "HOUST",           # Total Housing Starts (1000s of units)
    "building_permits":    "PERMIT",          # New Private Housing Permits
    "construction_spend":  "TTLCONS",         # Total Construction Spending ($mn)
    "res_construction":    "TLRESCONS",       # Residential Construction Spending ($mn)

    # ── Manufacturing / Orders ────────────────────────────────────────────────
    "mfg_employment":      "MANEMP",          # Manufacturing Employees (000s)
    "mfg_new_orders":      "AMTMNO",          # Manufacturers' New Orders: Total ($mn)
    "mfg_unfilled_orders": "AMTMUO",          # Manufacturers' Unfilled Orders ($mn)
    "durable_goods":       "DGORDER",         # Durable Goods New Orders ($mn)

    # ── Automotive (major Cu consumer — ~1.5 kg/ICE, ~4 kg/EV) ──────────────
    "auto_sales":          "TOTALSA",         # Total Vehicle Sales (million SAAR)

    # ── Monetary Policy & Money Supply ───────────────────────────────────────
    "fed_funds_rate":      "FEDFUNDS",        # Federal Funds Effective Rate (%)
    "us_m2":               "M2SL",            # M2 Money Supply ($ billions)

    # ── Yields & Real Rates ───────────────────────────────────────────────────
    "real_yield_10y":      "DFII10",          # 10Y TIPS Real Yield (%)
    "real_yield_5y":       "DFII5",           # 5Y TIPS Real Yield (%)
    "inflation_be_10y":    "T10YIE",          # 10Y Inflation Breakeven (%)
    "inflation_be_5y":     "T5YIE",           # 5Y Inflation Breakeven (%)
    "yield_spread_10y2y":  "T10Y2Y",          # 10Y–2Y Treasury Spread (yield curve)
    "yield_spread_10y3m":  "T10Y3M",          # 10Y–3M Treasury Spread

    # ── Credit Conditions ─────────────────────────────────────────────────────
    "hy_oas":              "BAMLH0A0HYM2",    # ICE BofA High Yield OAS (credit stress)
    "ig_oas":              "BAMLC0A0CM",      # ICE BofA Investment Grade OAS
    "fin_conditions":      "NFCI",            # Chicago Fed National Financial Conditions Index

    # ── Inflation / Prices ────────────────────────────────────────────────────
    "cpi":                 "CPIAUCSL",        # CPI All Urban Consumers (SA)
    "core_cpi":            "CPILFESL",        # Core CPI ex Food & Energy
    "ppi_all":             "PPIACO",          # PPI All Commodities
    "ppi_metals":          "PPICMM",          # PPI Metals & Metal Products
    "core_pce":            "PCEPILFE",        # Core PCE Deflator

    # ── Trade & USD ───────────────────────────────────────────────────────────
    "trade_balance":       "BOPGSTB",         # Trade Balance: Goods & Services ($bn)
    "usd_broad_index":     "DTWEXBGS",        # Trade Weighted USD Broad Index

    # ── Labour Market ─────────────────────────────────────────────────────────
    "unemployment":        "UNRATE",          # US Unemployment Rate (%)
    "nonfarm_payrolls":    "PAYEMS",          # Nonfarm Payrolls (000s)
    "labor_force_part":    "CIVPART",         # Civilian Labor Force Participation Rate (%)

    # ── Consumer Demand ───────────────────────────────────────────────────────
    "retail_sales":        "RSXFS",           # Advance Retail Sales ex Food Services ($mn)
    "consumer_sentiment":  "UMCSENT",         # U of Michigan Consumer Sentiment Index

    # ── Inventories ───────────────────────────────────────────────────────────
    "inventory_sales":     "ISRATIO",         # Total Business Inventory-to-Sales Ratio

    # ── Energy Spot Prices (FRED daily) ──────────────────────────────────────
    "wti_spot":            "DCOILWTICO",      # WTI Crude Oil Spot Price ($/bbl)
    "nat_gas_spot":        "DHHNGSP",         # Henry Hub Natural Gas Spot ($/MMBtu)

    # ── Copper Price Reference (independent series) ───────────────────────────
    "copper_lme_monthly":  "PCOPPUSDM",       # World Bank LME Copper Price (monthly, $/mt)

    # ── China Activity (OECD via FRED) ────────────────────────────────────────
    "china_mfg_prod":      "MANMM101CNM657S", # China Manufacturing Production Index (OECD)

    # ── Activity / sentiment surveys (used by monthly model) ─────────────────
    "china_pmi_nbs":       "CHNPMINDXM",      # NBS Mfg PMI diffusion index (~2005+)
}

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
# (free API key; series IDs use EIA v1 dot-notation format)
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
        ``FRED_API_KEY``; if that is also absent it falls back to synthetic
        random-walk placeholders (useful for offline testing).

    Returns
    -------
    pd.DataFrame
        Daily FRED observations, forward-filled to daily frequency.
    """
    import os

    if series is None:
        series = FRED_SERIES
    if end is None:
        end = date.today().isoformat()

    key = fred_api_key or os.environ.get("FRED_API_KEY")

    frames: dict[str, pd.Series] = {}
    if key:
        try:
            from fredapi import Fred
            fred = Fred(api_key=key)
            for col, sid in series.items():
                try:
                    s = fred.get_series(sid, observation_start=start, observation_end=end)
                    s.name = col
                    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                    frames[col] = s
                    logger.info("FRED: fetched %s (%d obs)", sid, len(s))
                except Exception as exc:
                    logger.warning("FRED: could not fetch %s — %s", sid, _mask_key(exc, key))
        except ImportError:
            logger.warning("fredapi not installed; FRED data will be synthetic")
            key = None

    if not key or not frames:
        logger.warning(
            "No FRED API key supplied or fredapi unavailable. "
            "Generating synthetic placeholder series."
        )
        idx = pd.date_range(start, end, freq="D")
        rng = __import__("numpy").random.default_rng(42)
        for col in series:
            frames[col] = pd.Series(
                rng.standard_normal(len(idx)).cumsum() + 100,
                index=idx,
                name=col,
            )

    df = pd.concat(frames.values(), axis=1)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df


def fetch_alpha_vantage(
    commodities: Optional[dict[str, str]] = None,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Download monthly commodity spot prices from Alpha Vantage.

    Uses the Alpha Vantage Physical Commodity API (COPPER, ALUMINUM, ZINC, …).
    Free tier allows 25 requests/day; all series are monthly and forward-filled
    to daily frequency.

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
        Monthly observations forward-filled to daily frequency.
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

    df = pd.concat(frames.values(), axis=1)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df


def fetch_eia(
    series: Optional[dict[str, str]] = None,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Download energy / electricity series from the EIA API.

    Uses the EIA v1 series endpoint (``/series/?series_id=…``).  Weekly and
    monthly series are both accepted; all are forward-filled to daily.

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
        Forward-filled daily observations.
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

    base_url = "https://api.eia.gov/series/"
    frames: dict[str, pd.Series] = {}

    for col, sid in series.items():
        try:
            resp = requests.get(
                base_url,
                params={"api_key": key, "series_id": sid},
                timeout=15,
            )
            resp.raise_for_status()
            payload = resp.json()

            if "series" not in payload or not payload["series"]:
                logger.warning("EIA %s: no series in response", sid)
                continue

            raw_data = payload["series"][0]["data"]  # [[period, value], …]
            records = []
            for period, value in raw_data:
                if value is None:
                    continue
                # EIA periods: monthly "YYYYMM", weekly "YYYYMMDD" or "YYYY-MM-DD"
                p = str(period)
                if len(p) == 6:          # monthly: "202401"
                    dt = pd.to_datetime(p, format="%Y%m")
                elif len(p) == 8:        # weekly/daily compact: "20240101"
                    dt = pd.to_datetime(p, format="%Y%m%d")
                else:
                    dt = pd.to_datetime(p)
                records.append((dt, float(value)))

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

    df = pd.concat(frames.values(), axis=1)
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
    the recent period — callers fall back to a CSV or synthetic basis for the
    deep historical backtest.  Returns an empty DataFrame on any failure.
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

    Resolution order (graceful degradation, matching the rest of this module):
      1. ``csv_path`` — a user-supplied CSV with a date index and ``cash`` +
         ``three_month`` (aliases ``spot`` / ``p3m`` / ``3m``) columns.  Use
         this to drop in a real licensed LME feed.
      2. COMEX futures-curve basis (``try_comex``) — a *real* traded carry from
         individual COMEX copper (HG) contracts via :func:`fetch_comex_copper_basis`.
         Yahoo serves only a shallow window of per-contract history, so this
         usually populates the recent period only.
      3. Synthetic AR(1) placeholder — a small mean-reverting basis so the
         pipeline and the futures-basis benchmark run end-to-end offline.  It is
         clearly logged as synthetic and must NOT drive live trading signals.

    A genuine free deep-history copper cash-and-3-month curve is not publicly
    available, so for the historical backtest this falls back to the synthetic
    placeholder unless ``csv_path`` (a licensed feed) is supplied.

    Parameters
    ----------
    start, end:
        ISO date window.  ``end`` defaults to today.
    csv_path:
        Optional path to a real cash / 3-month CSV (see above).
    try_comex:
        If True (default), attempt the real COMEX futures-curve basis before the
        synthetic fallback.  Set False to skip the network call (e.g. in tests).
    tenor_months:
        Deferred-leg tenor for the COMEX curve basis (~3 months).
    """
    import numpy as np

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
            logger.warning("COMEX copper basis unavailable/too shallow; falling back to synthetic")
        except Exception as exc:
            logger.warning("COMEX copper basis failed (%s); falling back to synthetic", exc)

    # 3) Synthetic AR(1) placeholder --------------------------------------
    logger.warning(
        "Copper basis: no real feed available — generating a SYNTHETIC basis "
        "(do NOT use for live signals). Pass csv_path / lme_basis_csv for real data."
    )
    idx = pd.bdate_range(start, end)
    n = len(idx)
    if n == 0:
        return pd.DataFrame(columns=["copper_cash_3m_spread", "copper_basis_pct"])
    rng = np.random.default_rng(20240601)
    phi, mu, sigma = 0.97, 0.0, 0.004        # mean-reverting basis, ~0.4% std
    b = np.empty(n)
    b[0] = mu
    eps = rng.standard_normal(n) * sigma * np.sqrt(1.0 - phi ** 2)
    for t in range(1, n):
        b[t] = mu + phi * (b[t - 1] - mu) + eps[t]
    basis_pct = pd.Series(b, index=idx, name="copper_basis_pct")
    spread = (basis_pct * 9000.0).rename("copper_cash_3m_spread")   # nominal $/t
    out = pd.concat([spread, basis_pct], axis=1)
    out.index = pd.DatetimeIndex(out.index).tz_localize(None)
    return out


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
) -> pd.DataFrame:
    """Fetch all data sources and return a single aligned DataFrame.

    Steps:
    1. Download yfinance price data.
    2. Download FRED macro data.
    3. Optionally download Alpha Vantage LME metals / commodity prices.
    4. Optionally download EIA electricity & energy supply data.
    5. Optionally download COT positioning data.
    6. Outer-join on date index; forward-fill up to 5 days; drop remaining NaN rows.
    7. Ensure index is sorted ascending.

    Parameters
    ----------
    start:
        Training window start date (ISO format).
    end:
        Training window end date.  Defaults to today.
    fred_api_key:
        Optional FRED API key.
    include_cot:
        If True, attempt to download COT positioning data.
    nasdaq_api_key:
        Optional Nasdaq Data Link API key for COT data.
    alpha_vantage_api_key:
        Optional Alpha Vantage API key for LME base-metals monthly prices.
        Falls back to ``ALPHA_VANTAGE_API_KEY`` env var.
    eia_api_key:
        Optional EIA API key for electricity and energy supply series.
        Falls back to ``EIA_API_KEY`` env var.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame with daily frequency and all available columns.
    """
    if freq not in {"B", "M"}:
        raise ValueError(f"freq must be 'B' (business-daily) or 'M' (monthly); got {freq!r}")

    # Pick lag conversion: business days for daily output, months for monthly
    def _lag(col: str) -> int:
        bd = FRED_PUBLICATION_LAGS.get(col, 0)
        return _bd_lag_to_months(bd) if freq == "M" else bd

    yf_df = fetch_yfinance(start=start, end=end)
    fred_df = fetch_fred(start=start, end=end, fred_api_key=fred_api_key)

    if freq == "M":
        # Resample yfinance prices first, then build the master month-end calendar
        yf_master = _resample_to_month_end(yf_df, overrides=monthly_agg_overrides)
        master_idx = yf_master.index
        # FRED series may already be monthly-stamped on awkward dates — align to ME
        fred_master = _resample_to_month_end(fred_df, overrides=monthly_agg_overrides)
        fred_master = fred_master.reindex(master_idx, method="ffill")
    else:
        master_idx = yf_df.index
        yf_master = yf_df
        fred_master = fred_df.reindex(master_idx, method="ffill")

    for col in fred_master.columns:
        lag = _lag(col)
        if lag > 0:
            fred_master[col] = fred_master[col].shift(lag)

    df = pd.concat([yf_master, fred_master], axis=1)

    # Alpha Vantage: LME / World Bank monthly commodity prices
    if alpha_vantage_api_key:
        av_df = fetch_alpha_vantage(start=start, end=end, api_key=alpha_vantage_api_key)
        if not av_df.empty:
            if freq == "M":
                av_aligned = _resample_to_month_end(av_df, overrides=monthly_agg_overrides)
                av_aligned = av_aligned.reindex(master_idx, method="ffill")
            else:
                av_aligned = av_df.reindex(master_idx, method="ffill")
            for col in av_aligned.columns:
                lag = _lag(col)
                if lag > 0:
                    av_aligned[col] = av_aligned[col].shift(lag)
            df = pd.concat([df, av_aligned], axis=1)
            logger.info("Alpha Vantage data integrated: %d columns added", av_aligned.shape[1])
    else:
        av_df = pd.DataFrame()

    # EIA: electricity consumption & energy supply series
    if eia_api_key:
        eia_df = fetch_eia(start=start, end=end, api_key=eia_api_key)
        if not eia_df.empty:
            if freq == "M":
                eia_aligned = _resample_to_month_end(eia_df, overrides=monthly_agg_overrides)
                eia_aligned = eia_aligned.reindex(master_idx, method="ffill")
            else:
                eia_aligned = eia_df.reindex(master_idx, method="ffill")
            for col in eia_aligned.columns:
                lag = _lag(col)
                if lag > 0:
                    eia_aligned[col] = eia_aligned[col].shift(lag)
            df = pd.concat([df, eia_aligned], axis=1)
            logger.info("EIA data integrated: %d columns added", eia_aligned.shape[1])
    else:
        eia_df = pd.DataFrame()

    # LME copper cash-to-3-month basis (futures term structure) — market data,
    # so no publication lag; works for both daily and monthly output.
    if include_lme_basis:
        basis_df = fetch_lme_cash_3m(start=start, end=end, csv_path=lme_basis_csv)
        if not basis_df.empty:
            if freq == "M":
                basis_aligned = _resample_to_month_end(basis_df, overrides=monthly_agg_overrides)
                basis_aligned = basis_aligned.reindex(master_idx, method="ffill")
            else:
                basis_aligned = basis_df.reindex(master_idx, method="ffill")
            df = pd.concat([df, basis_aligned], axis=1)
            logger.info("LME cash-3M basis integrated: %d columns added", basis_aligned.shape[1])

    # COT positioning data (skipped for monthly — daily-only signal)
    if include_cot and freq == "B":
        try:
            from src.cot_data import align_cot_to_daily, fetch_cot_data
            cot = fetch_cot_data(start=start, end=end, api_key=nasdaq_api_key)
            cot_daily = align_cot_to_daily(cot, df.index)
            df = pd.concat([df, cot_daily], axis=1)
            logger.info("COT data integrated: %d columns added", cot_daily.shape[1])
        except Exception as exc:
            logger.warning("COT data unavailable: %s", exc)

    # Monthly-only optional sources
    if freq == "M":
        for inv_flag, exch in (
            (include_lme_inventory, "lme"),
            (include_shfe_inventory, "shfe"),
        ):
            if not inv_flag:
                continue
            inv_df = fetch_metal_inventory(metal="copper", exchange=exch, start=start, end=end)
            if inv_df.empty:
                continue
            inv_monthly = _resample_to_month_end(inv_df).reindex(master_idx, method="ffill")
            df = pd.concat([df, inv_monthly], axis=1)
            logger.info("%s inventory integrated: %d columns added", exch.upper(), inv_monthly.shape[1])

        if include_chile_supply:
            chile_df = fetch_chile_copper_exports(start=start, end=end, bcch_api_key=bcch_api_key)
            if not chile_df.empty:
                chile_monthly = _resample_to_month_end(chile_df).reindex(master_idx, method="ffill")
                # Apply a 1-month publication lag (BCCh releases ~3-4 weeks after month-end)
                chile_monthly = chile_monthly.shift(1)
                df = pd.concat([df, chile_monthly], axis=1)
                logger.info("BCCh Chile supply integrated: %d columns added", chile_monthly.shape[1])

    df = df.sort_index()
    if freq == "B":
        df = df.ffill(limit=5)
    else:
        # Monthly: bridge isolated NaN months but don't paper over multi-month gaps
        df = df.ffill(limit=2)

    # Drop rows where the target is still NaN
    df = df.dropna(subset=["copper_price"])

    logger.info("Combined dataset (%s): %d rows × %d columns", freq, *df.shape)
    return df
