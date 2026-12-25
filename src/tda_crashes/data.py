"""Market-data acquisition and return transforms.

Fetches daily adjusted-close prices for a basket of US equity indices from
Yahoo Finance (public data) with on-disk caching, and converts them to log
returns. Only public market-index series are used.

The four indices follow Gidea & Katz (2018): S&P 500, Dow Jones Industrial
Average, NASDAQ Composite, and Russell 2000.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence

# Yahoo Finance ticker symbols for the four indices used in the study.
DEFAULT_TICKERS: tuple[str, ...] = ("^GSPC", "^DJI", "^IXIC", "^RUT")

# Human-readable names, aligned with DEFAULT_TICKERS for plotting/reporting.
TICKER_NAMES: dict[str, str] = {
    "^GSPC": "S&P 500",
    "^DJI": "Dow Jones Industrial Average",
    "^IXIC": "NASDAQ Composite",
    "^RUT": "Russell 2000",
}

# Well-documented crash episodes used to annotate the topological-norm series.
# Dates mark the approximate onset of the steep drawdown, not its trough.
# The 2020 COVID crash is the extension beyond Gidea & Katz (2018).
CRASH_EPISODES: dict[str, str] = {
    "Dot-com peak": "2000-03-10",
    "Lehman / GFC": "2008-09-15",
    "COVID-19 crash": "2020-02-20",
}

_DEFAULT_CACHE_DIR = Path("data")


def _cache_path(tickers: Sequence[str], start: str, end: str, cache_dir: Path) -> Path:
    """Return the parquet cache path for a given fetch request.

    Parameters
    ----------
    tickers : sequence of str
        Ticker symbols, used to key the cache.
    start, end : str
        ISO date bounds, used to key the cache.
    cache_dir : pathlib.Path
        Directory in which cache files live.

    Returns
    -------
    pathlib.Path
        A deterministic filename inside ``cache_dir``.
    """
    key = "_".join(t.lstrip("^") for t in tickers)
    return cache_dir / f"prices_{key}_{start}_{end}.parquet"


def fetch_prices(
    tickers: Sequence[str] = DEFAULT_TICKERS,
    start: str = "1990-01-01",
    end: str = "2024-12-31",
    *,
    cache_dir: str | Path = _DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch daily adjusted-close prices for the index basket.

    Downloads from Yahoo Finance via :mod:`yfinance` and caches the result as
    parquet. Subsequent calls with the same arguments read the cache.

    Parameters
    ----------
    tickers : sequence of str, optional
        Yahoo Finance ticker symbols. Defaults to :data:`DEFAULT_TICKERS`.
    start, end : str, optional
        ISO dates (``YYYY-MM-DD``): inclusive start and exclusive end.
    cache_dir : str or pathlib.Path, optional
        Directory for the parquet cache. Created if missing.
    use_cache : bool, optional
        If ``True`` (default), read an existing cache file when present and
        write one after a fresh download.

    Returns
    -------
    pandas.DataFrame
        Adjusted-close prices indexed by date, one column per ticker, columns
        ordered to match ``tickers``. Rows with any missing value are dropped
        so that all series share a common trading calendar.

    Notes
    -----
    Requires the optional ``data`` extra (``yfinance``, ``pyarrow``).
    """
    cache_dir = Path(cache_dir)
    cache_file = _cache_path(tickers, start, end, cache_dir)

    if use_cache and cache_file.exists():
        cached = pd.read_parquet(cache_file)
        return cached.loc[:, list(tickers)]

    import yfinance as yf  # local import: optional 'data' extra

    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    prices = _extract_close(raw, tickers)
    prices = prices.loc[:, list(tickers)].dropna(how="any").sort_index()
    prices.index.name = "date"

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        prices.to_parquet(cache_file)

    return prices


def _extract_close(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Normalise a yfinance download into a close-price frame.

    Handles both the single-ticker (flat columns) and multi-ticker
    (MultiIndex columns) shapes returned by :func:`yfinance.download`, avoiding
    reliance on version-dependent column ordering.

    Parameters
    ----------
    raw : pandas.DataFrame
        Raw frame from :func:`yfinance.download` with ``auto_adjust=True``.
    tickers : sequence of str
        Requested tickers.

    Returns
    -------
    pandas.DataFrame
        Adjusted-close prices, one column per ticker.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        # With auto_adjust=True the adjusted price lives under "Close".
        close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
        return close.loc[:, [t for t in tickers if t in close.columns]]

    # Single ticker: columns are flat (Open/High/Low/Close/Volume).
    series = raw["Close"]
    return series.to_frame(name=tickers[0])


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from a price frame.

    The log return on day ``t`` is ``ln(P_t / P_{t-1})``. The first row has no
    predecessor and is dropped rather than filled, so no values are fabricated
    at the leading edge. No trailing padding is added either.

    Parameters
    ----------
    prices : pandas.DataFrame
        Positive prices indexed by date, one column per series.

    Returns
    -------
    pandas.DataFrame
        Log returns with the same columns; the index has one fewer row than
        ``prices`` (the undefined first observation is removed). Contains no
        ``NaN`` values for gap-free input.

    Raises
    ------
    ValueError
        If any price is non-positive (log return undefined).
    """
    if (prices <= 0).to_numpy().any():
        raise ValueError("prices must be strictly positive to take log returns")

    rets = np.log(prices).diff()
    # diff() makes exactly the first row NaN by construction; drop it. We do not
    # ffill/bfill, so nothing is fabricated at either edge.
    return rets.iloc[1:].copy()
