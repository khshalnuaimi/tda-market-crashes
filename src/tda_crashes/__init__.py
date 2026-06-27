"""Topological data analysis of financial time series.

This package implements the method of Gidea & Katz (2018), "Topological data
analysis of financial time series: Landscapes of crashes" (Physica A 491,
820-834). A sliding window over multivariate daily log-returns yields a point
cloud per trading day; the persistent homology of that cloud is summarised by
the L^p norm of its persistence landscape (Bubenik, 2015). That norm spikes
around major market dislocations and serves as a regime-stress signal; whether
it leads or lags a given crash is examined empirically (see the study).

Public API
----------
data
    ``fetch_prices``, ``log_returns``, ``DEFAULT_TICKERS``, ``CRASH_EPISODES``
pointcloud
    ``sliding_window_point_clouds``
homology
    ``persistence_diagrams``, ``window_diagrams``
landscapes
    ``PersistenceLandscape``, ``landscape_norm``
pipeline
    ``topological_norm_series``, ``TDAResult``
"""

from __future__ import annotations

from tda_crashes.data import (
    CRASH_EPISODES,
    DEFAULT_TICKERS,
    fetch_prices,
    log_returns,
)
from tda_crashes.homology import persistence_diagrams, window_diagrams
from tda_crashes.landscapes import PersistenceLandscape, landscape_norm
from tda_crashes.pipeline import TDAResult, topological_norm_series
from tda_crashes.pointcloud import sliding_window_point_clouds

__version__ = "0.1.0"

__all__ = [
    "CRASH_EPISODES",
    "DEFAULT_TICKERS",
    "PersistenceLandscape",
    "TDAResult",
    "__version__",
    "fetch_prices",
    "landscape_norm",
    "log_returns",
    "persistence_diagrams",
    "sliding_window_point_clouds",
    "topological_norm_series",
    "window_diagrams",
]
