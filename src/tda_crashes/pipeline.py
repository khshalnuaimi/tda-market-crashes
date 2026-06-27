"""End-to-end TDA crash-detection pipeline.

Composes the stages into a single call:

    prices -> log returns -> sliding-window point clouds -> persistence
    diagrams -> persistence landscapes -> L^p norm per window

The output is a time series of topological norms indexed by the last day of
each window. Following Gidea & Katz (2018), this norm spikes around major
market dislocations and serves as a regime-stress signal; its lead or lag
relative to a given crash is an empirical question examined in the study.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tda_crashes.homology import persistence_diagrams
from tda_crashes.landscapes import PersistenceLandscape
from tda_crashes.pointcloud import sliding_window_point_clouds

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class TDAResult:
    """Result of a topological-norm computation over a return series.

    Attributes
    ----------
    norms : pandas.Series
        The L^p landscape norm per window, indexed by the date of the last day
        in each window (the window's "as-of" date).
    homology_dim : int
        The homology dimension summarised (e.g. 1 for loops, ``H1``).
    p : float
        The norm order used.
    window : int
        Window length in trading days.
    """

    norms: pd.Series
    homology_dim: int
    p: float
    window: int


def topological_norm_series(
    returns: pd.DataFrame,
    window: int = 50,
    *,
    step: int = 1,
    homology_dim: int = 1,
    p: float = 2.0,
    maxdim: int | None = None,
    resolution: int = 500,
    num_layers: int | None = None,
) -> TDAResult:
    """Compute the topological-norm (regime-stress) series for a return frame.

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily multivariate log returns indexed by date, one column per series.
    window : int, optional
        Sliding-window length in trading days. Defaults to 50.
    step : int, optional
        Stride between windows in rows. Defaults to 1.
    homology_dim : int, optional
        Homology dimension to summarise via the landscape norm. ``1`` (default)
        tracks loops (``H1``), the feature Gidea & Katz (2018) emphasise for
        market stress; ``0`` tracks connected components (``H0``).
    p : float, optional
        Order of the landscape :math:`L^p` norm. Defaults to 2.
    maxdim : int or None, optional
        Maximum homology dimension to compute. Defaults to ``homology_dim``
        (so only what is needed is computed).
    resolution : int, optional
        Grid resolution for landscape sampling. Defaults to 500.
    num_layers : int or None, optional
        Number of landscape layers to keep. ``None`` keeps all.

    Returns
    -------
    TDAResult
        The norm series and the parameters used to produce it.

    Raises
    ------
    ValueError
        If ``homology_dim`` exceeds the computed ``maxdim``.

    Notes
    -----
    Requires :mod:`ripser`. Deterministic given the same input and parameters.
    """
    if maxdim is None:
        maxdim = homology_dim
    if homology_dim > maxdim:
        raise ValueError("homology_dim cannot exceed maxdim")

    clouds, end_indices = sliding_window_point_clouds(returns, window=window, step=step)

    norms = np.empty(clouds.shape[0], dtype=np.float64)
    for k in range(clouds.shape[0]):
        diagrams = persistence_diagrams(clouds[k], maxdim=maxdim)
        dgm = diagrams[homology_dim]
        landscape = PersistenceLandscape.from_diagram(
            dgm, resolution=resolution, num_layers=num_layers
        )
        norms[k] = landscape.norm(p=p)

    index = _end_index_dates(returns, end_indices)
    series = pd.Series(norms, index=index, name=f"L{p:g}_norm_H{homology_dim}")
    return TDAResult(norms=series, homology_dim=homology_dim, p=p, window=window)


def _end_index_dates(returns: pd.DataFrame, end_indices: list[int]) -> pd.Index | NDArray[np.int_]:
    """Map window end-row positions to calendar dates when available.

    Parameters
    ----------
    returns : pandas.DataFrame
        The return frame whose index supplies the dates.
    end_indices : list of int
        Positional row indices of each window's last day.

    Returns
    -------
    pandas.Index or numpy.ndarray
        The DataFrame index entries at ``end_indices`` if ``returns`` has a
        usable index, otherwise the positional indices themselves.
    """
    try:
        return returns.index[end_indices]
    except (TypeError, IndexError):
        return np.asarray(end_indices)
