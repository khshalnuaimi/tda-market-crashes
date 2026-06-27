"""Sliding-window point-cloud construction.

Following Gidea & Katz (2018), a length-``w`` sliding window over a
``d``-dimensional multivariate return series produces, for each window, a point
cloud of ``w`` points in ``R^d``: each point is one day's vector of returns, and
the window collects ``w`` consecutive such days. The topology of this cloud
changes as cross-asset return dynamics shift, which is what the downstream
persistent-homology step measures.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import NDArray


def sliding_window_point_clouds(
    returns: pd.DataFrame | NDArray[np.floating],
    window: int = 50,
    step: int = 1,
) -> tuple[NDArray[np.floating], list[int]]:
    """Build per-window point clouds from a multivariate return series.

    Each window of ``window`` consecutive rows is treated as a point cloud of
    ``window`` points in ``R^d`` (``d`` = number of return series / columns).
    Windows slide forward by ``step`` rows. The window ending at row ``i`` (its
    most recent day) is what the resulting topological norm is dated to.

    Parameters
    ----------
    returns : pandas.DataFrame or numpy.ndarray
        Multivariate return series of shape ``(n, d)``: ``n`` time steps,
        ``d`` series. A DataFrame's values are used directly.
    window : int, optional
        Number of consecutive days per window (point count per cloud).
        Defaults to 50.
    step : int, optional
        Stride between successive windows, in rows. Defaults to 1 (a window
        for every day once the first full window is available).

    Returns
    -------
    clouds : numpy.ndarray
        Array of shape ``(m, window, d)`` where ``m`` is the number of windows;
        ``clouds[k]`` is the point cloud for window ``k``.
    end_indices : list of int
        ``end_indices[k]`` is the row index of the last day in window ``k``
        (zero-based, into ``returns``). Use it to align each topological value
        with a calendar date.

    Raises
    ------
    ValueError
        If ``window`` or ``step`` is not a positive integer, or if there are
        fewer than ``window`` rows.

    Examples
    --------
    >>> import numpy as np
    >>> r = np.arange(20.0).reshape(10, 2)
    >>> clouds, ends = sliding_window_point_clouds(r, window=4, step=2)
    >>> clouds.shape
    (4, 4, 2)
    >>> ends
    [3, 5, 7, 9]
    """
    if window <= 0 or step <= 0:
        raise ValueError("window and step must be positive integers")

    arr = np.asarray(getattr(returns, "values", returns), dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("returns must be 2-D with shape (n_days, n_series)")

    n = arr.shape[0]
    if n < window:
        raise ValueError(f"need at least {window} rows, got {n}")

    starts = range(0, n - window + 1, step)
    clouds = np.stack([arr[s : s + window] for s in starts], axis=0)
    end_indices = [s + window - 1 for s in starts]
    return clouds, end_indices
