"""Persistent homology of point clouds via Vietoris-Rips filtration.

Thin, typed wrapper over :mod:`ripser`. For each window's point cloud we compute
the persistence diagrams of dimensions 0 and 1 (connected components and loops),
which the landscape step then summarises.

A persistence diagram in dimension ``k`` is an array of ``(birth, death)`` pairs:
each row is a homology class that appears at filtration scale ``birth`` and is
filled in / merged at scale ``death``. Long-lived (large ``death - birth``)
features are the topologically significant ones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def persistence_diagrams(
    point_cloud: NDArray[np.floating],
    maxdim: int = 1,
    *,
    drop_infinite: bool = True,
) -> list[NDArray[np.float64]]:
    """Compute Vietoris-Rips persistence diagrams for one point cloud.

    Parameters
    ----------
    point_cloud : numpy.ndarray
        Point cloud of shape ``(n_points, dim)``.
    maxdim : int, optional
        Maximum homology dimension to compute. ``maxdim=1`` (default) returns
        ``H0`` (components) and ``H1`` (loops).
    drop_infinite : bool, optional
        If ``True`` (default), drop classes with infinite death time (the one
        essential ``H0`` component that never dies). Landscapes are defined only
        for finite features, so this keeps the downstream norm finite.

    Returns
    -------
    list of numpy.ndarray
        ``diagrams[k]`` is the dimension-``k`` diagram, an array of shape
        ``(n_k, 2)`` with columns ``(birth, death)``. Empty dimensions are
        returned as a ``(0, 2)`` array.

    Notes
    -----
    Requires :mod:`ripser`. The Vietoris-Rips filtration is the one used by
    Gidea & Katz (2018).
    """
    from ripser import ripser  # local import: heavy optional dependency

    cloud = np.asarray(point_cloud, dtype=np.float64)
    if cloud.ndim != 2:
        raise ValueError("point_cloud must be 2-D (n_points, dim)")

    result = ripser(cloud, maxdim=maxdim)
    diagrams: list[NDArray[np.float64]] = []
    for dgm in result["dgms"]:
        dgm = np.asarray(dgm, dtype=np.float64).reshape(-1, 2)
        if drop_infinite and dgm.size:
            dgm = dgm[np.isfinite(dgm[:, 1])]
        diagrams.append(dgm.reshape(-1, 2))
    return diagrams


def window_diagrams(
    clouds: NDArray[np.floating],
    maxdim: int = 1,
    *,
    drop_infinite: bool = True,
) -> list[list[NDArray[np.float64]]]:
    """Compute persistence diagrams for a stack of point clouds.

    Parameters
    ----------
    clouds : numpy.ndarray
        Stack of shape ``(n_windows, n_points, dim)`` as returned by
        :func:`tda_crashes.pointcloud.sliding_window_point_clouds`.
    maxdim : int, optional
        Maximum homology dimension. Defaults to 1.
    drop_infinite : bool, optional
        Passed through to :func:`persistence_diagrams`. Defaults to ``True``.

    Returns
    -------
    list of list of numpy.ndarray
        For each window, the list of per-dimension diagrams.
    """
    arr = np.asarray(clouds, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("clouds must be 3-D (n_windows, n_points, dim)")
    return [
        persistence_diagrams(arr[k], maxdim=maxdim, drop_infinite=drop_infinite)
        for k in range(arr.shape[0])
    ]
