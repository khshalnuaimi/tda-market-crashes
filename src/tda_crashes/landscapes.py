r"""Persistence landscapes and their :math:`L^p` norms.

The persistence landscape (Bubenik, 2015) turns a persistence diagram into a
sequence of functions, giving a stable, vector-space-friendly summary on which
norms and means are well defined.

Definition
----------
For a birth-death pair :math:`(b, d)` define the tent function

.. math::

    \Lambda_{(b,d)}(t) = \max\bigl(0,\ \min(t - b,\ d - t)\bigr),

a triangle that rises from 0 at :math:`t=b`, peaks at height
:math:`(d-b)/2` at the midpoint :math:`t=(b+d)/2`, and returns to 0 at
:math:`t=d`. The landscape is the sequence of layers

.. math::

    \lambda_k(t) = \operatorname{kmax}_{(b,d)} \Lambda_{(b,d)}(t),

where :math:`\operatorname{kmax}` is the :math:`k`-th largest value (1-indexed:
:math:`\lambda_1` is the pointwise maximum, :math:`\lambda_2` the pointwise
second largest, and so on).

The :math:`L^p` norm of the landscape is

.. math::

    \lVert \lambda \rVert_p = \Bigl( \sum_k \int \lvert \lambda_k(t) \rvert^p\,
    dt \Bigr)^{1/p},

computed here by evaluating each layer on a shared grid and integrating with the
trapezoidal rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _tent_values(diagram: NDArray[np.floating], grid: NDArray[np.floating]) -> NDArray[np.float64]:
    """Evaluate every tent function of a diagram on a grid.

    Parameters
    ----------
    diagram : numpy.ndarray
        Persistence diagram of shape ``(n, 2)`` with finite ``(birth, death)``
        rows.
    grid : numpy.ndarray
        Sorted 1-D array of sample points ``t``.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n, len(grid))``; row ``i`` is the tent function of
        pair ``i`` sampled on ``grid``. Empty if the diagram has no rows.
    """
    dgm = np.asarray(diagram, dtype=np.float64).reshape(-1, 2)
    if dgm.size == 0:
        return np.empty((0, grid.size), dtype=np.float64)

    births = dgm[:, 0][:, None]
    deaths = dgm[:, 1][:, None]
    t = grid[None, :]
    # max(0, min(t - b, d - t)) for each pair, vectorised over the grid.
    tents: NDArray[np.float64] = np.maximum(0.0, np.minimum(t - births, deaths - t))
    return tents


@dataclass(frozen=True)
class PersistenceLandscape:
    """A persistence landscape sampled on a fixed grid.

    Attributes
    ----------
    grid : numpy.ndarray
        Sorted sample points (the shared domain of all layers).
    layers : numpy.ndarray
        Array of shape ``(num_layers, len(grid))``; ``layers[k]`` is layer
        :math:`\\lambda_{k+1}` (0-indexed storage of the 1-indexed definition).
        Empty diagrams yield a single all-zero layer.
    """

    grid: NDArray[np.float64]
    layers: NDArray[np.float64]

    @classmethod
    def from_diagram(
        cls,
        diagram: NDArray[np.floating],
        *,
        num_layers: int | None = None,
        resolution: int = 500,
        t_min: float | None = None,
        t_max: float | None = None,
    ) -> PersistenceLandscape:
        """Build a landscape from a single persistence diagram.

        Parameters
        ----------
        diagram : numpy.ndarray
            Diagram of shape ``(n, 2)``, finite ``(birth, death)`` rows.
        num_layers : int or None, optional
            Number of layers to keep. ``None`` (default) keeps all ``n`` layers
            (one per pair); fewer is faster and keeps only the dominant layers.
        resolution : int, optional
            Number of evenly spaced grid points. Defaults to 500.
        t_min, t_max : float or None, optional
            Grid bounds. Default to the min birth and max death in the diagram.

        Returns
        -------
        PersistenceLandscape
            The sampled landscape.
        """
        dgm = np.asarray(diagram, dtype=np.float64).reshape(-1, 2)

        if dgm.size == 0:
            lo = 0.0 if t_min is None else t_min
            hi = 1.0 if t_max is None else t_max
            grid = np.linspace(lo, hi, resolution)
            return cls(grid=grid, layers=np.zeros((1, resolution), dtype=np.float64))

        lo = float(dgm[:, 0].min()) if t_min is None else t_min
        hi = float(dgm[:, 1].max()) if t_max is None else t_max
        if hi <= lo:
            hi = lo + 1.0
        grid = np.linspace(lo, hi, resolution)

        tents = _tent_values(dgm, grid)  # (n, resolution)
        # Layer k = k-th largest tent value per grid point. Sort descending
        # along the pair axis; row j (0-indexed) is the (j+1)-th largest.
        ordered = np.sort(tents, axis=0)[::-1]

        n_pairs = ordered.shape[0]
        keep = n_pairs if num_layers is None else min(num_layers, n_pairs)
        layers = ordered[:keep]
        return cls(grid=grid, layers=layers)

    def norm(self, p: float = 2.0) -> float:
        """Return the :math:`L^p` norm of the landscape.

        Parameters
        ----------
        p : float, optional
            Norm order, ``p >= 1``. Defaults to 2.

        Returns
        -------
        float
            ``(sum_k integral |lambda_k(t)|^p dt) ** (1/p)``, integrated by the
            trapezoidal rule on :attr:`grid`. Non-negative; zero only for the
            empty/zero landscape.
        """
        return landscape_norm(self, p=p)


def landscape_norm(landscape: PersistenceLandscape, p: float = 2.0) -> float:
    """Compute the :math:`L^p` norm of a sampled persistence landscape.

    Parameters
    ----------
    landscape : PersistenceLandscape
        The landscape whose norm is wanted.
    p : float, optional
        Norm order, ``p >= 1``. Defaults to 2.

    Returns
    -------
    float
        The :math:`L^p` norm (see :class:`PersistenceLandscape`). Always
        non-negative.

    Raises
    ------
    ValueError
        If ``p < 1``.
    """
    if p < 1:
        raise ValueError("p must be >= 1 for a valid L^p norm")

    grid = landscape.grid
    layers = landscape.layers
    if layers.size == 0 or grid.size < 2:
        return 0.0

    # Per-layer L^p contribution: integral of |lambda_k|^p over the grid.
    # np.trapezoid is the numpy>=2.0 name for the trapezoidal rule (np.trapz
    # was removed in numpy 2.5); fall back to trapz on older numpy.
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]
    integrands = np.abs(layers) ** p
    per_layer = trapezoid(integrands, grid, axis=1)
    total = float(np.sum(per_layer))
    return float(total ** (1.0 / p))
