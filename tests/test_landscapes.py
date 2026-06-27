"""Tests for persistence landscapes and their L^p norms.

The closed-form checks anchor the landscape definition against values that can
be computed by hand, which is the core correctness guarantee for the topological
norm used as the crash signal.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_crashes.landscapes import PersistenceLandscape, landscape_norm


def test_single_pair_peak_height() -> None:
    """A pair (b, d) gives a triangle peaking at (d - b) / 2."""
    dgm = np.array([[0.0, 2.0]])
    ls = PersistenceLandscape.from_diagram(dgm, resolution=2001)
    # Peak of the lone layer should be (2 - 0) / 2 = 1.0 at t = 1.0.
    assert ls.layers.shape[0] == 1
    assert ls.layers.max() == pytest.approx(1.0, abs=1e-3)
    peak_t = ls.grid[np.argmax(ls.layers[0])]
    assert peak_t == pytest.approx(1.0, abs=1e-2)


def test_single_pair_l2_norm_closed_form() -> None:
    r"""L2 norm of one tent on (b, d).

    The single layer is the tent of height ``h = (d-b)/2`` over a base of width
    ``d-b``. With ``u`` the distance from the peak, the tent is ``h - |u|`` over
    ``|u| <= h``, so

        integral lambda^2 = 2 * integral_0^h (h - u)^2 du = (2/3) h^3,

    and the L2 norm is ``sqrt((2/3) h^3)``.
    """
    b, d = 1.0, 5.0
    h = (d - b) / 2.0
    ls = PersistenceLandscape.from_diagram(np.array([[b, d]]), resolution=20001)
    expected = np.sqrt((2.0 / 3.0) * h**3)
    assert ls.norm(p=2.0) == pytest.approx(expected, rel=1e-3)


def test_single_pair_l1_norm_closed_form() -> None:
    """L1 norm of one tent is its area = h**2 (triangle of base 2h, height h)."""
    b, d = 0.0, 4.0
    h = (d - b) / 2.0
    ls = PersistenceLandscape.from_diagram(np.array([[b, d]]), resolution=20001)
    assert landscape_norm(ls, p=1.0) == pytest.approx(h**2, rel=1e-3)


def test_two_disjoint_pairs_two_layers_norm_adds() -> None:
    """Two non-overlapping tents: layer 1 holds both peaks; L2 adds in quadrature."""
    dgm = np.array([[0.0, 2.0], [10.0, 12.0]])
    ls = PersistenceLandscape.from_diagram(dgm, resolution=40001)
    # Disjoint supports => second layer is identically zero.
    assert ls.layers.shape[0] == 2
    assert ls.layers[1].max() == pytest.approx(0.0, abs=1e-6)
    # Each tent has h = 1 => per-tent L2^2 = (2/3). Total norm = sqrt(2 * 2/3).
    expected = np.sqrt(2.0 * (2.0 / 3.0))
    assert ls.norm(p=2.0) == pytest.approx(expected, rel=2e-3)


def test_overlapping_pairs_have_nonzero_second_layer() -> None:
    """Overlapping tents produce a non-trivial second landscape layer."""
    dgm = np.array([[0.0, 4.0], [1.0, 5.0]])
    ls = PersistenceLandscape.from_diagram(dgm, resolution=4001)
    assert ls.layers.shape[0] == 2
    assert ls.layers[1].max() > 0.0
    # Layer 1 dominates layer 2 pointwise by construction.
    assert np.all(ls.layers[0] + 1e-9 >= ls.layers[1])


def test_norm_non_negative_and_zero_for_empty() -> None:
    """The norm is non-negative; an empty diagram gives a zero landscape."""
    empty = PersistenceLandscape.from_diagram(np.empty((0, 2)))
    assert empty.norm(p=2.0) == 0.0
    nonempty = PersistenceLandscape.from_diagram(np.array([[0.0, 1.0]]))
    assert nonempty.norm(p=2.0) >= 0.0


def test_norm_scales_with_persistence() -> None:
    """Scaling a diagram by c>1 strictly increases the L^p norm."""
    dgm = np.array([[0.0, 1.0], [0.5, 2.0]])
    small = PersistenceLandscape.from_diagram(dgm, resolution=4001, t_min=0.0, t_max=4.0)
    large = PersistenceLandscape.from_diagram(dgm * 2.0, resolution=4001, t_min=0.0, t_max=8.0)
    assert large.norm(p=2.0) > small.norm(p=2.0)


def test_p_less_than_one_raises() -> None:
    """p < 1 is not a valid L^p norm order."""
    ls = PersistenceLandscape.from_diagram(np.array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match=r"p must be >= 1"):
        ls.norm(p=0.5)
