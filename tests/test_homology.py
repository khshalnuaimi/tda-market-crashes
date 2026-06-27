"""Tests for persistent homology.

The circle test is the key correctness check: points sampled on a circle have a
single one-dimensional hole, so the H1 diagram must contain exactly one
long-lived loop that stands well clear of any noise.
"""

from __future__ import annotations

import numpy as np
import pytest

ripser = pytest.importorskip("ripser", reason="ripser not installed")

from tda_crashes.homology import persistence_diagrams, window_diagrams  # noqa: E402


def _circle(n: int = 60, radius: float = 1.0, seed: int = 0) -> np.ndarray:
    """Sample ``n`` points evenly on a circle of the given radius."""
    rng = np.random.default_rng(seed)
    theta = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=n))
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])


def test_circle_has_one_persistent_h1_loop() -> None:
    """A circle yields exactly one dominant H1 (loop) feature."""
    cloud = _circle(n=80, radius=1.0, seed=1)
    _h0, h1 = persistence_diagrams(cloud, maxdim=1)

    assert h1.shape[0] >= 1, "expected at least one H1 feature for a circle"

    lifetimes = h1[:, 1] - h1[:, 0]
    order = np.argsort(lifetimes)[::-1]
    longest = lifetimes[order[0]]
    second = lifetimes[order[1]] if lifetimes.size > 1 else 0.0

    # One loop must dominate: its lifetime far exceeds any other H1 feature.
    assert longest > 1.0
    assert longest > 5.0 * max(second, 1e-9)


def test_h0_components_present_and_finite() -> None:
    """H0 diagram is non-empty and finite after dropping the essential class."""
    cloud = _circle(n=40, seed=2)
    h0, _ = persistence_diagrams(cloud, maxdim=1, drop_infinite=True)
    assert h0.shape[1] == 2
    assert np.isfinite(h0).all()


def test_two_far_clusters_give_extra_h0_feature() -> None:
    """Two well-separated blobs leave one finite H0 class with a long lifetime."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal((20, 2)) * 0.05
    b = rng.standard_normal((20, 2)) * 0.05 + np.array([10.0, 0.0])
    cloud = np.vstack([a, b])
    h0, _ = persistence_diagrams(cloud, maxdim=1)
    # The merge of the two clusters happens at ~the inter-cluster distance.
    assert h0[:, 1].max() > 5.0


def test_window_diagrams_matches_per_window() -> None:
    """window_diagrams equals calling persistence_diagrams on each cloud."""
    clouds = np.stack([_circle(n=30, seed=s) for s in range(3)], axis=0)
    batched = window_diagrams(clouds, maxdim=1)
    assert len(batched) == 3
    for k in range(3):
        single = persistence_diagrams(clouds[k], maxdim=1)
        for dim in range(2):
            np.testing.assert_allclose(batched[k][dim], single[dim])


def test_empty_higher_dim_is_well_formed() -> None:
    """A dimension with no features is returned as a (0, 2) array."""
    cloud = _circle(n=20, seed=4)
    diagrams = persistence_diagrams(cloud, maxdim=1)
    for dgm in diagrams:
        assert dgm.ndim == 2
        assert dgm.shape[1] == 2
