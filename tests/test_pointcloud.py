"""Tests for sliding-window point-cloud construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_crashes.pointcloud import sliding_window_point_clouds


def test_shapes_basic() -> None:
    """A (n, d) series with window w, step 1 yields (n-w+1, w, d) clouds."""
    n, d, w = 10, 4, 3
    series = np.random.default_rng(0).standard_normal((n, d))
    clouds, ends = sliding_window_point_clouds(series, window=w, step=1)
    assert clouds.shape == (n - w + 1, w, d)
    assert ends == list(range(w - 1, n))


def test_window_contents_are_consecutive_rows() -> None:
    """Each cloud holds exactly the w consecutive rows ending at its end index."""
    series = np.arange(24.0).reshape(12, 2)
    clouds, ends = sliding_window_point_clouds(series, window=4, step=1)
    for cloud, end in zip(clouds, ends, strict=True):
        expected = series[end - 4 + 1 : end + 1]
        np.testing.assert_array_equal(cloud, expected)


def test_step_strides_windows() -> None:
    """Step>1 reduces the window count and advances end indices by step."""
    series = np.arange(20.0).reshape(10, 2)
    clouds, ends = sliding_window_point_clouds(series, window=4, step=2)
    assert clouds.shape == (4, 4, 2)
    assert ends == [3, 5, 7, 9]


def test_accepts_dataframe() -> None:
    """A DataFrame input is converted to its underlying values."""
    df = pd.DataFrame(np.arange(12.0).reshape(6, 2), columns=["a", "b"])
    clouds, _ends = sliding_window_point_clouds(df, window=3)
    assert clouds.shape == (4, 3, 2)
    np.testing.assert_array_equal(clouds[0], df.to_numpy()[0:3])


def test_too_few_rows_raises() -> None:
    """Fewer rows than the window size is an error."""
    with pytest.raises(ValueError, match="at least"):
        sliding_window_point_clouds(np.zeros((3, 2)), window=5)


@pytest.mark.parametrize(("window", "step"), [(0, 1), (3, 0), (-1, 1)])
def test_non_positive_params_raise(window: int, step: int) -> None:
    """Non-positive window or step is rejected."""
    with pytest.raises(ValueError, match="positive"):
        sliding_window_point_clouds(np.zeros((10, 2)), window=window, step=step)
