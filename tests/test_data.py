"""Tests for return transforms.

These run offline against synthetic prices; no network access is needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_crashes.data import log_returns


def _prices() -> pd.DataFrame:
    """A small, strictly positive price frame on business days."""
    idx = pd.bdate_range("2020-01-01", periods=6)
    data = {
        "A": [100.0, 101.0, 99.0, 102.0, 103.0, 100.0],
        "B": [50.0, 50.5, 50.0, 51.0, 49.0, 49.5],
    }
    return pd.DataFrame(data, index=idx)


def test_log_returns_values_correct() -> None:
    """Log returns equal ln(P_t / P_{t-1}) column-wise."""
    prices = _prices()
    rets = log_returns(prices)
    expected = np.log(prices["A"].to_numpy()[1:] / prices["A"].to_numpy()[:-1])
    np.testing.assert_allclose(rets["A"].to_numpy(), expected, rtol=1e-12)


def test_no_leading_or_trailing_nan() -> None:
    """The undefined first observation is dropped, not fabricated; no NaNs remain."""
    rets = log_returns(_prices())
    assert not rets.isna().to_numpy().any()
    # One fewer row than prices (the first row has no predecessor).
    assert len(rets) == len(_prices()) - 1


def test_index_alignment() -> None:
    """Returns are indexed by the later date of each consecutive pair."""
    prices = _prices()
    rets = log_returns(prices)
    pd.testing.assert_index_equal(rets.index, prices.index[1:])


def test_non_positive_price_raises() -> None:
    """A non-positive price makes the log return undefined and must error."""
    prices = _prices()
    prices.iloc[2, 0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        log_returns(prices)


def test_zero_return_for_flat_series() -> None:
    """A constant price series has exactly zero log returns."""
    idx = pd.bdate_range("2021-01-01", periods=4)
    flat = pd.DataFrame({"X": [10.0, 10.0, 10.0, 10.0]}, index=idx)
    rets = log_returns(flat)
    np.testing.assert_allclose(rets["X"].to_numpy(), np.zeros(3), atol=1e-15)
