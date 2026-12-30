"""Unit tests for vectorised financial analytics."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.metrics import (
    annualised_vol,
    correlation_matrix,
    daily_returns,
    drawdown,
    sharpe_ratio,
    var_hist,
)


@pytest.fixture
def sample_prices() -> pd.Series:
    idx = pd.bdate_range("2026-01-01", periods=6)
    return pd.Series([100.0, 105.0, 102.0, 98.0, 104.0, 110.0], index=idx)


@pytest.fixture
def sample_returns(sample_prices: pd.Series) -> pd.Series:
    return daily_returns(sample_prices)


def test_drawdown_is_never_positive(sample_prices: pd.Series) -> None:
    dd = drawdown(sample_prices)
    assert (dd <= 0.0).all()
    assert np.isclose(dd.min(), 98.0 / 105.0 - 1.0)


def test_annualised_vol_positive(sample_returns: pd.Series) -> None:
    assert annualised_vol(sample_returns) > 0.0


@pytest.mark.parametrize("level", [0.95, 0.99])
def test_var_is_positive_loss(level: float, sample_returns: pd.Series) -> None:
    assert var_hist(sample_returns, level=level) > 0.0


def test_sharpe_ratio_zero_vol() -> None:
    assert sharpe_ratio(pd.Series([0.0, 0.0, 0.0, 0.0])) == 0.0


def test_correlation_matrix_ones(sample_returns: pd.Series) -> None:
    corr = correlation_matrix(pd.DataFrame({"A": sample_returns, "B": sample_returns * 2.0}))
    assert np.isclose(corr.loc["A", "B"], 1.0)
