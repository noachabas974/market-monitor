"""Vectorised financial risk and performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_returns(prices: pd.Series) -> pd.Series:
    """Compute simple daily returns as decimals (0.01 = 1%)."""
    if len(prices) < 2:
        raise ValueError("At least two price observations are required")
    return prices.astype(float).pct_change().dropna()


def annualised_vol(returns: pd.Series, periods: int = 252) -> float:
    """Compute annualised volatility of simple returns (decimal)."""
    if returns.empty:
        raise ValueError("Returns series is empty")
    return float(returns.std(ddof=1) * np.sqrt(periods))


def drawdown(prices: pd.Series) -> pd.Series:
    """Compute peak-to-trough drawdown series (always <= 0.0, decimal)."""
    if prices.empty:
        raise ValueError("Prices series is empty")
    clean = prices.astype(float)
    return clean / clean.cummax() - 1.0


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods: int = 252) -> float:
    """Compute annualised Sharpe ratio assuming daily returns and annual risk-free rate."""
    if returns.empty:
        raise ValueError("Returns series is empty")
    excess = returns - rf / periods
    std = float(excess.std(ddof=1))
    if std == 0.0:
        return 0.0
    return float(excess.mean() / std * np.sqrt(periods))


def var_hist(returns: pd.Series, level: float = 0.99) -> float:
    """Compute historical Value-at-Risk at confidence level (positive loss)."""
    if returns.empty:
        raise ValueError("Returns series is empty")
    if not 0.0 < level < 1.0:
        raise ValueError("Confidence level must be between 0 and 1")
    return float(-returns.quantile(1.0 - level))


def correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise return correlation matrix across instruments."""
    return returns_df.corr()
