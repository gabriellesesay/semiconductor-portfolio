"""
optimise.py

Mean-variance (Markowitz) portfolio optimisation.

Implemented directly with numpy/scipy rather than an external optimisation
library, so the maths is fully visible and explainable — worth keeping this
transparent for a CV project, since you should be able to walk an interviewer
through exactly what's happening.

Usage:
    from src.optimise import (
        annualised_returns_and_cov, max_sharpe_portfolio,
        min_volatility_portfolio, efficient_frontier
    )

    mu, cov = annualised_returns_and_cov(prices)
    weights, perf = max_sharpe_portfolio(mu, cov)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


TRADING_DAYS = 252


def annualised_returns_and_cov(prices: pd.DataFrame, risk_free_rate: float = 0.0):
    """
    Computes annualised expected returns and the annualised covariance matrix
    from a DataFrame of daily prices (dates as index, tickers as columns).
    """
    daily_returns = prices.pct_change().dropna()
    mu = daily_returns.mean() * TRADING_DAYS
    cov = daily_returns.cov() * TRADING_DAYS
    return mu, cov


def portfolio_performance(weights, mu, cov, risk_free_rate=0.0):
    """Returns (expected_return, volatility, sharpe_ratio) for a given weight vector."""
    ret = np.dot(weights, mu)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov, weights)))
    sharpe = (ret - risk_free_rate) / vol if vol > 0 else np.nan
    return ret, vol, sharpe


def _base_constraints(n_assets):
    """Standard long-only, fully-invested constraints used across all optimisations."""
    bounds = tuple((0, 1) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    initial_guess = np.array([1 / n_assets] * n_assets)
    return bounds, constraints, initial_guess


def max_sharpe_portfolio(mu, cov, risk_free_rate=0.0):
    """
    Finds the long-only portfolio weights that maximise the Sharpe ratio.

    Returns
    -------
    weights : pd.Series (indexed by ticker)
    performance : dict with keys 'return', 'volatility', 'sharpe'
    """
    n = len(mu)
    bounds, constraints, x0 = _base_constraints(n)

    def neg_sharpe(w):
        ret, vol, sharpe = portfolio_performance(w, mu.values, cov.values, risk_free_rate)
        return -sharpe

    result = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = pd.Series(result.x, index=mu.index).clip(lower=0)
    weights = weights / weights.sum()  # renormalise to remove floating-point drift

    ret, vol, sharpe = portfolio_performance(weights.values, mu.values, cov.values, risk_free_rate)
    return weights, {"return": ret, "volatility": vol, "sharpe": sharpe}


def min_volatility_portfolio(mu, cov):
    """
    Finds the long-only portfolio weights that minimise volatility,
    regardless of expected return.
    """
    n = len(mu)
    bounds, constraints, x0 = _base_constraints(n)

    def vol_fn(w):
        return np.sqrt(np.dot(w.T, np.dot(cov.values, w)))

    result = minimize(vol_fn, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = pd.Series(result.x, index=mu.index).clip(lower=0)
    weights = weights / weights.sum()

    ret, vol, sharpe = portfolio_performance(weights.values, mu.values, cov.values)
    return weights, {"return": ret, "volatility": vol, "sharpe": sharpe}


def efficient_frontier(mu, cov, n_points=50):
    """
    Traces the efficient frontier by minimising volatility for a range of
    target returns between the min and max achievable single-asset returns.

    Returns
    -------
    pd.DataFrame with columns ['target_return', 'volatility']
    """
    n = len(mu)
    bounds, base_constraints, x0 = _base_constraints(n)

    target_returns = np.linspace(mu.min(), mu.max(), n_points)
    frontier = []

    for target in target_returns:
        constraints = base_constraints + (
            {"type": "eq", "fun": lambda w, target=target: np.dot(w, mu.values) - target},
        )

        def vol_fn(w):
            return np.sqrt(np.dot(w.T, np.dot(cov.values, w)))

        result = minimize(vol_fn, x0, method="SLSQP", bounds=bounds, constraints=constraints)
        if result.success:
            frontier.append({"target_return": target, "volatility": result.fun})

    return pd.DataFrame(frontier)


def equal_weight_portfolio(mu, cov):
    """Baseline comparison: simple 1/N equal-weighted portfolio."""
    n = len(mu)
    weights = pd.Series([1 / n] * n, index=mu.index)
    ret, vol, sharpe = portfolio_performance(weights.values, mu.values, cov.values)
    return weights, {"return": ret, "volatility": vol, "sharpe": sharpe}


if __name__ == "__main__":
    # Quick self-test using synthetic data, so this runs even without real price data
    np.random.seed(42)
    tickers = ["A", "B", "C", "D", "E"]
    synthetic_prices = pd.DataFrame(
        100 * np.cumprod(1 + np.random.normal(0.0005, 0.02, size=(500, len(tickers))), axis=0),
        columns=tickers,
    )

    mu, cov = annualised_returns_and_cov(synthetic_prices)

    w_sharpe, perf_sharpe = max_sharpe_portfolio(mu, cov)
    w_minvol, perf_minvol = min_volatility_portfolio(mu, cov)
    w_equal, perf_equal = equal_weight_portfolio(mu, cov)

    print("Max Sharpe weights:\n", w_sharpe.round(3))
    print("Max Sharpe performance:", {k: round(v, 3) for k, v in perf_sharpe.items()})
    print("\nMin Vol weights:\n", w_minvol.round(3))
    print("Min Vol performance:", {k: round(v, 3) for k, v in perf_minvol.items()})
    print("\nEqual Weight performance:", {k: round(v, 3) for k, v in perf_equal.items()})

    frontier = efficient_frontier(mu, cov, n_points=10)
    print("\nEfficient frontier sample:\n", frontier.round(3))
