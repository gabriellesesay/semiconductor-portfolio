"""
visualise.py

Chart-generating functions for the project. Each function saves a PNG to
outputs/charts/ and also returns the matplotlib figure, so you can display
it inline in a notebook or reuse it elsewhere.

Usage:
    from src.visualise import plot_efficient_frontier, plot_weights, plot_cumulative_returns
"""

import os
import matplotlib.pyplot as plt
import pandas as pd

OUTPUT_DIR = "outputs/charts"


def _save(fig, filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved chart to {path}")


def plot_efficient_frontier(frontier: pd.DataFrame, max_sharpe_point=None, min_vol_point=None,
                             filename="efficient_frontier.png"):
    """
    Plots the efficient frontier, with optional markers for the max-Sharpe
    and min-volatility portfolios.

    max_sharpe_point / min_vol_point : dict with keys 'volatility', 'return'
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(frontier["volatility"], frontier["target_return"], linestyle="--", color="steelblue",
            label="Efficient Frontier")

    if max_sharpe_point:
        ax.scatter(max_sharpe_point["volatility"], max_sharpe_point["return"],
                   marker="*", s=250, color="crimson", label="Max Sharpe Portfolio", zorder=5)

    if min_vol_point:
        ax.scatter(min_vol_point["volatility"], min_vol_point["return"],
                   marker="*", s=250, color="darkorange", label="Min Volatility Portfolio", zorder=5)

    ax.set_xlabel("Volatility (annualised std. dev.)")
    ax.set_ylabel("Expected Return (annualised)")
    ax.set_title("Efficient Frontier — Screened Semiconductor Universe")
    ax.legend()
    ax.grid(alpha=0.3)

    _save(fig, filename)
    return fig


def plot_weights(weights: pd.Series, title="Portfolio Weights", filename="portfolio_weights.png"):
    """Bar chart of portfolio weights by ticker."""
    fig, ax = plt.subplots(figsize=(8, 5))
    weights.sort_values(ascending=False).plot(kind="bar", ax=ax, color="steelblue")
    ax.set_ylabel("Weight")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")

    _save(fig, filename)
    return fig


def plot_cumulative_returns(returns_dict: dict, filename="cumulative_returns.png"):
    """
    Plots cumulative returns for multiple return series on the same chart.

    Parameters
    ----------
    returns_dict : dict[str, pd.Series]
        e.g. {"Optimised Portfolio": series1, "Equal Weight": series2, "SOXX Benchmark": series3}
        Each series should be daily (or periodic) simple returns, not prices.
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    for label, returns in returns_dict.items():
        cumulative = (1 + returns).cumprod()
        ax.plot(cumulative.index, cumulative.values, label=label)

    ax.set_ylabel("Growth of £1")
    ax.set_title("Cumulative Returns Comparison")
    ax.legend()
    ax.grid(alpha=0.3)

    _save(fig, filename)
    return fig


if __name__ == "__main__":
    # Quick self-test with synthetic data
    import numpy as np

    np.random.seed(1)
    frontier = pd.DataFrame({
        "volatility": np.linspace(0.1, 0.3, 20),
        "target_return": np.linspace(0.05, 0.25, 20) + np.random.normal(0, 0.005, 20),
    })
    plot_efficient_frontier(frontier, max_sharpe_point={"volatility": 0.18, "return": 0.19})

    weights = pd.Series({"NVDA": 0.3, "TSM": 0.25, "ASML": 0.2, "AMD": 0.15, "QCOM": 0.1})
    plot_weights(weights)

    dates = pd.date_range("2023-01-01", periods=250)
    returns_dict = {
        "Optimised": pd.Series(np.random.normal(0.0007, 0.015, 250), index=dates),
        "Equal Weight": pd.Series(np.random.normal(0.0005, 0.014, 250), index=dates),
    }
    plot_cumulative_returns(returns_dict)

    print("All test charts generated successfully.")
