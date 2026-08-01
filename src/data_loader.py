"""
data_loader.py

Handles all data acquisition for the project:
1. Downloads historical price data for a list of tickers using yfinance.
2. Loads the manually-maintained fundamentals CSV (data/raw/fundamentals.csv).

Usage:
    from src.data_loader import download_price_data, load_fundamentals

    prices = download_price_data(TICKERS, start="2022-01-01", end="2025-01-01")
    fundamentals = load_fundamentals("data/raw/fundamentals.csv")
"""

import os
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None  # allows the rest of the module to be imported/tested without yfinance installed


# Default semiconductor universe. Edit this list to add/remove names before screening.
DEFAULT_TICKERS = [
    "NVDA",   # NVIDIA
    "TSM",    # Taiwan Semiconductor
    "ASML",   # ASML Holding
    "AMD",    # Advanced Micro Devices
    "INTC",   # Intel
    "QCOM",   # Qualcomm
    "AVGO",   # Broadcom
    "MU",     # Micron Technology
    "TXN",    # Texas Instruments
    "AMAT",   # Applied Materials
    "LRCX",   # Lam Research
    "KLAC",   # KLA Corporation
    "ADI",    # Analog Devices
    "MRVL",   # Marvell Technology
    "ON",     # ON Semiconductor
    "NXPI",   # NXP Semiconductors
    "STM",    # STMicroelectronics
    "SWKS",   # Skyworks Solutions
    "MCHP",   # Microchip Technology
    "ARM",    # Arm Holdings
]


def download_price_data(tickers=None, start="2022-01-01", end=None, save_path="data/raw/prices.csv"):
    """
    Downloads adjusted close prices for the given tickers using yfinance
    and saves them to a CSV for reuse (so you don't re-download every run).

    Parameters
    ----------
    tickers : list[str] or None
        List of ticker symbols. Defaults to DEFAULT_TICKERS.
    start : str
        Start date, format YYYY-MM-DD.
    end : str or None
        End date, format YYYY-MM-DD. Defaults to today if None.
    save_path : str
        Where to cache the downloaded prices.

    Returns
    -------
    pd.DataFrame
        Dates as index, tickers as columns, adjusted close prices as values.
    """
    if yf is None:
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance"
        )

    tickers = tickers or DEFAULT_TICKERS

    print(f"Downloading price data for {len(tickers)} tickers...")
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]

    # Drop any tickers that failed to download (all-NaN columns)
    data = data.dropna(axis=1, how="all")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    data.to_csv(save_path)
    print(f"Saved price data to {save_path} ({data.shape[0]} rows, {data.shape[1]} tickers)")

    return data


def load_price_data(path="data/raw/prices.csv"):
    """Loads previously downloaded price data from CSV."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No price data found at {path}. Run download_price_data() first."
        )
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_fundamentals(path="data/raw/fundamentals.csv"):
    """
    Loads the manually-maintained fundamentals CSV.

    Expected columns: ticker, name, pe_ratio, revenue_growth, gross_margin, debt_to_equity
    (see data/raw/fundamentals_template.csv for the exact format and an example row)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No fundamentals file found at {path}. "
            f"Copy fundamentals_template.csv, rename it, and fill in real figures."
        )
    return pd.read_csv(path)


if __name__ == "__main__":
    # Quick manual test: download data for the default universe over the last 3 years
    prices = download_price_data(DEFAULT_TICKERS, start="2022-01-01")
    print(prices.tail())
