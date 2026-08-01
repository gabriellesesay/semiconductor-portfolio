"""
screen.py

Applies simple, transparent screening criteria to a fundamentals dataset
to narrow a broad universe of semiconductor stocks down to a shortlist
for portfolio construction.

Usage:
    from src.screen import screen_stocks
    shortlist, log = screen_stocks(fundamentals_df)
"""

import pandas as pd


DEFAULT_CRITERIA = {
    "min_revenue_growth": 0.0,     # exclude companies with shrinking revenue
    "min_gross_margin": 0.40,      # exclude low-margin businesses
    "max_debt_to_equity": 0.80,    # exclude heavily leveraged companies
    "min_pe_ratio": 0,             # exclude negative P/E (i.e. companies with negative earnings)
    "max_pe_ratio": 60,            # exclude extremely overvalued names
}


def screen_stocks(fundamentals: pd.DataFrame, criteria: dict = None):
    """
    Filters a fundamentals DataFrame against a set of criteria.

    Parameters
    ----------
    fundamentals : pd.DataFrame
        Must contain columns: ticker, pe_ratio, revenue_growth, gross_margin, debt_to_equity
    criteria : dict or None
        Override any of DEFAULT_CRITERIA. Unspecified keys fall back to defaults.

    Returns
    -------
    shortlist : pd.DataFrame
        Rows that passed all criteria.
    log : pd.DataFrame
        Every ticker with a pass/fail flag per criterion, useful for your README
        or a "why these stocks were excluded" appendix.
    """
    c = {**DEFAULT_CRITERIA, **(criteria or {})}

    df = fundamentals.copy()

    df["pass_revenue_growth"] = df["revenue_growth"] >= c["min_revenue_growth"]
    df["pass_gross_margin"] = df["gross_margin"] >= c["min_gross_margin"]
    df["pass_debt_to_equity"] = df["debt_to_equity"] <= c["max_debt_to_equity"]
    df["pass_pe_ratio"] = df["pe_ratio"].between(c["min_pe_ratio"], c["max_pe_ratio"])

    pass_cols = [col for col in df.columns if col.startswith("pass_")]
    df["passed_all"] = df[pass_cols].all(axis=1)

    shortlist = df[df["passed_all"]].drop(columns=pass_cols + ["passed_all"])
    log = df[["ticker", "name"] + pass_cols + ["passed_all"]]

    print(f"Screened {len(df)} stocks -> {len(shortlist)} passed all criteria.")
    return shortlist.reset_index(drop=True), log


def summarise_exclusions(log: pd.DataFrame):
    """
    Prints a short human-readable summary of why each excluded stock failed,
    handy for pasting straight into your README's screening rationale section.
    """
    excluded = log[~log["passed_all"]]
    for _, row in excluded.iterrows():
        reasons = []
        if not row["pass_revenue_growth"]:
            reasons.append("negative revenue growth")
        if not row["pass_gross_margin"]:
            reasons.append("gross margin below threshold")
        if not row["pass_debt_to_equity"]:
            reasons.append("debt/equity too high")
        if not row["pass_pe_ratio"]:
            reasons.append("P/E outside acceptable range")
        print(f"{row['ticker']} ({row['name']}): excluded — {', '.join(reasons)}")


if __name__ == "__main__":
    fundamentals = pd.read_csv("data/raw/fundamentals_template.csv")
    shortlist, log = screen_stocks(fundamentals)
    print("\nShortlist:")
    print(shortlist[["ticker", "name"]])
    print("\nExclusion reasons:")
    summarise_exclusions(log)
