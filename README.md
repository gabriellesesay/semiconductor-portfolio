# Semiconductor Equity Screening and Portfolio Optimisation

A Python project that screens a universe of ~20 publicly listed semiconductor
companies against a set of fundamental criteria, then constructs an optimised
portfolio from the shortlist using mean-variance (Markowitz) optimisation.

## Why semiconductors?

The sector sits at the centre of AI infrastructure demand, has highly varied
balance sheets and margins across sub-segments (fabless design vs. foundries
vs. equipment makers), and offers a genuinely interesting screening problem —
not just "buy the biggest names."

## What this project does

1. **Screening** — applies transparent, rules-based filters (revenue growth,
   gross margin, leverage, valuation) to narrow ~20 names down to a shortlist.
2. **Optimisation** — computes the max-Sharpe and minimum-volatility
   portfolios from the shortlist using mean-variance optimisation, and traces
   the efficient frontier.
3. **Evaluation** — backtests the optimised portfolio against an equal-weight
   baseline and the SOXX semiconductor ETF as a benchmark.

## Project structure

```
semiconductor-portfolio/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                       # price data, fundamentals
│   └── processed/                 # shortlist, weights, frontier outputs
├── notebooks/
│   ├── 01_screening.ipynb
│   ├── 02_optimisation.ipynb
│   └── 03_results_and_charts.ipynb
├── src/
│   ├── data_loader.py
│   ├── screen.py
│   ├── optimise.py
│   └── visualise.py
└── outputs/
    └── charts/
```

## Setup

```bash
git clone https://github.com/gabriellesesay/semiconductor-portfolio.git
cd semiconductor-portfolio
pip install -r requirements.txt
```

## How to run

1. **Fill in real fundamentals data.**
   `data/raw/fundamentals_template.csv` contains illustrative placeholder
   figures for 20 semiconductor tickers — replace these with real reported
   figures before drawing any conclusions. Good free sources: company 10-Ks,
   [stockanalysis.com](https://stockanalysis.com), or
   [companiesmarketcap.com](https://companiesmarketcap.com). Save your
   completed file as `data/raw/fundamentals.csv`.

2. **Run the notebooks in order:**
   - `01_screening.ipynb` — applies screening criteria, saves the shortlist
   - `02_optimisation.ipynb` — downloads prices, runs the optimisation
   - `03_results_and_charts.ipynb` — backtests and generates final charts

Each notebook saves its outputs to `data/processed/` so later notebooks can
be re-run independently without repeating earlier steps.

## Methodology notes

- **Screening criteria** (edit in `src/screen.py`):
  revenue growth ≥ 0%, gross margin ≥ 40%, debt/equity ≤ 0.80,
  P/E between 0 and 60. These are intentionally simple and transparent
  rather than a black-box score — the goal is to be able to explain exactly
  why any given stock passed or failed.
- **Optimisation**: long-only, fully-invested mean-variance optimisation via
  `scipy.optimize`, implemented directly rather than through a library, so
  every step of the maths is visible and explainable.
- **Limitations**: this is an educational project, not investment advice.
  It uses a small sample of historical data, doesn't account for transaction
  costs or taxes, and mean-variance optimisation is known to be sensitive to
  input estimation error — worth mentioning if this comes up in an interview,
  since acknowledging the limitations of the approach is itself a sign of
  understanding it properly.

## Key finding
The mean-variance optimised (max-Sharpe) portfolio achieved a Sharpe ratio of 1.29, compared to 0.84 for a naive equal-weighted portfolio of the same 9 screened stocks, which is nearly 1.5x higher risk-adjusted return. However, the optimised portfolio was highly concentrated, allocating ~55% to Micron (MU) and ~45% to NVIDIA (NVDA), with 0% in the remaining seven stocks. This illustrates a well-known limitation of unconstrained mean-variance optimisation: it will happily sacrifice diversification entirely if doing so maximises the objective function over the historical sample. A natural extension would be to add per-stock weight caps (e.g. max 20-25%) to force a more diversified, and arguably more realistic, solution.

It's also worth noting that this backtest is in-sample: expected returns and covariance were estimated using the same historical window (2022-2026) used to evaluate performance, so the reported outperformance is optimistic by construction. A more rigorous approach would use a walk-forward methodology, re-estimating inputs periodically and testing only on unseen future data.

## Possible extensions

- Add a rolling/walk-forward backtest instead of a single static optimisation
- Test sensitivity of the optimised weights to small changes in expected
  return assumptions
- Add sector-relative screening (e.g. compare each company only against
  other semiconductor equipment makers, not the whole sector)
