# Pairs Trading: Statistical Arbitrage Backtester

A robust, walk-forward testing framework designed to rigorously evaluate statistical arbitrage strategies. This backtester specifically avoids look-ahead bias through strict formation and trading window isolation.

## Key Features

- **Walk-Forward Analysis:** 12-month formation windows and 6-month trading windows to eliminate look-ahead bias.
- **5-Step Pair Selection Pipeline:**
  1. Sector screening
  2. Rolling Pearson correlation filtering
  3. Cointegration testing (ADF / Engle-Granger)
  4. Johansen test for baskets
  5. Ornstein-Uhlenbeck (OU) half-life estimation
- **Advanced Hedge Ratios:** OLS, Rolling OLS, and Kalman Filter tracking.
- **Realistic Execution:** Models slippage, commissions, and short borrow costs.
- **Comprehensive Risk & Analytics:** Stop-loss mechanisms, position sizing, and pair-level P&L attribution.

## Setup

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Explore the research notebooks in the `notebooks/` directory.

## Architecture

See `src/` for the core implementation, including data loaders, the selection pipeline, strategy components, and the backtesting engine.
