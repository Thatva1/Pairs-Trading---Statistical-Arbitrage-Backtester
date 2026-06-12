# Pairs Trading: Statistical Arbitrage Backtester

An institutional-grade, rigorous Statistical Arbitrage backtesting engine built in Python. This project implements a comprehensive Pairs Trading strategy that fundamentally eliminates look-ahead bias through a strict Walk-Forward Analysis methodology, and utilizes advanced state-space models (Kalman Filters) and Hidden Markov Models (HMM) to adapt to structural breaks.

## 🧠 The Core Philosophy
Many pairs trading backtests suffer from extreme look-ahead bias by selecting pairs based on their cointegration over the *entire* historical sample, and then "trading" them on that exact same data. 

This engine is built differently:
- **Walk-Forward Selection**: Pairs are rigorously selected and trained on a trailing 12-month **Formation Window**.
- **Out-of-Sample Trading**: The selected pairs are traded on a disjoint 6-month **Trading Window**.
- **Continuous Rolling**: The windows roll forward linearly through time, ensuring the system only ever trades on unseen, strictly out-of-sample data.

## ⚙️ The 5-Step Selection Pipeline
The system evaluates a universe of highly liquid sector ETFs (or equities) and filters them using a strict statistical pipeline:
1. **Universe Screening**: Liquid, highly traded assets are selected.
2. **Rolling Correlation Filter**: Isolates highly correlated assets (Pearson $|\rho| > 0.70$).
3. **Engle-Granger Cointegration**: Tests if the residual spread is stationary (p-value < 0.05).
4. **Johansen Test Hook**: Architecture is ready to expand into Tri-Arbitrage (basket of 3+ assets).
5. **Ornstein-Uhlenbeck (OU) MLE Fit**: Calculates the mean-reversion Half-Life. Only pairs with a half-life between 2 and 60 days are selected.

## 🚀 Advanced Modeling: Kalman Filter & Markov Regimes
Static pairs trading (using a fixed hedge ratio $\beta$) often breaks down out-of-sample due to structural market shifts. To solve this, the engine uses:

* **Kalman Filter (Dynamic $\beta$)**: A state-space model that updates the intercept ($\alpha$) and hedge ratio ($\beta$) row-by-row during the trading window. This allows the model to dynamically track the evolving relationship between the assets rather than relying on stale parameters.
* **Hidden Markov Model (Regime Switching)**: A 2-state Gaussian HMM trained on the formation spread. During the trading window, it uses a trailing 20-day spread to predict the current regime. If the market switches to a high-variance "Diverging" regime (e.g., a volatility shock), the engine forcefully overrides the signals and halts trading, drastically reducing drawdowns.

## 📂 Project Structure

```text
├── run_backtest.py            # Main entry point for end-to-end backtest
├── eda.py                     # Exploratory Data Analysis for pair selection
├── src/
│   ├── data/                  # Yahoo Finance Data loaders & Universe building
│   ├── selection/             # 5-Step Statistical Pipeline (Correlation, EG, OU)
│   ├── strategy/              # Signals, Kalman Filter, and HMM Regime Detection
│   ├── backtest/              # Walk-Forward Engine and Multi-Pair Portfolio Manager
│   ├── risk/                  # Position Sizing & Stop-loss logic
│   └── analytics/             # Performance metrics (Sharpe, Drawdown)
├── tests/                     # Pytest suite for statistical soundness
└── notebooks/                 # Jupyter Notebooks for interactive research
```

## 🛠️ Installation & Usage

1. **Clone the repository**
```bash
git clone https://github.com/Thatva1/Pairs-Trading---Statistical-Arbitrage-Backtester.git
cd "Pairs-Trading---Statistical-Arbitrage-Backtester"
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
# Ensure hmmlearn and pykalman are installed for advanced models
pip install hmmlearn pykalman
```

3. **Run the End-to-End Walk-Forward Backtest**
```bash
python run_backtest.py
```
This will fetch historical data, chunk it into rolling formation/trading windows, run the entire statistical pipeline, simulate trades with transaction costs, and output an `equity_curve.png`.

4. **Run Pair Selection EDA**
```bash
python eda.py
```
Outputs the statistical parameters of the best-selected pairs and generates a Z-score plot (`best_pair_analysis.png`).

## 📈 Next Steps / Roadmap
- **Tick-level / Hourly Data Integration**: The current model uses daily data. Swapping `yfinance` for an intraday provider (like Polygon or Alpaca) allows for intraday statistical arbitrage.
- **Tri-Arbitrage Execution**: Utilizing the Johansen test to trade cointegrated baskets (e.g., $Y - \beta_1 X_1 - \beta_2 X_2 = 0$).
