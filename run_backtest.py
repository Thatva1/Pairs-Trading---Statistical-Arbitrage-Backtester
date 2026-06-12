import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath('.'))

from src.data.loader import DataLoader
from src.data.universe import UniverseBuilder
from src.backtest.engine import WalkForwardEngine
from src.analytics.performance import calculate_sharpe_ratio, calculate_max_drawdown

def main():
    print("Initializing Data Loader and Universe Builder...")
    loader = DataLoader()
    universe = UniverseBuilder()
    
    # We will use the highly correlated TEST_PAIRS and Sector ETFs
    test_pairs = universe.get_test_pairs()
    sector_etfs = universe.get_sector_etfs()
    
    test_tickers = list(set([ticker for pair in test_pairs for ticker in pair]))
    all_tickers = list(set(test_tickers + sector_etfs))
    
    start_date = '2015-01-01'
    end_date = '2023-12-31'
    
    print(f"Fetching data for {len(all_tickers)} tickers from {start_date} to {end_date}...")
    close_prices = loader.get_close_prices(all_tickers, start_date, end_date)
    close_prices = close_prices.dropna(axis=1, how='all').ffill().dropna()
    
    print(f"Data shape after cleaning: {close_prices.shape}")
    
    print("\nStarting Walk-Forward Engine...")
    engine = WalkForwardEngine(
        price_data=close_prices,
        formation_months=12,
        trading_months=6
    )
    
    equity_df = engine.run_backtest()
    
    if equity_df is None or equity_df.empty:
        print("Backtest yielded no equity curve.")
        return
        
    print("\nBacktest Results:")
    print(equity_df.tail())
    
    # Calculate simple performance metrics
    portfolio_values = equity_df['portfolio_value']
    daily_returns = portfolio_values.pct_change().dropna()
    
    sharpe = calculate_sharpe_ratio(daily_returns)
    max_dd = calculate_max_drawdown(portfolio_values)
    
    total_return = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1.0
    
    print(f"\nTotal Return: {total_return:.2%}")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_dd:.2%}")
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    ax1.plot(equity_df.index, equity_df['portfolio_value'], label='Portfolio Value')
    ax1.set_title(f"Pairs Trading Portfolio Equity Curve (Sharpe: {sharpe:.2f})")
    ax1.set_ylabel("USD")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(equity_df.index, equity_df['active_pairs'], color='orange', label='Active Pairs')
    ax2.set_title("Number of Active Positions")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(os.path.abspath('.'), 'equity_curve.png')
    plt.savefig(plot_path)
    print(f"\nSaved equity curve plot to {plot_path}")

if __name__ == "__main__":
    main()
