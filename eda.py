import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath('.'))

from src.data.loader import DataLoader
from src.data.universe import UniverseBuilder
from src.selection.correlation import filter_by_correlation
from src.selection.cointegration import check_cointegration_engle_granger
from src.selection.ou_model import fit_ou_process, filter_by_half_life
from src.strategy.spread import calculate_spread, calculate_zscore

def main():
    print("Initializing Data Loader and Universe Builder...")
    loader = DataLoader()
    universe = UniverseBuilder()
    
    # We will use the highly correlated TEST_PAIRS and Sector ETFs
    test_pairs = universe.get_test_pairs()
    sector_etfs = universe.get_sector_etfs()
    
    # Flatten test pairs into a list of unique tickers
    test_tickers = list(set([ticker for pair in test_pairs for ticker in pair]))
    all_tickers = list(set(test_tickers + sector_etfs))
    
    start_date = '2019-01-01'
    end_date = '2023-12-31'
    
    print(f"Fetching data for {len(all_tickers)} tickers from {start_date} to {end_date}...")
    close_prices = loader.get_close_prices(all_tickers, start_date, end_date)
    
    # Drop columns with all NaNs
    close_prices = close_prices.dropna(axis=1, how='all')
    
    # Forward fill missing values then drop remaining NaNs
    close_prices = close_prices.ffill().dropna()
    
    print(f"Data shape after cleaning: {close_prices.shape}")
    
    # 1. & 2. Correlation Filter
    print("\nRunning Correlation Filter...")
    # Using the entire dataset as a 'formation' window for this EDA
    correlated_pairs = filter_by_correlation(close_prices, min_correlation=0.70)
    print(f"Found {len(correlated_pairs)} highly correlated pairs (Pearson |rho| > 0.70).")
    
    selected_pairs = []
    
    print("\nRunning Cointegration and OU Half-Life Filters...")
    for t1, t2 in correlated_pairs:
        y = close_prices[t1]
        x = close_prices[t2]
        
        # 3. Cointegration
        is_coint, p_val, hedge_ratio = check_cointegration_engle_granger(y, x)
        
        if is_coint:
            # Spread
            spread = calculate_spread(y, x, hedge_ratio)
            
            # 5. OU Model Half-life
            theta, mu, hl = fit_ou_process(spread)
            
            if filter_by_half_life(hl):
                selected_pairs.append({
                    'Pair': f"{t1}-{t2}",
                    'Asset_Y': t1,
                    'Asset_X': t2,
                    'p_value': p_val,
                    'hedge_ratio': hedge_ratio,
                    'half_life_days': hl,
                    'spread_mean': mu
                })
                
    results_df = pd.DataFrame(selected_pairs)
    
    if results_df.empty:
        print("No pairs passed all filters.")
        return
        
    results_df = results_df.sort_values(by='p_value')
    print("\nSelected Pairs (Sorted by Cointegration p-value):")
    print(results_df.to_string(index=False))
    
    # Plot the best pair
    best_pair = results_df.iloc[0]
    y_ticker = best_pair['Asset_Y']
    x_ticker = best_pair['Asset_X']
    hr = best_pair['hedge_ratio']
    
    y_prices = close_prices[y_ticker]
    x_prices = close_prices[x_ticker]
    
    spread = calculate_spread(y_prices, x_prices, hr)
    zscore = calculate_zscore(spread, window=60)
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    ax1.plot(y_prices.index, y_prices, label=y_ticker)
    ax1.plot(x_prices.index, x_prices * hr, label=f"{x_ticker} (Hedged)")
    ax1.set_title(f"Normalized Prices: {y_ticker} vs {x_ticker}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(zscore.index, zscore, color='purple', label='Rolling 60-day Z-Score')
    ax2.axhline(2, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(-2, color='green', linestyle='--', alpha=0.5)
    ax2.axhline(0, color='black', alpha=0.5)
    ax2.set_title("Spread Z-Score")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(os.path.abspath('.'), 'best_pair_analysis.png')
    plt.savefig(plot_path)
    print(f"\nSaved analysis plot for {y_ticker}-{x_ticker} to {plot_path}")

if __name__ == "__main__":
    main()
