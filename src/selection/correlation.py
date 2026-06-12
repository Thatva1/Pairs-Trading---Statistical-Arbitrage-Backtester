import pandas as pd
import numpy as np
from typing import List, Tuple

def filter_by_correlation(
    price_data: pd.DataFrame, 
    min_correlation: float = 0.70,
    window: int = 252
) -> List[Tuple[str, str]]:
    """
    Filters pairs of assets based on their rolling correlation.
    
    Args:
        price_data: DataFrame of asset prices where columns are tickers.
        min_correlation: Minimum acceptable Pearson correlation.
        window: Lookback window for correlation (default 252 trading days ~ 1 year).
        
    Returns:
        List of tuples containing highly correlated pairs (Ticker1, Ticker2).
    """
    # Calculate daily returns
    returns = price_data.pct_change().dropna()
    
    # Calculate full-sample correlation on the formation window
    # Note: In walk-forward, price_data should ONLY be the formation window data.
    corr_matrix = returns.corr()
    
    selected_pairs = []
    tickers = corr_matrix.columns
    
    # Extract upper triangle of correlation matrix to avoid duplicates and self-correlation
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            ticker1, ticker2 = tickers[i], tickers[j]
            corr_val = corr_matrix.iloc[i, j]
            
            if abs(corr_val) > min_correlation:
                selected_pairs.append((ticker1, ticker2))
                
    return selected_pairs

def get_rolling_correlation(
    series1: pd.Series, 
    series2: pd.Series, 
    window: int = 252
) -> pd.Series:
    """Calculates rolling correlation between two price series."""
    return series1.rolling(window=window).corr(series2)
