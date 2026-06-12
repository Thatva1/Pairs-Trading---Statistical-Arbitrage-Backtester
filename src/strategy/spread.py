import pandas as pd
from typing import Union

def calculate_spread(
    y: pd.Series, 
    x: pd.Series, 
    hedge_ratio: Union[float, pd.Series]
) -> pd.Series:
    """
    Calculates the spread between two assets.
    Spread = y - hedge_ratio * x
    
    Args:
        y: Price of asset A
        x: Price of asset B
        hedge_ratio: Static float or dynamic Series (rolling/Kalman beta)
    """
    return y - hedge_ratio * x

def calculate_zscore(
    spread: pd.Series, 
    window: int = 60
) -> pd.Series:
    """
    Calculates rolling Z-score of the spread.
    Z = (Spread - Rolling_Mean) / Rolling_Std
    """
    rolling_mean = spread.rolling(window=window).mean()
    rolling_std = spread.rolling(window=window).std()
    
    zscore = (spread - rolling_mean) / rolling_std
    return zscore
