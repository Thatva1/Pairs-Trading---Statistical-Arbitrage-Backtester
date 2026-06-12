import numpy as np
import pandas as pd
from typing import Tuple

def fit_ou_process(spread: pd.Series) -> Tuple[float, float, float]:
    """
    Fits an Ornstein-Uhlenbeck (OU) process to a spread using Maximum Likelihood Estimation (MLE)
    via OLS regression.
    
    The discrete time OU process (AR(1)) is:
    Spread(t) = a + b * Spread(t-1) + error
    
    Where continuous time parameters are:
    theta (mean reversion rate) = -log(b) / dt
    mu (long term mean) = a / (1 - b)
    
    Args:
        spread: Price spread series.
        
    Returns:
        Tuple of (theta, mu, half_life)
    """
    y = spread.values[1:]
    x = spread.values[:-1]
    
    # OLS regression: y = a + b*x
    x_matrix = np.vstack([np.ones(len(x)), x]).T
    a, b = np.linalg.lstsq(x_matrix, y, rcond=None)[0]
    
    # Calculate continuous OU parameters
    # Assuming dt = 1 (daily data)
    dt = 1.0
    
    if b <= 0 or b >= 1:
        # If b >= 1, the process is not mean-reverting (explosive or random walk)
        # If b <= 0, it oscillates around mean each step.
        return 0.0, 0.0, np.inf
        
    theta = -np.log(b) / dt
    mu = a / (1 - b)
    
    # Half-life = ln(2) / theta
    half_life = np.log(2) / theta
    
    return theta, mu, half_life

def filter_by_half_life(
    half_life: float, 
    min_days: float = 2.0, 
    max_days: float = 60.0
) -> bool:
    """
    Checks if the computed half-life falls within the acceptable range.
    
    Args:
        half_life: Estimated half-life in days.
        min_days: Minimum acceptable half-life.
        max_days: Maximum acceptable half-life.
        
    Returns:
        bool: True if acceptable, False otherwise.
    """
    return min_days <= half_life <= max_days
