import pandas as pd
import numpy as np
import pytest

# Update sys.path or run via python -m pytest tests/ from project root
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.selection.cointegration import check_cointegration_engle_granger
from src.selection.ou_model import fit_ou_process

def test_cointegration_dummy():
    # Create two highly cointegrated random walk series
    np.random.seed(42)
    x = np.cumsum(np.random.randn(1000))
    # y is x plus some stationary noise
    y = x * 1.5 + np.random.randn(1000) * 0.5
    
    x_series = pd.Series(x)
    y_series = pd.Series(y)
    
    is_coint, p_val, hedge_ratio = check_cointegration_engle_granger(y_series, x_series)
    
    assert is_coint == True
    assert p_val < 0.05
    assert abs(hedge_ratio - 1.5) < 0.1

def test_ou_process():
    # Create a perfectly mean-reverting series
    np.random.seed(42)
    spread = np.zeros(1000)
    for i in range(1, 1000):
        # spread_t = 0.8 * spread_{t-1} + noise
        spread[i] = 0.8 * spread[i-1] + np.random.randn()
        
    theta, mu, hl = fit_ou_process(pd.Series(spread))
    
    # We expect positive theta and a measurable half-life
    assert theta > 0
    assert 0 < hl < 20  # Fast mean reversion
