import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from typing import Tuple, Optional, Dict

def check_cointegration_engle_granger(
    y: pd.Series, 
    x: pd.Series, 
    significance_level: float = 0.05
) -> Tuple[bool, float, float]:
    """
    Tests for cointegration using the Engle-Granger two-step method.
    
    Args:
        y: Dependent variable (Price of Asset A)
        x: Independent variable (Price of Asset B)
        significance_level: p-value threshold for rejecting null hypothesis.
        
    Returns:
        Tuple: (is_cointegrated (bool), p_value (float), hedge_ratio (float))
    """
    # Step 1: OLS Regression y = beta * x + alpha
    x_with_const = sm.add_constant(x)
    model = sm.OLS(y, x_with_const).fit()
    hedge_ratio = model.params.iloc[1]
    
    # Spread (residuals)
    spread = y - (model.params.iloc[0] + hedge_ratio * x)
    
    # Step 2: ADF Test on the spread
    # Null hypothesis: Spread has a unit root (is non-stationary)
    adf_result = adfuller(spread, maxlag=1, autolag='AIC')
    p_value = adf_result[1]
    
    is_cointegrated = p_value < significance_level
    
    return is_cointegrated, p_value, hedge_ratio

def check_johansen(data: pd.DataFrame, significance_level: float = 0.05) -> Dict:
    """
    Performs the Johansen test for cointegration. Useful for multi-asset baskets.
    (Placeholder hook for future basket expansion).
    
    Args:
        data: DataFrame of prices for >= 2 assets.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    
    # det_order=-1 means no constant term in the model
    # k_ar_diff=1 means 1 lag in the VAR model
    result = coint_johansen(data, det_order=-1, k_ar_diff=1)
    
    # This evaluates trace statistics and max-eigenvalue statistics
    # against critical values. Returning raw result object for now.
    return {
        "trace_stat": result.lr1,
        "max_eig_stat": result.lr2,
        "critical_values_trace": result.cvt,  # [90%, 95%, 99%]
        "critical_values_max_eig": result.cvm,
        "eigenvectors": result.evec
    }
