import pandas as pd
import numpy as np

def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Calculates Maximum Drawdown of an equity curve."""
    roll_max = equity_curve.cummax()
    drawdown = equity_curve / roll_max - 1.0
    return drawdown.min()

def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods: int = 252) -> float:
    """Calculates Annualized Sharpe Ratio."""
    mean_return = returns.mean() * periods
    volatility = returns.std() * np.sqrt(periods)
    
    if volatility == 0:
        return 0.0
        
    return (mean_return - risk_free_rate) / volatility

def calculate_calmar_ratio(returns: pd.Series, equity_curve: pd.Series, periods: int = 252) -> float:
    """Calculates Calmar Ratio (Annual Return / Max Drawdown)."""
    annualized_return = returns.mean() * periods
    max_dd = calculate_max_drawdown(equity_curve)
    
    if max_dd == 0:
        return 0.0
        
    return annualized_return / abs(max_dd)
