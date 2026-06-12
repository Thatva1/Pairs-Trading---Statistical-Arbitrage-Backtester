import pandas as pd
import numpy as np
import statsmodels.api as sm
from pykalman import KalmanFilter
from typing import Union

def calculate_ols_hedge_ratio(y: pd.Series, x: pd.Series) -> float:
    """
    Calculates static hedge ratio using Ordinary Least Squares (OLS).
    Model: y = alpha + beta * x
    Returns beta.
    """
    x_with_const = sm.add_constant(x)
    model = sm.OLS(y, x_with_const).fit()
    return model.params.iloc[1]

def calculate_rolling_ols_hedge_ratio(
    y: pd.Series, 
    x: pd.Series, 
    window: int = 60
) -> pd.Series:
    """
    Calculates rolling hedge ratio using Rolling OLS.
    """
    from statsmodels.regression.rolling import RollingOLS
    
    x_with_const = sm.add_constant(x)
    model = RollingOLS(y, x_with_const, window=window)
    rolling_res = model.fit()
    
    # Extract the rolling beta
    # Index 1 corresponds to the independent variable x (not the constant)
    return rolling_res.params.iloc[:, 1]

def calculate_kalman_filter_hedge_ratio(y: pd.Series, x: pd.Series) -> pd.DataFrame:
    """
    Calculates dynamic hedge ratio using a Kalman Filter.
    Treats the hedge ratio (beta) and intercept (alpha) as hidden states.
    
    y_t = alpha_t + beta_t * x_t + e_t  (Observation equation)
    alpha_t = alpha_{t-1} + u_t          (State equation for intercept)
    beta_t = beta_{t-1} + v_t            (State equation for slope)
    
    Returns DataFrame with columns ['alpha', 'beta'].
    """
    # Construct observation matrix: each row is [1, x_t]
    obs_mat = np.vstack([np.ones(len(x)), x.values]).T[:, np.newaxis]
    
    # Initialize Kalman Filter
    # Transition matrices = Identity (states are random walks)
    # Observation matrices = obs_mat (maps states to observations)
    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=2,
        initial_state_mean=np.zeros(2),
        initial_state_covariance=np.ones((2, 2)),
        transition_matrices=np.eye(2),
        observation_matrices=obs_mat,
        observation_covariance=1.0,
        transition_covariance=np.eye(2) * 1e-4  # Adjust process noise variance here
    )
    
    # Run the filter
    state_means, state_covs = kf.filter(y.values)
    
    return pd.DataFrame(
        state_means,
        index=y.index,
        columns=['alpha', 'beta']
    )
