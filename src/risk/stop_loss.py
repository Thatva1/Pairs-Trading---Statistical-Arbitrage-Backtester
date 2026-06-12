import pandas as pd

def check_divergence_stop(zscore: float, threshold: float = 3.0) -> bool:
    """
    Checks if a pair has diverged beyond the acceptable stop-loss threshold.
    If |Z| > 3.0, it's often a structural break rather than a mean-reverting opportunity.
    """
    return abs(zscore) > threshold

def check_time_stop(entry_date: pd.Timestamp, current_date: pd.Timestamp, max_days: int) -> bool:
    """
    Checks if a trade has been held longer than the maximum allowed duration
    (e.g., 2x the estimated half-life).
    """
    days_held = (current_date - entry_date).days
    return days_held > max_days
