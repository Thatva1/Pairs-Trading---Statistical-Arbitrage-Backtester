import pandas as pd
import numpy as np

def generate_signals(
    zscore: pd.Series, 
    entry_z: float = 2.0, 
    exit_z: float = 0.0, 
    stop_loss_z: float = 3.0
) -> pd.DataFrame:
    """
    Generates trading signals based on Z-score thresholds.
    
    Args:
        zscore: Series of Z-scores.
        entry_z: Threshold to enter trade (default: 2.0).
        exit_z: Threshold to exit trade (default: 0.0).
        stop_loss_z: Threshold for stop-loss divergence (default: 3.0).
        
    Returns:
        DataFrame with columns ['signal', 'position'].
        signal: +1 (Go Long Spread), -1 (Go Short Spread), 0 (Exit)
        position: Current holding position (1, -1, or 0)
    """
    df = pd.DataFrame(index=zscore.index)
    df['zscore'] = zscore
    df['signal'] = 0     # Action to take today
    df['position'] = 0   # Current state
    
    current_position = 0
    
    for i in range(1, len(zscore)):
        z = zscore.iloc[i]
        
        # We need valid values to compute signals
        if pd.isna(z):
            df.iloc[i, df.columns.get_loc('position')] = current_position
            continue
            
        # Check Stop Loss First
        if abs(z) > stop_loss_z:
            if current_position != 0:
                df.iloc[i, df.columns.get_loc('signal')] = -current_position  # Close position
                current_position = 0
                
        # Check Exits (Reverting to mean)
        elif current_position == 1 and z >= exit_z:
            df.iloc[i, df.columns.get_loc('signal')] = -1 # Close long
            current_position = 0
        elif current_position == -1 and z <= -exit_z:
            df.iloc[i, df.columns.get_loc('signal')] = 1  # Close short
            current_position = 0
            
        # Check Entries
        elif current_position == 0:
            if z < -entry_z:
                df.iloc[i, df.columns.get_loc('signal')] = 1  # Long the spread (Buy Y, Sell X)
                current_position = 1
            elif z > entry_z:
                df.iloc[i, df.columns.get_loc('signal')] = -1 # Short the spread (Sell Y, Buy X)
                current_position = -1
                
        # Record current position
        df.iloc[i, df.columns.get_loc('position')] = current_position
        
    return df
