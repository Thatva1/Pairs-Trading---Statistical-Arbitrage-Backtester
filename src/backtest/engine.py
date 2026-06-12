import pandas as pd
import numpy as np
from typing import List, Tuple
from datetime import timedelta

# Local imports
from src.selection.correlation import filter_by_correlation
from src.selection.cointegration import check_cointegration_engle_granger
from src.selection.ou_model import fit_ou_process, filter_by_half_life

class WalkForwardEngine:
    """
    Core engine that orchestrates the Walk-Forward Analysis to eliminate look-ahead bias.
    """
    
    def __init__(
        self, 
        price_data: pd.DataFrame, 
        formation_months: int = 12, 
        trading_months: int = 6
    ):
        """
        Args:
            price_data: DataFrame of all prices over the entire history.
            formation_months: Window size to select pairs and train parameters.
            trading_months: Window size to trade out-of-sample.
        """
        self.price_data = price_data
        self.formation_months = formation_months
        self.trading_months = trading_months
        
    def generate_windows(self) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """
        Generates pairs of (formation_start, formation_end, trading_start, trading_end).
        """
        dates = []
        
        start_date = self.price_data.index.min()
        end_date = self.price_data.index.max()
        
        current_formation_start = start_date
        
        while True:
            # Approx months to days
            formation_end = current_formation_start + pd.DateOffset(months=self.formation_months)
            trading_start = formation_end + pd.Timedelta(days=1)
            trading_end = trading_start + pd.DateOffset(months=self.trading_months)
            
            if trading_end > end_date:
                # If we have at least 1 month of trading data left, include it, then break
                if (end_date - trading_start).days > 30:
                    dates.append((current_formation_start, formation_end, trading_start, end_date))
                break
                
            dates.append((current_formation_start, formation_end, trading_start, trading_end))
            
            # Roll forward by trading window duration
            current_formation_start += pd.DateOffset(months=self.trading_months)
            
        return dates

    def run_selection_pipeline(self, formation_data: pd.DataFrame) -> List[Tuple[str, str, dict]]:
        """
        Runs the 5-step pipeline strictly on formation data.
        Returns selected pairs and their parameters.
        """
        from src.strategy.regime import RegimeDetectionModel
        from src.strategy.hedge_ratio import calculate_kalman_filter_hedge_ratio
        
        # Step 1 & 2: Correlation
        correlated_pairs = filter_by_correlation(formation_data, min_correlation=0.70)
        
        selected_pairs = []
        
        for t1, t2 in correlated_pairs:
            y = formation_data[t1]
            x = formation_data[t2]
            
            # Step 3: Cointegration
            is_coint, p_val, hedge_ratio = check_cointegration_engle_granger(y, x)
            
            if is_coint:
                # Spread
                spread = y - hedge_ratio * x
                
                # Step 5: OU Model Half-life
                theta, mu, hl = fit_ou_process(spread)
                
                if filter_by_half_life(hl):
                    # Fit Kalman Filter to get dynamic spread for the formation period
                    try:
                        kf_states = calculate_kalman_filter_hedge_ratio(y, x)
                        kf_spread = y - (kf_states['alpha'] + kf_states['beta'] * x)
                        
                        # Fit HMM Regime Model on the dynamic spread
                        regime_model = RegimeDetectionModel()
                        regime_model.fit(kf_spread)
                        
                        selected_pairs.append((t1, t2, {
                            'static_hedge_ratio': hedge_ratio,
                            'half_life': hl,
                            'regime_model': regime_model
                        }))
                    except Exception as e:
                        # Fallback if HMM/Kalman fails to converge
                        continue
                    
        return selected_pairs

    def run_backtest(self) -> pd.DataFrame:
        """
        Main loop for Walk-Forward Analysis.
        Returns the portfolio equity curve.
        """
        from src.backtest.portfolio import MultiPairPortfolio
        from src.strategy.spread import calculate_zscore
        from src.strategy.hedge_ratio import calculate_kalman_filter_hedge_ratio
        
        portfolio = MultiPairPortfolio()
        windows = self.generate_windows()
        
        for f_start, f_end, t_start, t_end in windows:
            print(f"Formation: {f_start.date()} to {f_end.date()} | Trading: {t_start.date()} to {t_end.date()}")
            
            formation_data = self.price_data.loc[f_start:f_end]
            trading_data = self.price_data.loc[t_start:t_end]
            
            if len(formation_data) < 100 or len(trading_data) < 20:
                continue
                
            # 1. Select Pairs and Train Parameters on Formation Data ONLY
            selected_pairs = self.run_selection_pipeline(formation_data)
            print(f"  Selected {len(selected_pairs)} pairs.")
            
            # 2. Trade Selected Pairs on Trading Data
            for dt, row in trading_data.iterrows():
                # For each selected pair, calculate signal and process it
                for t1, t2, params in selected_pairs:
                    regime_model = params['regime_model']
                    
                    # Lookback for Z-score and Kalman calculation
                    # We need enough data to stabilize Kalman, let's use 120 days
                    lookback_start = dt - pd.Timedelta(days=120)  
                    window_data = self.price_data.loc[lookback_start:dt]
                    
                    if len(window_data) < 60:
                        continue
                        
                    y_win = window_data[t1]
                    x_win = window_data[t2]
                    
                    try:
                        # Dynamic Kalman Beta
                        kf_states = calculate_kalman_filter_hedge_ratio(y_win, x_win)
                        current_beta = kf_states['beta'].iloc[-1]
                        
                        # Spread over the window using rolling Kalman states
                        spread_win = y_win - (kf_states['alpha'] + kf_states['beta'] * x_win)
                        
                        # Calculate Z-score based on recent 60 days
                        zscore = calculate_zscore(spread_win, window=60)
                        if len(zscore) == 0 or pd.isna(zscore.iloc[-1]):
                            continue
                            
                        current_z = zscore.iloc[-1]
                        
                        # Predict Regime using the trailing 20 days of spread
                        is_mean_reverting = regime_model.is_mean_reverting(spread_win.iloc[-20:])
                    except Exception as e:
                        continue
                    
                    # Generate signals
                    signal = 0
                    
                    if is_mean_reverting:
                        if current_z < -2.0:
                            signal = 1
                        elif current_z > 2.0:
                            signal = -1
                        elif abs(current_z) < 0.5:
                            signal = 0
                    else:
                        # If we are in a diverging regime, we forcefully exit open positions
                        # and we do not enter new ones.
                        signal = 0
                        
                    # Stop loss logic overrides all
                    if abs(current_z) > 3.0:
                        signal = 0
                        
                    price_y = row[t1]
                    price_x = row[t2]
                    
                    if not pd.isna(price_y) and not pd.isna(price_x):
                        portfolio.process_signal(dt, (t1, t2), signal, price_y, price_x, current_beta)
                        
                # Record daily state
                portfolio.record_state(dt, row)
                
        print("Backtest complete.")
        return portfolio.get_equity_curve_df()
