from typing import Dict, List, Tuple
import pandas as pd
from src.backtest.execution import ExecutionModel

class MultiPairPortfolio:
    """
    Manages a portfolio of multiple pairs, tracking capital allocation, 
    cash, and pair-level performance.
    """
    
    def __init__(self, initial_capital: float = 100000.0, max_pairs: int = 10):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.max_pairs = max_pairs
        self.execution = ExecutionModel()
        
        # Dict to track active pairs and their positions
        # Key: tuple (tickerA, tickerB), Value: dict of position details
        self.active_positions: Dict[Tuple[str, str], dict] = {}
        
        # History for performance attribution
        self.equity_curve: List[dict] = []
        
    def get_allocation_per_pair(self) -> float:
        """Returns the dollar amount to allocate to a new pair."""
        return self.initial_capital / self.max_pairs

    def process_signal(self, date: pd.Timestamp, pair: Tuple[str, str], signal: int, 
                       price_y: float, price_x: float, hedge_ratio: float):
        """
        signal: 1 (Long Y, Short X), -1 (Short Y, Long X), 0 (Close)
        """
        # If we already have a position, and the signal is 0 or opposite, close it
        if pair in self.active_positions:
            pos = self.active_positions[pair]
            if signal == 0 or signal != pos['signal']:
                self._close_position(date, pair, price_y, price_x)
                
        # If we don't have a position and signal is non-zero, and we have room, open it
        if signal != 0 and pair not in self.active_positions and len(self.active_positions) < self.max_pairs:
            self._open_position(date, pair, signal, price_y, price_x, hedge_ratio)

    def _open_position(self, date: pd.Timestamp, pair: Tuple[str, str], signal: int, 
                       price_y: float, price_x: float, hedge_ratio: float):
        allocation = self.get_allocation_per_pair()
        
        # Split allocation evenly between Y and X legs
        leg_allocation = allocation / 2.0
        
        qty_y = leg_allocation / price_y
        # In a perfect hedge, dollar value of X is leg_allocation, but statistically qty_x = qty_y * hr
        # For statistical arbitrage, we hedge the beta.
        qty_x = qty_y * hedge_ratio
        
        # Calculate costs
        cost_y = self.execution.calculate_trade_cost(qty_y, price_y)
        cost_x = self.execution.calculate_trade_cost(qty_x, price_x)
        self.cash -= (cost_y + cost_x)
        
        self.active_positions[pair] = {
            'signal': signal,
            'qty_y': qty_y,
            'qty_x': qty_x,
            'entry_price_y': price_y,
            'entry_price_x': price_x,
            'entry_date': date
        }

    def _close_position(self, date: pd.Timestamp, pair: Tuple[str, str], 
                        price_y: float, price_x: float):
        pos = self.active_positions[pair]
        
        # Calculate PnL based on signal
        if pos['signal'] == 1:
            # Long Y, Short X
            pnl_y = (price_y - pos['entry_price_y']) * pos['qty_y']
            pnl_x = (pos['entry_price_x'] - price_x) * pos['qty_x']
        else:
            # Short Y, Long X
            pnl_y = (pos['entry_price_y'] - price_y) * pos['qty_y']
            pnl_x = (price_x - pos['entry_price_x']) * pos['qty_x']
            
        # Costs
        cost_y = self.execution.calculate_trade_cost(pos['qty_y'], price_y)
        cost_x = self.execution.calculate_trade_cost(pos['qty_x'], price_x)
        
        # Return PnL - Costs to cash
        net_pnl = pnl_y + pnl_x - cost_y - cost_x
        self.cash += net_pnl
        
        del self.active_positions[pair]

    def record_state(self, date: pd.Timestamp, current_prices: pd.Series):
        """Records daily equity curve state."""
        total_value = self.cash
        for pair, pos in self.active_positions.items():
            t_y, t_x = pair
            price_y = current_prices[t_y] if t_y in current_prices.index else pos['entry_price_y']
            price_x = current_prices[t_x] if t_x in current_prices.index else pos['entry_price_x']
            
            # Unrealized PnL
            if pos['signal'] == 1:
                pnl_y = (price_y - pos['entry_price_y']) * pos['qty_y']
                pnl_x = (pos['entry_price_x'] - price_x) * pos['qty_x']
            else:
                pnl_y = (pos['entry_price_y'] - price_y) * pos['qty_y']
                pnl_x = (price_x - pos['entry_price_x']) * pos['qty_x']
            
            # Borrow costs for short leg
            short_value = pos['qty_x'] * price_x if pos['signal'] == 1 else pos['qty_y'] * price_y
            borrow_cost = self.execution.calculate_daily_borrow_cost(short_value)
            self.cash -= borrow_cost
            
            # Add unrealized pnl to cash to get mark-to-market value
            total_value += pnl_y + pnl_x
            
        self.equity_curve.append({
            'date': date,
            'portfolio_value': total_value,
            'cash': self.cash,
            'active_pairs': len(self.active_positions)
        })

    def get_equity_curve_df(self) -> pd.DataFrame:
        df = pd.DataFrame(self.equity_curve)
        if not df.empty:
            df.set_index('date', inplace=True)
        return df
