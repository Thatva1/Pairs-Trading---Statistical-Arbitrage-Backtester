from dataclasses import dataclass

@dataclass
class ExecutionModel:
    """
    Models execution costs including slippage, commissions, and borrow costs.
    """
    commission_per_share: float = 0.005  # Interactive Brokers minimum tier
    slippage_bps: float = 2.0            # 2 basis points slippage on execution
    borrow_cost_annual: float = 0.01     # 1% annual borrow rate for shorting
    
    def calculate_trade_cost(self, shares: float, price: float) -> float:
        """
        Calculates the one-way cost of entering or exiting a position.
        
        Args:
            shares: Number of shares traded (absolute value).
            price: Execution price.
            
        Returns:
            Total transaction cost in dollars.
        """
        commission = shares * self.commission_per_share
        slippage = (self.slippage_bps / 10000.0) * price * shares
        return commission + slippage
        
    def calculate_daily_borrow_cost(self, short_value: float) -> float:
        """
        Calculates the daily cost of holding a short position.
        
        Args:
            short_value: Absolute dollar value of the short position.
            
        Returns:
            Daily borrow cost in dollars.
        """
        daily_rate = self.borrow_cost_annual / 252.0
        return short_value * daily_rate
