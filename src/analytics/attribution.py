import pandas as pd
from typing import Dict, Tuple

class AttributionAnalyzer:
    """
    Decomposes P&L to individual pairs to see which relationships 
    drove portfolio performance.
    """
    
    def __init__(self):
        self.pair_pnl: Dict[Tuple[str, str], float] = {}
        
    def record_trade(self, pair: Tuple[str, str], pnl: float):
        """Records realized PnL for a pair after a round-trip trade."""
        if pair not in self.pair_pnl:
            self.pair_pnl[pair] = 0.0
        self.pair_pnl[pair] += pnl
        
    def get_top_performing_pairs(self, top_n: int = 5) -> list:
        """Returns the top N performing pairs."""
        sorted_pairs = sorted(self.pair_pnl.items(), key=lambda item: item[1], reverse=True)
        return sorted_pairs[:top_n]
        
    def get_worst_performing_pairs(self, bottom_n: int = 5) -> list:
        """Returns the worst N performing pairs."""
        sorted_pairs = sorted(self.pair_pnl.items(), key=lambda item: item[1])
        return sorted_pairs[:bottom_n]
