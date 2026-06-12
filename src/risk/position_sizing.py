def calculate_kelly_fraction(win_rate: float, win_loss_ratio: float) -> float:
    """
    Calculates the Kelly Criterion fraction for position sizing.
    f* = W - [(1 - W) / R]
    where W is win rate, R is win/loss ratio (avg win / avg loss).
    """
    if win_loss_ratio <= 0:
        return 0.0
        
    kelly = win_rate - ((1.0 - win_rate) / win_loss_ratio)
    
    # Typically, traders use Half-Kelly to reduce volatility
    return max(0.0, kelly * 0.5)

def allocate_risk_parity(volatilities: list) -> list:
    """
    Allocates capital inversely proportional to volatility.
    """
    inv_vols = [1.0 / v if v > 0 else 0 for v in volatilities]
    total_inv_vol = sum(inv_vols)
    
    if total_inv_vol == 0:
        return [1.0 / len(volatilities)] * len(volatilities)
        
    weights = [iv / total_inv_vol for iv in inv_vols]
    return weights
