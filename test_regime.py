import numpy as np
import pandas as pd
from src.strategy.regime import RegimeDetectionModel

def test_hmm_regime_detection():
    # 1. Generate artificial data:
    # First 500 points: Low variance (mean reverting)
    np.random.seed(42)
    low_var = np.random.normal(0, 0.5, 500)
    
    # Next 500 points: High variance (diverging)
    high_var = np.random.normal(0, 3.0, 500)
    
    # Combine
    spread = pd.Series(np.concatenate([low_var, high_var]))
    
    model = RegimeDetectionModel()
    model.fit(spread)
    
    print(f"Fitted HMM. Mean reverting state identified as: {model.mean_reverting_state}")
    
    # Predict on a recent window of low variance
    is_mr_low = model.is_mean_reverting(pd.Series(low_var[-50:]))
    print(f"Low variance window is mean-reverting? {is_mr_low}")
    assert is_mr_low == True
    
    # Predict on a recent window of high variance
    is_mr_high = model.is_mean_reverting(pd.Series(high_var[-50:]))
    print(f"High variance window is mean-reverting? {is_mr_high}")
    assert is_mr_high == False
    
    print("Regime detection test passed!")

if __name__ == "__main__":
    test_hmm_regime_detection()
