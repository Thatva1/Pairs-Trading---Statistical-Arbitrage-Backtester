import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

class RegimeDetectionModel:
    """
    Uses a Gaussian Hidden Markov Model (HMM) to detect market regimes 
    from the historical spread.
    State 0 usually ends up being Low Variance (Mean-Reverting).
    State 1 usually ends up being High Variance (Diverging/Trending).
    """
    
    def __init__(self, n_states: int = 2):
        self.n_states = n_states
        # We use a 2-state Gaussian HMM
        self.model = GaussianHMM(n_components=self.n_states, covariance_type="full", n_iter=1000, random_state=42)
        self.is_fitted = False
        
        # We need to track which state corresponds to mean-reversion
        self.mean_reverting_state = 0
        
    def fit(self, spread: pd.Series):
        """
        Fits the HMM on historical spread data (formation window).
        """
        # HMM expects 2D array: (n_samples, n_features)
        X = spread.values.reshape(-1, 1)
        self.model.fit(X)
        self.is_fitted = True
        
        # Identify the mean-reverting state.
        # Mean-reverting states typically have lower variance than trending/diverging states.
        # self.model.covars_ has shape (n_components, n_features, n_features)
        variances = [self.model.covars_[i][0][0] for i in range(self.n_states)]
        
        # We assume the state with the smallest variance is the mean-reverting state.
        self.mean_reverting_state = np.argmin(variances)
        
    def predict(self, recent_spread: pd.Series) -> int:
        """
        Predicts the current regime given a recent window of spread data.
        Returns the predicted state (0 or 1).
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before calling predict.")
            
        X = recent_spread.values.reshape(-1, 1)
        # Predict hidden states for the sequence
        hidden_states = self.model.predict(X)
        
        # Return the state of the last observation
        return hidden_states[-1]
        
    def is_mean_reverting(self, recent_spread: pd.Series) -> bool:
        """
        Returns True if the current predicted state is the mean-reverting state.
        """
        current_state = self.predict(recent_spread)
        return current_state == self.mean_reverting_state
