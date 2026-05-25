"""
Encapsulates Gaussian HMM modeling logic using rolling window volatility tracking
to cleanly isolate systemic market regime states like the 2008 financial crisis.
"""
import pickle
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from src.config import ModelConfig

class HMMRegimeDetector:
    def __init__(self):
        self.model = GaussianHMM(
            n_components=ModelConfig.n_components,
            covariance_type=ModelConfig.covariance_type,
            n_iter=ModelConfig.n_iter,
            random_state=ModelConfig.random_state,
            init_params="stmc" 
        )
        self.low_vol_state: int = 0
        self.high_vol_state: int = 1
        self._cached_state_series = None
        self._cached_index_map = {}

    def _extract_features(self, returns: pd.Series) -> np.ndarray:
        """Converts raw noisy daily returns into an annualized 20-day rolling volatility signal."""
        rolling_vol = returns.rolling(window=20).std() * np.sqrt(252) * 100
        # Modern pandas alignment: use explicit .bfill() instead of method='bfill'
        rolling_vol = rolling_vol.bfill()
        
        # Fallback for short arrays or uniform series
        if rolling_vol.isna().all() or np.all(rolling_vol.values == 0):
            rolling_vol = pd.Series(np.ones(len(returns)) * 15.0, index=returns.index)
        return rolling_vol.values.reshape(-1, 1)

    def train_in_sample(self, train_returns: pd.Series) -> None:
        X = self._extract_features(train_returns)
        self.model.fit(X)
        
        # Classify the high-stress state dynamically based on mean volatility
        trained_means = np.squeeze(self.model.means_)
        if trained_means[0] < trained_means[1]:
            self.low_vol_state = 0
            self.high_vol_state = 1
        else:
            self.low_vol_state = 1
            self.high_vol_state = 0
            
        print(f" -> HMM Calibration Complete. Low Vol State ID: {self.low_vol_state} (Mean: {trained_means[self.low_vol_state]:.2f}%) | High Vol State ID: {self.high_vol_state} (Mean: {trained_means[self.high_vol_state]:.2f}%)")

    def prepare_test_horizon(self, test_df: pd.DataFrame) -> None:
        """Pre-computes the out-of-sample state sequence map before running the backtest loop."""
        X = self._extract_features(test_df['returns'])
        raw_predictions = self.model.predict(X)
        
        # Map values to our normalized states (0 = Low Vol, 1 = High Vol)
        self._cached_state_series = [1 if p == self.high_vol_state else 0 for p in raw_predictions]
        self._cached_index_map = {timestamp: idx for idx, timestamp in enumerate(test_df.index)}

    def predict_state(self, timestamp) -> int:
        """Row-by-row tracking lookup method for the event loop."""
        if self._cached_state_series is not None and timestamp in self._cached_index_map:
            idx = self._cached_index_map[timestamp]
            return self._cached_state_series[idx]
        return 0 
        
    def predict_state_series(self, returns_series: pd.Series) -> list:
        """Returns the complete sequence array for data visualization tasks."""
        X = self._extract_features(returns_series)
        raw_predictions = self.model.predict(X)
        return [1 if p == self.high_vol_state else 0 for p in raw_predictions]

    def serialize(self, file_path: str) -> None:
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def deserialize(cls, file_path: str) -> 'HMMRegimeDetector':
        with open(file_path, 'rb') as f:
            return pickle.load(f)