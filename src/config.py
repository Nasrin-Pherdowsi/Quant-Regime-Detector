"""
System-wide configuration definitions for data paths, model metadata, 
and transaction execution costs.
"""
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelConfig:
    n_components: int = 2
    covariance_type: str = "full"
    n_iter: int = 5000  
    random_state: int = 101  

@dataclass(frozen=True)
class TimelineConfig:
    FETCH_START: str = "1993-01-01"
    FETCH_END: str = "2015-01-05"
    TRAIN_START: str = "1993-01-29"
    TRAIN_END: str = "2004-12-31"
    TEST_START: str = "2005-01-01"
    TEST_END: str = "2014-12-31"

@dataclass(frozen=True)
class BacktestConfig:
    INITIAL_CAPITAL: float = 100000.0
    TRANSACTION_COST_BPS: float = 0.0010  

class PathManager:
    DATA_PATH: str = "data/SPY_daily_history.parquet"
    MODEL_PATH: str = "models/gaussian_hmm_regime_model.pkl"
    BASE_RUNS_DIR: str = "backtest_runs"

    @classmethod
    def resolve_next_version_dir(cls) -> str:
        """Scans the directory tree to create a unique versioned folder folder."""
        os.makedirs(cls.BASE_RUNS_DIR, exist_ok=True)
        version = 1
        while True:
            target_path = os.path.join(cls.BASE_RUNS_DIR, f"version_{version}")
            if not os.path.exists(target_path):
                os.makedirs(target_path, exist_ok=True)
                return target_path
            version += 1