"""
Handles robust data ingestion, live downloading via yfinance, parquet storage,
and quantitative feature engineering.
"""
import os
import pandas as pd
import numpy as np
import yfinance as yf
from src.config import TimelineConfig

class DataEngine:
    def __init__(self, file_path: str):
        self.file_path = file_path
        
    def download_and_save_parquet(self) -> None:
        """Fetches directly from yfinance and commits to a Parquet file footprint."""
        print(f" -> Accessing yfinance server to pull SPY dataset...")
        df = yf.download("SPY", start=TimelineConfig.FETCH_START, end=TimelineConfig.FETCH_END)
        
        if df.empty:
            raise ValueError("Downloaded dataset from yfinance is empty. Verify connection.")
            
        # Standardize MultiIndex column names often returned by newer yfinance formats
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df.columns = [str(col).lower() for col in df.columns]
        
        # Ensure the output directory structure is present
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        df.to_parquet(self.file_path)
        print(f" -> Success: Persisted master Parquet profile cleanly to: {self.file_path}")

    def load_clean_data(self) -> pd.DataFrame:
        if not os.path.exists(self.file_path):
            self.download_and_save_parquet()
            
        df = pd.read_parquet(self.file_path)
        df.columns = [col.lower() for col in df.columns]
        df = df.sort_index()
        
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
            
        # Target column assignment (handling 'adj close' vs 'adj_close' configurations)
        target_col = 'adj close' if 'adj close' in df.columns else 'adj_close'
        if target_col not in df.columns and 'close' in df.columns:
            target_col = 'close'
            
        # Primary returns formulation
        df['returns'] = df[target_col].pct_change()
        df['log_returns'] = np.log(df[target_col] / df[target_col].shift(1))
        
        # Strategy technical indicators
        df['sma_10'] = df[target_col].rolling(window=10).mean()
        df['sma_30'] = df[target_col].rolling(window=30).mean()
        
        # Retain canonical price key for strategy backtests
        df['adj close'] = df[target_col]
        
        return df.dropna()

    @staticmethod
    def partition_data(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
        """Slices historical windows cleanly with zero future looking bias."""
        return df.loc[start_date:end_date].copy()