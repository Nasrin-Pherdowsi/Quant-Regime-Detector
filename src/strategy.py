"""
Implements a baseline trend-following strategy to evaluate risk overlays.
"""
import pandas as pd
from src.event_engine import SignalEvent

class SMACrossoverStrategy:
    def __init__(self):
        self.invested: bool = False

    def generate_signal(self, current_row: pd.Series, timestamp) -> SignalEvent or None:
        sma_10 = current_row['sma_10']
        sma_30 = current_row['sma_30']
        
        if sma_10 > sma_30 and not self.invested:
            return SignalEvent(timestamp, 'LONG_ENTRY')
        elif sma_10 < sma_30 and self.invested:
            return SignalEvent(timestamp, 'LONG_EXIT')
        return None