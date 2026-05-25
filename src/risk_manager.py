"""
The defensive portfolio gatekeeper. Filters long execution orders
when high-volatility market regimes are detected.
"""
from src.event_engine import OrderEvent
from src.models import HMMRegimeDetector

class HMMRiskManager:
    def __init__(self, use_hmm_filter: bool = True, model_instance: HMMRegimeDetector = None):
        self.use_hmm_filter = use_hmm_filter
        self.model = model_instance

    def process_order(self, predicted_regime: int, base_order: OrderEvent, is_invested: bool) -> OrderEvent or None:
        if not self.use_hmm_filter:
            return base_order

        if predicted_regime == 1:  # Caught inside High Volatility regime
            if base_order.side == 'BUY' and not is_invested:
                # Long entry attempt dropped by the risk overlay
                return None
            if base_order.side == 'SELL' and is_invested:
                # Exits are permitted to reduce open risk exposure
                return base_order
        return base_order