"""
Event types passed into the chronological simulation queue engine.
"""
class Event:
    pass

class MarketEvent(Event):
    def __init__(self, timestamp, data_row):
        self.type = 'MARKET'
        self.timestamp = timestamp
        self.data_row = data_row

class SignalEvent(Event):
    def __init__(self, timestamp, direction: str):
        self.type = 'SIGNAL'
        self.timestamp = timestamp
        self.direction = direction  # 'LONG_ENTRY' or 'LONG_EXIT'

class OrderEvent(Event):
    def __init__(self, timestamp, side: str, order_type: str = 'MARKET'):
        self.type = 'ORDER'
        self.timestamp = timestamp
        self.side = side  # 'BUY' or 'SELL'
        self.order_type = order_type