"""
Main orchestration entry point. Dynamically runs backtest evaluations 
and pops open your interactive dashboard plots.
"""
import os
from collections import deque
import pandas as pd

from src.config import PathManager, TimelineConfig, BacktestConfig
from src.data_pipeline import DataEngine
from src.models import HMMRegimeDetector
from src.event_engine import MarketEvent, OrderEvent
from src.strategy import SMACrossoverStrategy
from src.risk_manager import HMMRiskManager
from src.analytics import QuantitativeMetricsCalculator
from src.dashboard import VisualizationDashboard

def execute_event_loop(data_set: pd.DataFrame, risk_overlay: HMMRiskManager) -> tuple:
    event_queue = deque()
    strategy = SMACrossoverStrategy()
    
    portfolio_equity = []
    trade_logs = []
    current_regime_history = []
    
    # Initialize cached model arrays if the risk overlay contains an active HMM
    if risk_overlay.model and risk_overlay.use_hmm_filter:
        risk_overlay.model.prepare_test_horizon(data_set)
        
    cash = BacktestConfig.INITIAL_CAPITAL
    position = 0.0
    entry_price = 0.0
    tc_fee_factor = BacktestConfig.TRANSACTION_COST_BPS
    
    for idx, row in data_set.iterrows():
        event_queue.append(MarketEvent(idx, row))
        while event_queue:
            curr_event = event_queue.popleft()
            if curr_event.type == 'MARKET':
                # Dynamically evaluate row lookup step-by-step
                if risk_overlay.model and risk_overlay.use_hmm_filter:
                    pred_regime = risk_overlay.model.predict_state(curr_event.timestamp)
                else:
                    pred_regime = 0
                
                current_regime_history.append(pred_regime)
                
                signal = strategy.generate_signal(curr_event.data_row, curr_event.timestamp)
                if signal:
                    side_target = 'BUY' if signal.direction == 'LONG_ENTRY' else 'SELL'
                    order_attempt = OrderEvent(curr_event.timestamp, side_target)
                    
                    is_invested = (position > 0)
                    approved_order = risk_overlay.process_order(pred_regime, order_attempt, is_invested)
                    
                    if approved_order:
                        price = curr_event.data_row['adj close']
                        if approved_order.side == 'BUY':
                            position = cash / (price * (1.0 + tc_fee_factor))
                            cash = 0.0
                            entry_price = price * (1.0 + tc_fee_factor)
                            strategy.invested = True
                        elif approved_order.side == 'SELL':
                            exit_price = price * (1.0 - tc_fee_factor)
                            cash = position * exit_price
                            position = 0.0
                            trade_return = (exit_price / entry_price) - 1.0
                            trade_logs.append(trade_return)
                            strategy.invested = False
                            
        current_close = row['adj close']
        current_val = cash + (position * current_close)
        portfolio_equity.append(current_val)

    results_df = data_set.copy()
    results_df['portfolio_equity'] = portfolio_equity
    results_df['portfolio_equity'] = results_df['portfolio_equity'] / BacktestConfig.INITIAL_CAPITAL
    results_df['benchmark_equity'] = results_df['adj close'] / results_df['adj close'].iloc[0]
    results_df['predicted_regime'] = current_regime_history
    
    return results_df, trade_logs

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    active_version_dir = PathManager.resolve_next_version_dir()
    print(f"[1] Initializing Quantitative Backtest Engine Run version: {os.path.basename(active_version_dir)}")

    pipeline = DataEngine(PathManager.DATA_PATH)
    all_data = pipeline.load_clean_data()
    
    train_slice = pipeline.partition_data(all_data, TimelineConfig.TRAIN_START, TimelineConfig.TRAIN_END)
    test_slice = pipeline.partition_data(all_data, TimelineConfig.TEST_START, TimelineConfig.TEST_END)
    
    print("[2] Fitting Gaussian HMM via Variance Priors...")
    hmm_detector = HMMRegimeDetector()
    hmm_detector.train_in_sample(train_slice['returns'])
    hmm_detector.serialize(PathManager.MODEL_PATH)
    
    loaded_model = HMMRegimeDetector.deserialize(PathManager.MODEL_PATH)
    
    print("[3] Simulating Baseline Strategy (Without HMM Filter Overlay)...")
    baseline_risk = HMMRiskManager(use_hmm_filter=False, model_instance=loaded_model)
    baseline_res, baseline_trades = execute_event_loop(test_slice, baseline_risk)
    
    print("[4] Simulating Filtered Strategy (With Active HMM Risk Overlay)...")
    filtered_risk = HMMRiskManager(use_hmm_filter=True, model_instance=loaded_model)
    filtered_res, filtered_trades = execute_event_loop(test_slice, filtered_risk)
    
    print("[5] Constructing visualizations and popping interactive UI interfaces...")
    metrics_calc = QuantitativeMetricsCalculator()
    dashboard = VisualizationDashboard(active_version_dir)
    
    # Render Graph 1
    dashboard.generate_regime_plot(filtered_res)
    
    # Render Graph 2
    m_baseline = metrics_calc.evaluate_equity_curve(baseline_res['portfolio_equity'], baseline_res['benchmark_equity'], baseline_trades)
    hm_baseline = metrics_calc.build_monthly_matrix(baseline_res['portfolio_equity'])
    dashboard.generate_performance_dashboard(baseline_res, m_baseline, hm_baseline, "Trend Following Baseline System (Without HMM)", "trend_following_without_hmm.png")
    
    # Render Graph 3
    m_filtered = metrics_calc.evaluate_equity_curve(filtered_res['portfolio_equity'], filtered_res['benchmark_equity'], filtered_trades)
    hm_filtered = metrics_calc.build_monthly_matrix(filtered_res['portfolio_equity'])
    dashboard.generate_performance_dashboard(filtered_res, m_filtered, hm_filtered, "Trend Following Filter System (With HMM Overlay)", "trend_following_with_hmm.png")
    
    print(f"\nExecution complete. All three graphs saved successfully inside: {active_version_dir}")