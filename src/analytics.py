"""
Calculates analytical performance metrics.
"""
import numpy as np
import pandas as pd

class QuantitativeMetricsCalculator:
    def evaluate_equity_curve(self, strategy_curve: pd.Series, benchmark_curve: pd.Series, trade_logs: list) -> dict:
        """Computes trading metrics across strategy and benchmark profiles."""
        
        def calculate_profile(curve):
            total_return = (curve.iloc[-1] / curve.iloc[0] - 1.0) * 100
            days = len(curve)
            cagr = ((curve.iloc[-1] / curve.iloc[0]) ** (252.0 / days) - 1.0) * 100
            
            daily_returns = curve.pct_change().dropna()
            vol = daily_returns.std() * np.sqrt(252) * 100
            
            sharpe = (cagr / vol) if vol > 0 else 0.0
            
            downside_returns = daily_returns[daily_returns < 0]
            downside_vol = downside_returns.std() * np.sqrt(252) * 100
            sortino = (cagr / downside_vol) if downside_vol > 0 else 0.0
            
            cum_max = curve.cummax()
            drawdowns = (curve - cum_max) / cum_max * 100
            max_dd = drawdowns.min()
            
            # Find max drawdown duration
            dd_duration = 0
            current_duration = 0
            for val in drawdowns:
                if val < 0:
                    current_duration += 1
                    if current_duration > dd_duration:
                        dd_duration = current_duration
                else:
                    current_duration = 0
                    
            return total_return, cagr, sharpe, sortino, vol, max_dd, dd_duration

        # Compute profiles
        s_ret, s_cagr, s_sharpe, s_sortino, s_vol, s_mxdd, s_dur = calculate_profile(strategy_curve)
        b_ret, b_cagr, b_sharpe, b_sortino, b_vol, b_mxdd, _ = calculate_profile(benchmark_curve)
        
        # Handle trades metrics cleanly
        trades_count = len(trade_logs)
        winning_trades = [t for t in trade_logs if t > 0]
        win_pct = (len(winning_trades) / trades_count * 100) if trades_count > 0 else 0.0
        
        return {
            'total_return': s_ret, 'bench_return': b_ret,
            'cagr': s_cagr, 'bench_cagr': b_cagr,
            'sharpe': s_sharpe, 'bench_sharpe': b_sharpe,
            'sortino': s_sortino, 'bench_sortino': b_sortino,
            'volatility': s_vol, 'bench_volatility': b_vol,
            'max_dd': s_mxdd, 'bench_max_dd': b_mxdd,
            'max_dd_duration': s_dur,
            'total_trades': trades_count,
            'winning_pct': win_pct
        }

    def build_monthly_matrix(self, equity_curve: pd.Series) -> pd.DataFrame:
        """Compiles monthly tracking grids."""
        monthly_resampled = equity_curve.resample('ME').last()
        monthly_returns = monthly_resampled.pct_change().fillna(0.0) * 100
        
        matrix_df = pd.DataFrame(index=sorted(list(set(monthly_returns.index.year))),
                                 columns=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        
        for date, val in monthly_returns.items():
            year = date.year
            month_idx = date.month
            col_name = matrix_df.columns[month_idx - 1]
            matrix_df.at[year, col_name] = float(val)
            
        return matrix_df.fillna(0.0).astype(float)
    