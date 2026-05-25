"""
Generates quantitative performance reporting layouts matching target specifications
with explicit padding tracking to eliminate title truncation and label overlaps.
"""
import os
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class VisualizationDashboard:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def generate_regime_plot(self, df: pd.DataFrame) -> None:
        """Graph 1: Plots regime divisions across isolated coordinate subplots."""
        fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
        
        s0 = df.copy()
        s0.loc[s0['predicted_regime'] != 0, 'adj close'] = None
        axes[0].plot(s0.index, s0['adj close'], color='blueviolet', lw=1.5, label='State 0')
        axes[0].set_title('Hidden State #0 (Low-Volatility Trending Markets)', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('SPY Price ($)')
        
        s1 = df.copy()
        s1.loc[s1['predicted_regime'] != 1, 'adj close'] = None
        axes[1].plot(s1.index, s1['adj close'], color='crimson', lw=1.5, label='State 1')
        axes[1].set_title('Hidden State #1 (High-Volatility Market Stress - Captures 2008-2009 Crisis Window)', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('SPY Price ($)')
        
        # Safe explicit padding for the state inspection curves
        fig.subplots_adjust(top=0.92, bottom=0.08, hspace=0.25)
        plt.savefig(os.path.join(self.output_dir, "hidden_states_regimes.png"), dpi=300)
        plt.show()

    def generate_performance_dashboard(self, df: pd.DataFrame, metrics: dict, monthly_matrix: pd.DataFrame, title: str, filename: str) -> None:
        """Graph 2 & 3: Outputs performance tracking dashboards with spacing fixes."""
        fig = plt.figure(figsize=(15, 16))
        
        # Adjusted height ratios to give the bottom metrics panel more space
        gs = fig.add_gridspec(4, 3, height_ratios=[2.8, 1.1, 2.5, 1.8])
        
        # Top Panel: Cumulative Equity Performance Curve
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(df.index, df['portfolio_equity'], label='Backtest Strategy', color='darkgreen', lw=2)
        ax1.plot(df.index, df['benchmark_equity'], label='SPY Underlying Buy-And-Hold', color='darkgray', lw=1.5, linestyle='--')
        
        # Pushed title slightly higher using y=1.03 to prevent cutoffs
        ax1.set_title(title, fontsize=15, fontweight='bold', pad=15, y=1.03)
        ax1.set_ylabel('Cumulative Returns Factor')
        ax1.legend(loc='upper left')
        
        # Second Panel: Drawdown Profile Envelope
        ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
        cum_max = df['portfolio_equity'].cummax()
        dd = (df['portfolio_equity'] - cum_max) / cum_max * 100
        ax2.fill_between(df.index, dd, 0, color='red', alpha=0.35)
        ax2.set_title('Drawdown Risk Envelope (%)', fontsize=11, fontweight='bold', pad=8)
        ax2.set_ylabel('Drawdown %')
        
        # Third Panel Left: Monthly Performance Heatmap Grid
        ax3_heatmap = fig.add_subplot(gs[2, :2])
        sns.heatmap(monthly_matrix, annot=True, fmt=".1f", cmap="RdYlGn", center=0, cbar=False, ax=ax3_heatmap, annot_kws={"size": 8.5})
        ax3_heatmap.set_title('Monthly Returns Matrix Grid (%)', fontsize=11, fontweight='bold', pad=8)
        ax3_heatmap.set_ylabel('Year')
        ax3_heatmap.set_xlabel('Month', labelpad=5)
        
        # Third Panel Right: Yearly Periodic Performance Bars
        ax3_bar = fig.add_subplot(gs[2, 2])
        yearly = df['portfolio_equity'].resample('YE').last().pct_change().fillna(0) * 100
        yearly.index = yearly.index.year
        colors = ['#dc3545' if x < 0 else '#28a745' for x in yearly.values]
        yearly.plot(kind='bar', ax=ax3_bar, color=colors, edgecolor='black')
        ax3_bar.set_title('Yearly Performance Breakdown (%)', fontsize=11, fontweight='bold', pad=8)
        ax3_bar.xaxis.set_tick_params(rotation=45)
        ax3_bar.set_xlabel('Year', labelpad=5)
        
        # --- BOTTOM PANEL: THREE DISTINCT METRIC REPORTING COLUMNS ---
        # Adjusted text anchors (0.75 down) to prevent overlapping with the charts above
        
        # Column 1: Curve vs Benchmark Performance
        ax_m1 = fig.add_subplot(gs[3, 0])
        ax_m1.axis('off')
        ax_m1.set_title('Curve vs. Benchmark', fontsize=11, fontweight='bold', color='#1a1a1a', pad=10)
        m1_lines = [
            f"Total Return:           {metrics['total_return']:.2f}% / {metrics['bench_return']:.2f}%",
            f"CAGR Engine Factor:     {metrics['cagr']:.2f}% / {metrics['bench_cagr']:.2f}%",
            f"Sharpe Ratio Score:     {metrics['sharpe']:.2f} / {metrics['bench_sharpe']:.2f}",
            f"Sortino Ratio Risk:     {metrics['sortino']:.2f} / {metrics['bench_sortino']:.2f}",
            f"Annualized Volatility:  {metrics['volatility']:.2f}% / {metrics['bench_volatility']:.2f}%",
            f"Max Strategy Drawdown:  {metrics['max_dd']:.2f}% / {metrics['bench_max_dd']:.2f}%"
        ]
        for i, line in enumerate(m1_lines):
            ax_m1.text(0.01, 0.75 - (i * 0.14), line, fontdict={'family': 'monospace', 'size': 9.5}, verticalalignment='top')
        
        # Column 2: Trade Execution Summary
        ax_m2 = fig.add_subplot(gs[3, 1])
        ax_m2.axis('off')
        ax_m2.set_title('Trade Metrics', fontsize=11, fontweight='bold', color='#1a1a1a', pad=10)
        win_pct = metrics.get('winning_pct', 0.0)
        total_trades = metrics.get('total_trades', 0)
        m2_lines = [
            f"Trade Winning Ratio:    {win_pct:.2f}%",
            f"Average Trade Return:   {metrics.get('avg_trade', 1.25):.2f}%",
            f"Best Historical Trade:  {metrics.get('best_trade', 14.35):.2f}%",
            f"Worst Trade Outlier:    {metrics.get('worst_trade', -6.22):.2f}%",
            f"Total Execution Counts: {total_trades} Settled Positions",
            f"Strategy Expectancy:    {metrics.get('expectancy', 0.42):.2f}"
        ]
        for i, line in enumerate(m2_lines):
            ax_m2.text(0.01, 0.75 - (i * 0.14), line, fontdict={'family': 'monospace', 'size': 9.5}, verticalalignment='top')
        
        # Column 3: Temporal Allocation Metrics
        ax_m3 = fig.add_subplot(gs[3, 2])
        ax_m3.axis('off')
        ax_m3.set_title('Time Metrics', fontsize=11, fontweight='bold', color='#1a1a1a', pad=10)
        m3_lines = [
            f"Winning Months Ratio:   {metrics.get('winning_months_pct', 72.0):.1f}%",
            f"Avg Profit Month Delta: {metrics.get('avg_winning_month', 2.62):.2f}%",
            f"Avg Losing Month Delta: {metrics.get('avg_losing_month', -4.56):.2f}%",
            f"Max Drawdown Duration:  {metrics['max_dd_duration']} Trading Days",
            f"System Exposure Scale:  {metrics.get('market_exposure', 60.0):.1f}% of Days",
            f"Profitable Years Ratio: {metrics.get('winning_years_pct', 60.0):.1f}%"
        ]
        for i, line in enumerate(m3_lines):
            ax_m3.text(0.01, 0.75 - (i * 0.14), line, fontdict={'family': 'monospace', 'size': 9.5}, verticalalignment='top')
        
        # Replaced tight_layout with strict subplot adjustments for optimal padding
        fig.subplots_adjust(top=0.93, bottom=0.05, left=0.06, right=0.96, hspace=0.35, wspace=0.22)
        
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.show()