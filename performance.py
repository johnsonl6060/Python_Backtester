from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from data_loader import get_stock_data
from strategy import moving_average_strategy
from backtester import run_backtest
from benchmark import buy_and_hold

def calculate_performance(
    portfolio,
    trades,
    initial_cash=10000,
    risk_free_rate=0.0,
    trading_days=252
):

    """Calculate portfolio return, risk and trading statistics.

    Args: portfolio and trades (DataFrames), initial_cash, annual
        risk_free_rate and trading_days (annualization factor).
    Returns: metrics dictionary and portfolio with daily risk measures.
    """

    portfolio = portfolio.copy()

    values = portfolio["Portfolio_Value"]

    # Calculate daily returns
    daily_returns = values.pct_change()

    # Include the first day's return
    daily_returns.iloc[0] = (
        values.iloc[0] / initial_cash - 1
    )

    # Total return
    final_value = values.iloc[-1]

    total_return = final_value / initial_cash - 1

    # Investment duration in years
    years = (
        portfolio.index[-1] - portfolio.index[0]
    ).days / 365.25

    # Compound annual growth rate
    cagr = (
        (final_value / initial_cash) ** (1 / years) - 1
    )

    # Annualized volatility
    annual_volatility = (
        daily_returns.std() * np.sqrt(trading_days)
    )

    # Convert annual risk-free rate to daily rate
    daily_rf = (
        (1 + risk_free_rate) ** (1 / trading_days) - 1
    )

    excess_returns = daily_returns - daily_rf

    # Sharpe ratio
    sharpe_ratio = (
        excess_returns.mean()
        / excess_returns.std()
        * np.sqrt(trading_days)
        if excess_returns.std() > 0
        else np.nan
    )

    # Downside deviation
    downside_returns = excess_returns.clip(upper=0)

    downside_deviation = (
        np.sqrt((downside_returns ** 2).mean())
        * np.sqrt(trading_days)
    )

    # Sortino ratio
    sortino_ratio = (
        excess_returns.mean() * trading_days
        / downside_deviation
        if downside_deviation > 0
        else np.nan
    )

    # Running portfolio maximum
    running_max = values.cummax().clip(
        lower=initial_cash
    )

    # Drawdown
    drawdown = values / running_max - 1

    max_drawdown = drawdown.min()

    # Calmar ratio
    calmar_ratio = (
        cagr / abs(max_drawdown)
        if max_drawdown < 0
        else np.nan
    )

    # Market exposure
    market_exposure = (
        portfolio["Shares"] > 0
    ).mean()

    # Transaction fees
    total_fees = trades["Fee"].sum()

    # Store additional daily metrics
    portfolio["Daily_Return"] = daily_returns
    portfolio["Running_Max"] = running_max
    portfolio["Drawdown"] = drawdown

    # Calculate 30-day rolling annualized volatility
    portfolio["Rolling_Volatility"] = (
        daily_returns.rolling(window=30).std()
        * np.sqrt(trading_days)
    )

    # Store summary metrics
    metrics = {
        "Initial Capital": initial_cash,
        "Final Portfolio Value": final_value,
        "Net Profit": final_value - initial_cash,
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Sortino Ratio": sortino_ratio,
        "Maximum Drawdown": max_drawdown,
        "Calmar Ratio": calmar_ratio,
        "Market Exposure": market_exposure,
        "Total Trades": len(trades),
        "Transaction Fees": total_fees
    }

    return metrics, portfolio

if __name__ == "__main__":

    ticker = "SPY"
    start_date = "2015-01-01"
    end_date = "2026-01-01"

    initial_cash = 10000
    transaction_fee = 0.001
    slippage = 0.0005
    risk_free_rate = 0.0

    # Retrieve historical data
    data = get_stock_data(
        ticker, start_date, end_date
    )

    # Generate trading strategy
    strategy_data = moving_average_strategy(
        data, short=20, long=50
    )

    # Run SMA backtest
    portfolio, trades = run_backtest(
        strategy_data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )

    # Run buy-and-hold benchmark
    benchmark, benchmark_trades = buy_and_hold(
        strategy_data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )

    # Calculate strategy performance
    strategy_metrics, portfolio = calculate_performance(
        portfolio,
        trades,
        initial_cash=initial_cash,
        risk_free_rate=risk_free_rate
    )

    # Calculate benchmark performance
    benchmark_metrics, benchmark = calculate_performance(
        benchmark,
        benchmark_trades,
        initial_cash=initial_cash,
        risk_free_rate=risk_free_rate
    )
    performance_table = pd.DataFrame({
        "20/50 SMA Strategy": strategy_metrics,
        "Buy-and-Hold SPY": benchmark_metrics
    })

    # Create a formatted display copy
    display_table = performance_table.copy().astype(object)

    percentage_metrics = [
        "Total Return",
        "CAGR",
        "Annualized Volatility",
        "Maximum Drawdown",
        "Market Exposure"
    ]

    currency_metrics = [
        "Initial Capital",
        "Final Portfolio Value",
        "Net Profit",
        "Transaction Fees"
    ]

    ratio_metrics = [
        "Sharpe Ratio",
        "Sortino Ratio",
        "Calmar Ratio"
    ]

    for metric in percentage_metrics:
        display_table.loc[metric] = (
            performance_table.loc[metric]
            .map(lambda x: f"{x:.2%}")
        )

    for metric in currency_metrics:
        display_table.loc[metric] = (
            performance_table.loc[metric]
            .map(lambda x: f"${x:,.2f}")
        )

    for metric in ratio_metrics:
        display_table.loc[metric] = (
            performance_table.loc[metric]
            .map(lambda x: f"{x:.3f}")
        )

    display_table.loc["Total Trades"] = (
        performance_table.loc["Total Trades"]
        .map(lambda x: f"{x:.0f}")
    )

    print("\nFINANCIAL PERFORMANCE COMPARISON")
    print("=" * 65)
    print(display_table.to_string())
    
    plt.figure(figsize=(14, 7))

    plt.plot(
        portfolio.index,
        portfolio["Drawdown"] * 100,
        label="20/50 SMA Strategy",
        color="blue"
    )

    plt.plot(
        benchmark.index,
        benchmark["Drawdown"] * 100,
        label="Buy-and-Hold SPY",
        color="orange"
    )

    plt.axhline(
        y=0,
        color="gray",
        linestyle="--"
    )

    plt.title("Portfolio Drawdown Comparison")
    plt.xlabel("Date")
    plt.ylabel("Drawdown (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "performance_01.png", dpi=160, bbox_inches="tight")
    plt.show()
    plt.figure(figsize=(14, 7))

    plt.plot(
        portfolio.index,
        portfolio["Rolling_Volatility"] * 100,
        label="20/50 SMA Strategy",
        color="blue"
    )

    plt.plot(
        benchmark.index,
        benchmark["Rolling_Volatility"] * 100,
        label="Buy-and-Hold SPY",
        color="orange"
    )

    plt.title("30-Day Rolling Annualized Volatility")
    plt.xlabel("Date")
    plt.ylabel("Annualized Volatility (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "performance_02.png", dpi=160, bbox_inches="tight")
    plt.show()
    

    output_dir = Path(__file__).resolve().parent / "exports"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export full-period summary metrics
    performance_table.T.rename_axis("Strategy").reset_index().to_csv(
        output_dir / "full_performance.csv",
        index=False
    )

    # Create daily portfolio comparison
    full_comparison = pd.DataFrame({

        "SPY_Close": strategy_data["Close"],

        "SMA_short": strategy_data["SMA_short"],

        "SMA_long": strategy_data["SMA_long"],

        "Strategy_Value": portfolio["Portfolio_Value"],

        "Benchmark_Value": benchmark["Portfolio_Value"],

        "Strategy_Daily_Return": portfolio["Daily_Return"],

        "Benchmark_Daily_Return": benchmark["Daily_Return"],

        "Strategy_Cumulative_Return":
            portfolio["Cumulative_Return"],

        "Benchmark_Cumulative_Return":
            benchmark["Cumulative_Return"],

        "Strategy_Drawdown": portfolio["Drawdown"],

        "Benchmark_Drawdown": benchmark["Drawdown"],

        "Strategy_Rolling_Volatility":
            portfolio["Rolling_Volatility"],

        "Benchmark_Rolling_Volatility":
            benchmark["Rolling_Volatility"],

        "Position": strategy_data["Position"],

        "Trade": strategy_data["Trade"]

    })

    full_comparison.to_csv(
        output_dir / "full_daily_performance.csv",
        index=True,
        index_label="Date"
    )

    print("\nFull-period performance exported successfully.")
    
    strategy_trade_export = trades.copy()
    benchmark_trade_export = benchmark_trades.copy()

    strategy_trade_export["Strategy"] = "20/50 SMA"

    benchmark_trade_export["Strategy"] = "Buy-and-Hold SPY"

    full_trade_history = pd.concat(
        [
            strategy_trade_export,
            benchmark_trade_export
        ],
        ignore_index=True
    )

    full_trade_history.to_csv(
        output_dir / "full_trade_history.csv",
        index=False
    )

    print("Full-period trade history exported successfully.")