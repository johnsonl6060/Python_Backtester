from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from data_loader import get_stock_data
from strategy import moving_average_strategy
from backtester import run_backtest

def buy_and_hold(
    data,
    initial_cash=10000,
    transaction_fee=0.001,
    slippage=0.0005
):

    """Simulate a passive long-only benchmark using the same execution engine.

    Args: data (OHLC DataFrame), initial_cash, transaction_fee, slippage.
    Returns: benchmark portfolio and executed trades as DataFrames.
    """

    data = data.copy()

    # Remain invested throughout the entire period
    data["Position"] = 1

    # Reuse the existing backtesting engine
    benchmark, benchmark_trades = run_backtest(
        data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )

    return benchmark, benchmark_trades

if __name__ == "__main__":

    ticker = "SPY"
    start_date = "2015-01-01"
    end_date = "2026-01-01"

    initial_cash = 10000
    transaction_fee = 0.001
    slippage = 0.0005

    # Retrieve historical data
    data = get_stock_data(
        ticker, start_date, end_date
    )

    # Generate moving-average signals
    strategy_data = moving_average_strategy(
        data, short=20, long=50
    )

    # Run the active trading strategy
    portfolio, trades = run_backtest(
        strategy_data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )

    # Run the passive investment strategy
    benchmark, benchmark_trades = buy_and_hold(
        strategy_data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )
    # Calculate final portfolio values
    strategy_final = portfolio["Portfolio_Value"].iloc[-1]

    benchmark_final = benchmark["Portfolio_Value"].iloc[-1]

    # Calculate total returns
    strategy_return = (
        strategy_final / initial_cash - 1
    ) * 100

    benchmark_return = (
        benchmark_final / initial_cash - 1
    ) * 100

    # Calculate excess cumulative return
    excess_return = strategy_return - benchmark_return

    # Calculate difference in portfolio value
    value_difference = strategy_final - benchmark_final

    print("\nSTRATEGY COMPARISON")
    print("-" * 45)

    print(f"SMA Final Value: ${strategy_final:,.2f}")
    print(f"Benchmark Final Value: ${benchmark_final:,.2f}")

    print(f"SMA Total Return: {strategy_return:.2f}%")
    print(f"Benchmark Total Return: {benchmark_return:.2f}%")

    print(f"Excess Return: {excess_return:.2f} percentage points")
    print(f"Portfolio Value Difference: ${value_difference:,.2f}")

    print(f"SMA Transaction Fees: ${trades['Fee'].sum():,.2f}")

    print(
        f"Benchmark Transaction Fees: "
        f"${benchmark_trades['Fee'].sum():,.2f}"
    )
    plt.figure(figsize=(14, 7))

    plt.plot(
        portfolio.index,
        portfolio["Portfolio_Value"],
        label="20/50 SMA Strategy",
        color="blue",
        linewidth=1.5
    )

    plt.plot(
        benchmark.index,
        benchmark["Portfolio_Value"],
        label="Buy-and-Hold SPY",
        color="orange",
        linewidth=1.5
    )

    plt.axhline(
        y=initial_cash,
        color="gray",
        linestyle="--",
        label="Initial Capital"
    )

    plt.title("SMA Strategy vs. Buy-and-Hold Benchmark")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "benchmark_01.png", dpi=160, bbox_inches="tight")
    plt.show()
    
    comparison = pd.DataFrame({
        "SPY_Close": strategy_data["Close"],
        "SMA_short": strategy_data["SMA_short"],
        "SMA_long": strategy_data["SMA_long"],
        "Strategy_Value": portfolio["Portfolio_Value"],
        "Benchmark_Value": benchmark["Portfolio_Value"],
        "Strategy_Return": portfolio["Cumulative_Return"],
        "Benchmark_Return": benchmark["Cumulative_Return"],
        "Position": strategy_data["Position"],
        "Trade": strategy_data["Trade"]
    })

    comparison["Excess_Return"] = (
        comparison["Strategy_Return"]
        - comparison["Benchmark_Return"]
    )

    print("\nCombined Performance Data:")
    print(comparison.tail())