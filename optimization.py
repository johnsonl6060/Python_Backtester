from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from itertools import product

from data_loader import get_stock_data
from strategy import moving_average_strategy
from backtester import run_backtest
from benchmark import buy_and_hold
from performance import calculate_performance

def optimize_strategy(
    data,
    short_windows,
    long_windows,
    evaluation_start,
    evaluation_end,
    initial_cash=10000,
    transaction_fee=0.001,
    slippage=0.0005,
    risk_free_rate=0.0
):

    """Evaluate a grid of SMA windows over a specified training interval.

    Args: historical data, short_windows, long_windows, evaluation_start,
        evaluation_end, initial_cash, transaction_fee, slippage, risk_free_rate.
    Returns: metrics DataFrame ranked by descending Sharpe ratio.
    """

    results = []

    for short, long in product(
        short_windows, long_windows
    ):

        if short >= long:
            continue

        # Generate trading signals using historical data
        strategy_data = moving_average_strategy(
            data.copy(),
            short=short,
            long=long
        )

        # Restrict the backtest to the evaluation period
        strategy_data = strategy_data.loc[
            evaluation_start:evaluation_end
        ].copy()

        # Run the backtest
        portfolio, trades = run_backtest(
            strategy_data,
            initial_cash=initial_cash,
            transaction_fee=transaction_fee,
            slippage=slippage
        )

        # Calculate financial performance
        metrics, portfolio = calculate_performance(
            portfolio,
            trades,
            initial_cash=initial_cash,
            risk_free_rate=risk_free_rate
        )

        # Record moving-average parameters
        metrics["Short_Window"] = short
        metrics["Long_Window"] = long

        results.append(metrics)

        print(
            f"Completed {short}/{long} SMA | "
            f"Sharpe: {metrics['Sharpe Ratio']:.3f}"
        )

    results = pd.DataFrame(results)

    results = results.sort_values(
        by="Sharpe Ratio",
        ascending=False
    ).reset_index(drop=True)

    return results

def validate_strategies(
    data,
    candidates,
    evaluation_start,
    evaluation_end,
    initial_cash=10000,
    transaction_fee=0.001,
    slippage=0.0005,
    risk_free_rate=0.0
):

    """Evaluate shortlisted SMA configurations over a separate interval.

    Args: historical data, candidates (parameter DataFrame), evaluation_start,
        evaluation_end, initial_cash, transaction_fee, slippage, risk_free_rate.
    Returns: validation metrics ranked by descending Sharpe ratio.
    """

    results = []

    for _, candidate in candidates.iterrows():

        short = int(candidate["Short_Window"])
        long = int(candidate["Long_Window"])

        # Generate trading signals
        strategy_data = moving_average_strategy(
            data.copy(),
            short=short,
            long=long
        )

        # Select the evaluation period
        strategy_data = strategy_data.loc[
            evaluation_start:evaluation_end
        ].copy()

        # Execute backtest
        portfolio, trades = run_backtest(
            strategy_data,
            initial_cash=initial_cash,
            transaction_fee=transaction_fee,
            slippage=slippage
        )

        # Calculate performance metrics
        metrics, portfolio = calculate_performance(
            portfolio,
            trades,
            initial_cash=initial_cash,
            risk_free_rate=risk_free_rate
        )

        metrics["Short_Window"] = short
        metrics["Long_Window"] = long

        results.append(metrics)

        print(
            f"Evaluated {short}/{long} SMA | "
            f"Sharpe: {metrics['Sharpe Ratio']:.3f}"
        )

    results = pd.DataFrame(results)

    return results.sort_values(
        by="Sharpe Ratio",
        ascending=False
    ).reset_index(drop=True)

if __name__ == "__main__":

    ticker = "SPY"

    # Include additional historical data for SMA warm-up
    start_date = "2014-01-01"
    end_date = "2026-01-01"

    initial_cash = 10000
    transaction_fee = 0.001
    slippage = 0.0005
    risk_free_rate = 0.0

    short_windows = [5, 10, 15, 20, 30]
    long_windows = [50, 100, 150, 200]

    # Retrieve historical data
    data = get_stock_data(
        ticker, start_date, end_date
    )

    # Optimize using only the training period
    training_results = optimize_strategy(
        data,
        short_windows,
        long_windows,
        evaluation_start="2015-01-01",
        evaluation_end="2021-12-31",
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage,
        risk_free_rate=risk_free_rate
    )

    # Select the most relevant columns
    selected_columns = [
        "Short_Window",
        "Long_Window",
        "Final Portfolio Value",
        "Total Return",
        "CAGR",
        "Annualized Volatility",
        "Sharpe Ratio",
        "Maximum Drawdown",
        "Total Trades"
    ]

    print("\nTRAINING PERIOD OPTIMIZATION")
    print("=" * 80)

    print(
        training_results[selected_columns]
        .round(4)
        .to_string(index=False)
    )
    
    top_five = training_results.head(5).copy()

    print("\nTOP FIVE STRATEGIES")
    print("=" * 80)

    print(
        top_five[selected_columns]
        .round(4)
        .to_string(index=False)
    )

    best_strategy = training_results.iloc[0]

    print("\nBEST TRAINING STRATEGY")

    print(
        f"Short Window: "
        f"{int(best_strategy['Short_Window'])} days"
    )

    print(
        f"Long Window: "
        f"{int(best_strategy['Long_Window'])} days"
    )

    print(
        f"Sharpe Ratio: "
        f"{best_strategy['Sharpe Ratio']:.3f}"
    )

    print(
        f"CAGR: {best_strategy['CAGR']:.2%}"
    )

    print(
        f"Maximum Drawdown: "
        f"{best_strategy['Maximum Drawdown']:.2%}"
    )
    sharpe_matrix = training_results.pivot(
        index="Short_Window",
        columns="Long_Window",
        values="Sharpe Ratio"
    )

    plt.figure(figsize=(10, 7))

    plt.imshow(
        sharpe_matrix.values,
        cmap="RdYlGn",
        aspect="auto"
    )

    plt.colorbar(label="Sharpe Ratio")

    plt.xticks(
        range(len(sharpe_matrix.columns)),
        sharpe_matrix.columns
    )

    plt.yticks(
        range(len(sharpe_matrix.index)),
        sharpe_matrix.index
    )

    # Display Sharpe ratios inside each cell
    for i in range(len(sharpe_matrix.index)):

        for j in range(len(sharpe_matrix.columns)):

            plt.text(
                j,
                i,
                f"{sharpe_matrix.iloc[i, j]:.3f}",
                ha="center",
                va="center",
                color="black"
            )

    plt.title("SMA Parameter Sensitivity - Sharpe Ratio")
    plt.xlabel("Long Moving Average Window")
    plt.ylabel("Short Moving Average Window")
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "optimization_01.png", dpi=160, bbox_inches="tight")
    plt.show()
    
    # Evaluate top five training strategies
    # during the validation period

    validation_results = validate_strategies(
        data,
        top_five,
        evaluation_start="2022-01-01",
        evaluation_end="2023-12-31",
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage,
        risk_free_rate=risk_free_rate
    )

    print("\nVALIDATION PERIOD RESULTS")
    print("=" * 80)

    print(
        validation_results[selected_columns]
        .round(4)
        .to_string(index=False)
    )

    training_validation = top_five.merge(
        validation_results,
        on=["Short_Window", "Long_Window"],
        suffixes=("_Training", "_Validation")
    )

    training_validation["Sharpe_Change"] = (
        training_validation["Sharpe Ratio_Validation"]
        - training_validation["Sharpe Ratio_Training"]
    )

    comparison_columns = [
        "Short_Window",
        "Long_Window",
        "Sharpe Ratio_Training",
        "Sharpe Ratio_Validation",
        "Sharpe_Change",
        "CAGR_Training",
        "CAGR_Validation"
    ]

    print("\nTRAINING VS VALIDATION")
    print("=" * 80)

    print(
        training_validation[comparison_columns]
        .round(4)
        .to_string(index=False)
    )
    
    labels = [
        f"{int(row.Short_Window)}/{int(row.Long_Window)}"
        for _, row in training_validation.iterrows()
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(12, 7))

    plt.bar(
        x - width / 2,
        training_validation["Sharpe Ratio_Training"],
        width,
        label="Training (2015-2021)",
        color="steelblue"
    )

    plt.bar(
        x + width / 2,
        training_validation["Sharpe Ratio_Validation"],
        width,
        label="Validation (2022-2023)",
        color="orange"
    )

    plt.xticks(x, labels)

    plt.axhline(
        y=0,
        color="gray",
        linewidth=1
    )

    plt.title("Training vs. Validation Sharpe Ratios")
    plt.xlabel("Moving Average Configuration")
    plt.ylabel("Sharpe Ratio")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "optimization_02.png", dpi=160, bbox_inches="tight")
    plt.show()
    
    final_strategy = validation_results.iloc[0]

    best_short = int(final_strategy["Short_Window"])
    best_long = int(final_strategy["Long_Window"])

    print("\nFINAL SELECTED STRATEGY")
    print("=" * 50)

    print(f"Short Window: {best_short} days")
    print(f"Long Window: {best_long} days")

    print(
        f"Validation Sharpe Ratio: "
        f"{final_strategy['Sharpe Ratio']:.3f}"
    )

    print(
        f"Validation CAGR: "
        f"{final_strategy['CAGR']:.2%}"
    )

    print(
        f"Validation Maximum Drawdown: "
        f"{final_strategy['Maximum Drawdown']:.2%}"
    )
    
    # Define the final testing period
    test_start = "2024-01-01"
    test_end = "2025-12-31"

    # Generate signals for the selected strategy
    optimized_data = moving_average_strategy(
        data.copy(),
        short=best_short,
        long=best_long
    )

    # Generate signals for the original strategy
    baseline_data = moving_average_strategy(
        data.copy(),
        short=20,
        long=50
    )

    # Restrict both datasets to the testing period
    optimized_data = optimized_data.loc[
        test_start:test_end
    ].copy()

    baseline_data = baseline_data.loc[
        test_start:test_end
    ].copy()

    # Verify identical evaluation dates
    assert optimized_data.index.equals(
        baseline_data.index
    )
    
    # Run the optimized strategy
    optimized_portfolio, optimized_trades = run_backtest(
        optimized_data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )

    # Run the original strategy
    baseline_portfolio, baseline_trades = run_backtest(
        baseline_data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )

    # Run the passive benchmark
    test_benchmark, test_benchmark_trades = buy_and_hold(
        baseline_data,
        initial_cash=initial_cash,
        transaction_fee=transaction_fee,
        slippage=slippage
    )
    
    optimized_metrics, optimized_portfolio = (
        calculate_performance(
            optimized_portfolio,
            optimized_trades,
            initial_cash=initial_cash,
            risk_free_rate=risk_free_rate
        )
    )

    baseline_metrics, baseline_portfolio = (
        calculate_performance(
            baseline_portfolio,
            baseline_trades,
            initial_cash=initial_cash,
            risk_free_rate=risk_free_rate
        )
    )

    test_benchmark_metrics, test_benchmark = (
        calculate_performance(
            test_benchmark,
            test_benchmark_trades,
            initial_cash=initial_cash,
            risk_free_rate=risk_free_rate
        )
    )
    
    optimized_label = f"{best_short}/{best_long} SMA"

    test_results = pd.DataFrame({
        optimized_label: optimized_metrics,
        "20/50 SMA": baseline_metrics,
        "Buy-and-Hold SPY": test_benchmark_metrics
    })

    # Create a formatted display copy
    test_display = test_results.copy().astype(object)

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

        test_display.loc[metric] = (
            test_results.loc[metric]
            .map(lambda x: f"{x:.2%}")
        )

    for metric in currency_metrics:

        test_display.loc[metric] = (
            test_results.loc[metric]
            .map(lambda x: f"${x:,.2f}")
        )

    for metric in ratio_metrics:

        test_display.loc[metric] = (
            test_results.loc[metric]
            .map(lambda x: f"{x:.3f}")
        )

    test_display.loc["Total Trades"] = (
        test_results.loc["Total Trades"]
        .map(lambda x: f"{x:.0f}")
    )

    print("\nFINAL OUT-OF-SAMPLE TEST RESULTS")
    print("Testing Period: 2024-2025")
    print("=" * 80)

    print(test_display.to_string())
    
    plt.figure(figsize=(14, 7))

    plt.plot(
        optimized_portfolio.index,
        optimized_portfolio["Portfolio_Value"],
        label=optimized_label,
        color="green",
        linewidth=1.5
    )

    plt.plot(
        baseline_portfolio.index,
        baseline_portfolio["Portfolio_Value"],
        label="20/50 SMA",
        color="blue",
        linewidth=1.5
    )

    plt.plot(
        test_benchmark.index,
        test_benchmark["Portfolio_Value"],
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

    plt.title("Out-of-Sample Portfolio Performance (2024-2025)")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "optimization_03.png", dpi=160, bbox_inches="tight")
    plt.show()
    
    plt.figure(figsize=(14, 7))

    plt.plot(
        optimized_portfolio.index,
        optimized_portfolio["Drawdown"] * 100,
        label=optimized_label,
        color="green"
    )

    plt.plot(
        baseline_portfolio.index,
        baseline_portfolio["Drawdown"] * 100,
        label="20/50 SMA",
        color="blue"
    )

    plt.plot(
        test_benchmark.index,
        test_benchmark["Drawdown"] * 100,
        label="Buy-and-Hold SPY",
        color="orange"
    )

    plt.axhline(
        y=0,
        color="gray",
        linestyle="--"
    )

    plt.title("Out-of-Sample Drawdown Comparison (2024-2025)")
    plt.xlabel("Date")
    plt.ylabel("Drawdown (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "optimization_04.png", dpi=160, bbox_inches="tight")
    plt.show()
    
    test_comparison = pd.DataFrame({

        "SPY_Close": baseline_data["Close"],

        "Optimized_Value":
            optimized_portfolio["Portfolio_Value"],

        "Baseline_Value":
            baseline_portfolio["Portfolio_Value"],

        "Benchmark_Value":
            test_benchmark["Portfolio_Value"],

        "Optimized_Daily_Return":
            optimized_portfolio["Daily_Return"],

        "Baseline_Daily_Return":
            baseline_portfolio["Daily_Return"],

        "Benchmark_Daily_Return":
            test_benchmark["Daily_Return"],

        "Optimized_Cumulative_Return":
            optimized_portfolio["Cumulative_Return"],

        "Baseline_Cumulative_Return":
            baseline_portfolio["Cumulative_Return"],

        "Benchmark_Cumulative_Return":
            test_benchmark["Cumulative_Return"],

        "Optimized_Drawdown":
            optimized_portfolio["Drawdown"],

        "Baseline_Drawdown":
            baseline_portfolio["Drawdown"],

        "Benchmark_Drawdown":
            test_benchmark["Drawdown"],

        "Optimized_Position":
            optimized_data["Position"],

        "Baseline_Position":
            baseline_data["Position"]

    })

    print("\nCOMBINED TESTING DATA")
    print(test_comparison.tail().to_string())

    print("\nOut-of-sample testing completed.")
    

    # Create an output directory
    output_dir = Path(__file__).resolve().parent / "exports"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export training results
    training_results.to_csv(
        output_dir / "training_results.csv",
        index=False
    )

    # Export validation results
    validation_results.to_csv(
        output_dir / "validation_results.csv",
        index=False
    )

    # Export training vs. validation comparison
    training_validation.to_csv(
        output_dir / "training_validation.csv",
        index=False
    )

    # Export testing performance metrics
    test_results.T.rename_axis("Strategy").reset_index().to_csv(
        output_dir / "test_performance.csv",
        index=False
    )

    # Export daily testing data
    test_comparison.to_csv(
        output_dir / "test_daily_performance.csv",
        index=True,
        index_label="Date"
    )

    print("\nOptimization data exported successfully.")
    print(f"Export directory: {output_dir}")
    
    optimized_trade_export = optimized_trades.copy()
    baseline_trade_export = baseline_trades.copy()
    benchmark_trade_export = test_benchmark_trades.copy()

    optimized_trade_export["Strategy"] = optimized_label

    baseline_trade_export["Strategy"] = "20/50 SMA"

    benchmark_trade_export["Strategy"] = "Buy-and-Hold SPY"

    # Combine trade histories
    all_test_trades = pd.concat(
        [
            optimized_trade_export,
            baseline_trade_export,
            benchmark_trade_export
        ],
        ignore_index=True
    )

    all_test_trades.to_csv(
        output_dir / "test_trade_history.csv",
        index=False
    )

    print("Testing trade history exported successfully.")