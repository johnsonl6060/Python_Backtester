from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from data_loader import get_stock_data
from strategy import moving_average_strategy

def run_backtest(
    data,
    initial_cash=10000,
    transaction_fee=0.001,
    slippage=0.0005
):

    """Simulate long-only execution at the open and valuation at the close.

    Args: data (DataFrame with Open, Close, Position), initial_cash (float),
        transaction_fee and slippage (proportional costs per order).
    Returns: daily portfolio DataFrame and executed trade DataFrame.
    """

    data = data.copy()

    cash = initial_cash
    shares = 0

    portfolio_history = []
    trade_history = []
    
    # Iterate through each trading day
    for date, row in data.iterrows():

        open_price = float(row["Open"])
        close_price = float(row["Close"])
        position = row["Position"]

        # Execute buy order
        if position == 1 and shares == 0:

            execution_price = open_price * (1 + slippage)

            shares_to_buy = int(
                cash / (execution_price * (1 + transaction_fee))
            )

            if shares_to_buy > 0:

                trade_value = shares_to_buy * execution_price
                fee = trade_value * transaction_fee

                cash -= trade_value + fee
                shares = shares_to_buy

                trade_history.append({
                    "Date": date,
                    "Action": "Buy",
                    "Price": execution_price,
                    "Shares": shares_to_buy,
                    "Trade_Value": trade_value,
                    "Fee": fee,
                    "Cash": cash
                })

        # Execute sell order
        elif position == 0 and shares > 0:

            execution_price = open_price * (1 - slippage)

            trade_value = shares * execution_price
            fee = trade_value * transaction_fee

            cash += trade_value - fee

            trade_history.append({
                "Date": date,
                "Action": "Sell",
                "Price": execution_price,
                "Shares": shares,
                "Trade_Value": trade_value,
                "Fee": fee,
                "Cash": cash
            })

            shares = 0

        # Calculate daily portfolio value
        portfolio_value = cash + shares * close_price

        portfolio_history.append({
            "Date": date,
            "Cash": cash,
            "Shares": shares,
            "Close": close_price,
            "Position": position,
            "Portfolio_Value": portfolio_value
        })

    # Convert portfolio history into a DataFrame
    portfolio = pd.DataFrame(portfolio_history)
    portfolio.set_index("Date", inplace=True)

    # Convert trade history into a DataFrame
    trades = pd.DataFrame(
        trade_history,
        columns=[
            "Date", "Action", "Price", "Shares",
            "Trade_Value", "Fee", "Cash"
        ]
    )

    # Calculate daily portfolio returns
    portfolio["Daily_Return"] = (
        portfolio["Portfolio_Value"].pct_change()
    )

    portfolio.iloc[0, portfolio.columns.get_loc("Daily_Return")] = (
        portfolio["Portfolio_Value"].iloc[0] / initial_cash - 1
    )

    # Calculate cumulative portfolio returns
    portfolio["Cumulative_Return"] = (
        portfolio["Portfolio_Value"] / initial_cash - 1
    )

    # Validate portfolio results
    assert (portfolio["Cash"] >= -1e-8).all()
    assert (portfolio["Shares"] >= 0).all()
    assert (portfolio["Portfolio_Value"] > 0).all()

    return portfolio, trades

if __name__ == "__main__":

    ticker = "SPY"
    start_date = "2015-01-01"
    end_date = "2026-01-01"

    initial_cash = 10000

    # Retrieve historical data
    data = get_stock_data(ticker, start_date, end_date)

    # Generate trading signals
    data = moving_average_strategy(data, short=20, long=50)

    # Run the backtest
    portfolio, trades = run_backtest(
        data,
        initial_cash=initial_cash
    )

    # Display portfolio results
    print("\nPortfolio History:")
    print(portfolio.tail())

    print("\nTrade History:")
    print(trades.head(10))

    # Calculate preliminary performance
    final_value = portfolio["Portfolio_Value"].iloc[-1]

    total_return = (final_value / initial_cash - 1) * 100

    print("\nBACKTEST RESULTS")
    print("-" * 40)

    print(f"Initial Capital: ${initial_cash:,.2f}")
    print(f"Final Portfolio Value: ${final_value:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Total Executed Trades: {len(trades)}")
    print(f"Total Transaction Fees: ${trades['Fee'].sum():,.2f}")

    print("\nBacktest validation passed.")
    
    plt.figure(figsize=(14, 7))

    plt.plot(
        portfolio.index,
        portfolio["Portfolio_Value"],
        label="20/50 SMA Strategy",
        color="blue"
    )

    plt.axhline(
        y=initial_cash,
        color="gray",
        linestyle="--",
        label="Initial Capital"
    )

    plt.title("SPY Moving Average Strategy - Portfolio Value")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "backtester_01.png", dpi=160, bbox_inches="tight")
    plt.show()