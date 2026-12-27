from pathlib import Path

import matplotlib.pyplot as plt

from data_loader import get_stock_data


def moving_average_strategy(data, short=20, long=50):

    # Validate moving average windows
    """Generate long-only SMA crossover signals and next-day positions.

    Args: data (DataFrame with Close), short and long (window lengths).
    Returns: copied DataFrame with moving averages, signals, positions and trades.
    """

    if not 0 < short < long:
        raise ValueError("Invalid moving average windows.")

    # Create a copy of the original DataFrame
    data = data.copy()

    # Calculate simple moving averages
    data["SMA_short"] = data["Close"].rolling(short).mean()

    data["SMA_long"] = data["Close"].rolling(long).mean()

    # Generate trading signals
    data["Signal"] = (
        data["SMA_short"] > data["SMA_long"]
    ).astype(int)

    # Prevent look-ahead bias
    data["Position"] = data["Signal"].shift(
        1,
        fill_value=0
    )

    # Identify changes in position
    data["Trade"] = data["Position"].diff().fillna(0)

    return data


if __name__ == "__main__":

    # Define parameters
    ticker = "SPY"
    start_date = "2015-01-01"
    end_date = "2026-01-01"

    short = 20
    long = 50

    # Retrieve historical market data
    data = get_stock_data(ticker, start_date, end_date)

    # Apply moving average strategy
    data = moving_average_strategy(data, short, long)

    # Inspect moving averages
    print(data[["Close", "SMA_short", "SMA_long"]].tail())

    # Check warm-up period
    print(data[["SMA_short", "SMA_long"]].isna().sum())

    # Inspect trading signals
    print(
        data[["Close", "Signal", "Position", "Trade"]].tail(10)
    )

    # Extract buy and sell signals
    buy_signals = data[data["Trade"] == 1]

    sell_signals = data[data["Trade"] == -1]

    print("Number of Buy Signals:", len(buy_signals))
    print("Number of Sell Signals:", len(sell_signals))

    # Visualize moving averages
    plt.figure(figsize=(14, 7))

    plt.plot(
        data.index,
        data["Close"],
        label="Closing Price",
        alpha=0.6
    )

    plt.plot(
        data.index,
        data["SMA_short"],
        label=f"{short}-Day SMA"
    )

    plt.plot(
        data.index,
        data["SMA_long"],
        label=f"{long}-Day SMA"
    )

    plt.title(f"{ticker} Moving Average Crossover Strategy")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Price ($)")
    plt.legend()
    plt.grid(alpha=0.3)

    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "strategy_01.png", dpi=160, bbox_inches="tight")
    plt.show()

    # Visualize trading signals
    plt.figure(figsize=(14, 7))

    plt.plot(
        data.index,
        data["Close"],
        label="Closing Price",
        alpha=0.5
    )

    plt.plot(
        data.index,
        data["SMA_short"],
        label=f"{short}-Day SMA"
    )

    plt.plot(
        data.index,
        data["SMA_long"],
        label=f"{long}-Day SMA"
    )

    plt.scatter(
        buy_signals.index,
        buy_signals["Open"],
        marker="^",
        color="green",
        label="Buy",
        s=70
    )

    plt.scatter(
        sell_signals.index,
        sell_signals["Open"],
        marker="v",
        color="red",
        label="Sell",
        s=70
    )

    plt.title(f"{ticker} Trading Signals")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Price ($)")
    plt.legend()
    plt.grid(alpha=0.3)

    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "strategy_02.png", dpi=160, bbox_inches="tight")
    plt.show()
