import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from pathlib import Path

def get_stock_data(ticker, start_date, end_date):

    # Download historical market data
    """Download adjusted historical OHLC data from Yahoo Finance.

    Args: ticker (str), start_date (str), end_date (str, exclusive).
    Returns: chronologically sorted DataFrame with daily returns.
    Raises: ValueError for empty, duplicate, missing or nonpositive prices.
    """

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        multi_level_index=False
    )

    # Sort observations chronologically
    data = data.sort_index()

    # Check whether data was downloaded
    if data.empty:
        raise ValueError("No historical data retrieved.")

    # Check for duplicate dates
    if data.index.duplicated().any():
        raise ValueError("Duplicate dates detected.")

    # Check for missing prices
    if data[["Open", "Close"]].isna().any().any():
        raise ValueError("Missing price data detected.")

    # Check for invalid prices
    if (data[["Open", "Close"]] <= 0).any().any():
        raise ValueError("Invalid stock prices detected.")

    print("Data validation successful.")

    # Calculate daily returns
    data["Daily_Return"] = data["Close"].pct_change()

    return data


if __name__ == "__main__":

    # Define parameters
    ticker = "SPY"
    start_date = "2015-01-01"
    end_date = "2026-01-01"

    # Call data acquisition function
    data = get_stock_data(ticker, start_date, end_date)

    # Explore dataset
    print(data.head())
    print(data.shape)
    print(data.columns)
    data.info()
    print(data.describe())
    print(data.isna().sum())

    print(data[["Close", "Daily_Return"]].head())

    # Calculate financial statistics
    mean_return = data["Daily_Return"].mean()

    variance = data["Daily_Return"].var()

    standard_deviation = data["Daily_Return"].std()

    annualized_volatility = standard_deviation * np.sqrt(252)

    print("Mean Daily Return:", mean_return)
    print("Daily Variance:", variance)
    print("Daily Standard Deviation:", standard_deviation)
    print("Annualized Volatility:", annualized_volatility)

    # Historical stock prices
    plt.figure(figsize=(12, 6))

    plt.plot(data.index, data["Close"])

    plt.title(f"{ticker} Historical Stock Prices")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Price ($)")
    plt.grid(alpha=0.3)

    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "data_loader_01.png", dpi=160, bbox_inches="tight")
    plt.show()

    # Daily returns
    plt.figure(figsize=(12, 6))

    plt.plot(data.index, data["Daily_Return"])

    plt.title(f"{ticker} Daily Returns")
    plt.xlabel("Date")
    plt.ylabel("Daily Return")
    plt.grid(alpha=0.3)

    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "data_loader_02.png", dpi=160, bbox_inches="tight")
    plt.show()

    # Distribution of daily returns
    plt.figure(figsize=(10, 6))

    plt.hist(
        data["Daily_Return"].dropna(),
        bins=100,
        density=True
    )

    plt.title(f"Distribution of {ticker} Daily Returns")
    plt.xlabel("Daily Return")
    plt.ylabel("Probability Density")

    figure_dir = Path(__file__).resolve().parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.savefig(figure_dir / "data_loader_03.png", dpi=160, bbox_inches="tight")
    plt.show()
    
    # Create a folder for historical market data
    folder = Path(__file__).resolve().parent / "data"

    folder.mkdir(exist_ok=True)

    # Save historical data to CSV
    data.to_csv(folder / f"{ticker}_historical.csv")

    print("Historical data saved successfully.")
