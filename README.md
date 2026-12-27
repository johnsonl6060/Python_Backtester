# Python Backtester: SPY Moving-Average Strategies

A Python research project evaluating long-only simple moving-average (SMA) crossover strategies against a passive SPY benchmark. The framework includes historical data validation, next-session execution, transaction costs, portfolio accounting, risk metrics, parameter selection and chronological out-of-sample evaluation.

## Methodology

- Asset: SPDR S&P 500 ETF Trust (SPY), adjusted daily prices from Yahoo Finance via yfinance.
- Evaluation: 2015–2025; optimization uses 2014 data for indicator warm-up.
- Initial capital: $10,000; transaction fee: 0.10%; slippage: 0.05% per order.
- Signals use closing prices and are shifted one session before execution at the open. Positions are long or cash, with whole simulated shares and daily closing valuation.
- Training (2015–2021): rank 20 SMA combinations by Sharpe ratio.
- Validation (2022–2023): evaluate the five highest-ranked training candidates and select the highest validation Sharpe ratio.
- Testing (2024–2025): compare the selected 5/150 SMA, original 20/50 SMA and buy-and-hold SPY.

## Historical results

Reported results from the original project run; these are simulated, not actual investment returns.

| Metric (2024–2025) | 5/150 SMA | 20/50 SMA | Buy-and-hold |
|---|---:|---:|---:|
| Total return | 39.27% | 29.32% | 45.79% |
| CAGR | 18.05% | 13.75% | 20.79% |
| Annualized volatility | 11.30% | 10.77% | 15.78% |
| Sharpe ratio | 1.529 | 1.252 | 1.278 |
| Maximum drawdown | -9.26% | -9.18% | -18.16% |
| Executed orders | 3 | 9 | 1 |

The selected strategy had lower absolute returns than buy-and-hold but higher risk-adjusted returns and lower drawdown in the test interval. All five shortlisted strategies had negative validation Sharpe ratios; the selected configuration had a validation Sharpe of approximately -0.288. This indicates material regime sensitivity, not evidence of persistent alpha.

## Key Findings

- Evaluated 20 moving-average configurations using chronological training, validation, and out-of-sample testing.
- The selected 5/150 SMA strategy achieved a 39.27% cumulative return and a Sharpe ratio of 1.529 during the 2024–2025 test period.
- Relative to buy-and-hold SPY, the selected strategy exhibited approximately 28.4% lower annualized volatility and 49.0% lower maximum drawdown magnitude.
- Although the strategy underperformed the benchmark in absolute returns, it achieved a higher Sharpe ratio during the held-out test period.
- Negative validation-period Sharpe ratios across all five shortlisted configurations highlight the limitations of parameter optimization and sensitivity to changing market regimes.

## Research Visualizations

### Full-Period Performance Analysis (2015–2025)

![Performance Analysis 1](figures/performance_01.png)

![Performance Analysis 2](figures/performance_02.png)

### Parameter Optimization and Validation

![Optimization Analysis 1](figures/optimization_01.png)

![Optimization Analysis 2](figures/optimization_02.png)

### Out-of-Sample Evaluation (2024–2025)

![Out-of-Sample Analysis 1](figures/optimization_03.png)

![Out-of-Sample Analysis 2](figures/optimization_04.png)

## Repository structure

| File | Purpose |
|---|---|
| `data_loader.py` | Download and validate market data |
| `strategy.py` | Generate moving-average signals |
| `backtester.py` | Simulate execution and portfolio accounting |
| `benchmark.py` | Passive benchmark comparison |
| `performance.py` | Return and risk metrics; full-period CSV exports |
| `optimization.py` | Grid search, validation, held-out testing and CSV exports |

## Technologies and Technical Skills

| Technology | Application |
|---|---|
| Python | Modular quantitative research framework |
| pandas | Financial time-series processing and data analysis |
| NumPy | Numerical computation and statistical calculations |
| Matplotlib | Financial visualization and performance reporting |
| yfinance | Historical market data acquisition |
| itertools | Grid search and parameter optimization |
| pathlib | Portable file and directory management |
| Git / GitHub | Version control and project documentation |

### Quantitative Methods

- Systematic trading strategy development
- Financial time-series analysis
- Portfolio simulation and accounting
- Risk-adjusted performance measurement
- Benchmark analysis
- Hyperparameter optimization through grid search
- Chronological training, validation, and testing
- Transaction cost and slippage modeling

## Installation and usage

Use Python 3.10 or newer (original project used Python 3.13). From the repository directory:

```bash
python -m pip install -r requirements.txt
python performance.py
python optimization.py
```

Internet access is required to retrieve historical prices. Close plot windows to continue execution if using a blocking Matplotlib backend. Scripts automatically save PNG charts to `figures/` and CSV results to `exports/`. Run `python data_loader.py` to save historical prices locally. The other scripts can also be run independently.

## Limitations

- Adjusted prices approximate total-return exposure; they are not literal historical execution prices or explicit dividend cash-flow accounting.
- Fixed fees and slippage omit liquidity, market impact, taxes and cash interest. The risk-free rate defaults to zero.
- The standalone full-period analysis and optimization use different indicator warm-up conventions.
- A single ETF, two-year test interval and only three selected-strategy orders limit statistical inference. The held-out period has now been observed and should not be reused for further tuning while claiming independent validation.
- Yahoo Finance historical data may be revised; exact results can vary across downloads and dependency versions.

For educational and research purposes only; not investment advice.
