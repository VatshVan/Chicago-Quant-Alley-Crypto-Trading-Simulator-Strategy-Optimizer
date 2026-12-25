# Chicago Quant Alley — Assignment 2
### Build a Quantitative Strategy Simulator from Scratch

**Authors:**  
Vatsh Van : 24B2259   
T Sai Dheeraj : 24B0960  

---

## Overview
A backtester for intraday Bitcoin options strategies, with a parameter tuner and an engine that runs the same strategies on live data.

| File | What it does |
|---|---|
| `Simulator.py` | Replays 5-minute candles, fills orders with slippage, tracks PnL and turnover |
| `Strategy.py` | Daily directional strategy: call spread, put spread or iron butterfly |
| `Strategy_0.py` | Daily short straddle |
| `tune_bandit.py` | Tunes the strategy's settings with the UCB1 bandit from `Assignment_3` |
| `live_engine.py` | Event-driven asyncio engine on Delta Exchange through `ccxt`: paper fills or testnet orders |
| `stats/printStats.py` | Performance figures and plots |
| `config.py` | Dates, slippage and expiry settings |

## How to run

```bash
pip install pandas numpy scipy matplotlib requests ccxt pytest
cd Project_root
python data/Historical_Futures_Data.py                # writes data/futures.csv
(cd data && python Historical_Options_Data.py)        # slow; only expiry offset 1 is needed
python Simulator.py && python stats/printStats.py
python tune_bandit.py
python live_engine.py --seconds 60
python -m pytest tests
```

## The strategy
At 13:00 UTC each day, compare the futures price with the day's first price:

- up more than 0.5%: buy a call spread
- down more than 0.5%: buy a put spread
- otherwise: sell the at-the-money call and put, and buy wings (iron butterfly)

It trades options expiring the next day. It closes when futures move 1% from entry, when the trade makes or loses 500, or at midnight UTC.

## Results (21 May to 20 June 2025, 31 trades each, 0.1 BTC per leg)

| Slippage per fill | Directional strategy | Short straddle |
|---|---|---|
| None | -43.20 | 34.47 |
| 1% of option price (default) | -133.89 | -60.82 |
| 3% of option price | -315.28 | -251.40 |

**Neither strategy makes money once costs are included.** One month is also too short to judge a strategy.

![PnL Curve](stats/pnl_curve.png)
![Drawdown Curve](stats/drawdown_curve.png)
![Rolling Sharpe](stats/rolling_sharpe.png)
![Histogram of PnL changes](stats/pnl_histogram.png)

### Bandit tuning
27 combinations of wing width, exit deviation and direction threshold. Tuned on the first 20 days, checked on the last 11, repeated with 20 seeds.

| | Training PnL | Test PnL |
|---|---|---|
| Bandit's choice (mean of 20 seeds) | -103.21 | 33.50 |
| Default settings | -221.11 | 87.22 |
| Mean of all combinations | -154.09 | 25.77 |

One run needs 211 simulations instead of 540 for the full grid. But the choice beat the default settings on test days in only 4 of 20 runs, and 10 different combinations were chosen: 20 days of noisy PnL are not enough to tell them apart.

## Limits
- The data holds mark prices, not bids and asks, so slippage is an assumption.
- Exchange fees are not included.
- The live engine polls order books over HTTP, and filling four legs took about 1.4 seconds in a paper run. It has not been run on the testnet.

## Corrections, December 2026
The original July 2025 results (final PnL about 511) were wrong and have been replaced. What was fixed:

- Trades used options that had expired an hour before the 13:00 entry, whose published price is frozen.
- Forced exits closed every leg at the price of a single contract, and legs with no quote were filled at 0. The simulator now looks up each contract's own recent quote, and rejects the order if there is none.
- The entry price was compared with itself, so the strategy always chose the neutral trade.
- Futures prices were read newest first, so exit checks used prices up to 6 hours old.
- The 500 profit and loss limit applied to total PnL, not to each trade.
- The execution log used the computer's clock, and Sharpe assumed 252 trading days.

`tune_bandit.py`, `live_engine.py` and the tests were added at the same time.
