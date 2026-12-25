# -*- coding: utf-8 -*-
"""
Simulator.py
This module simulates a trading environment for options strategies.
It reads market data from CSV files, executes trades based on a strategy, and tracks performance metrics.

All times are UTC. Fills use the traded contract's own latest quote; an order
for a contract with no recent quote is rejected.
"""
import glob
import os
import pandas as pd
from config import (StartDate, EndDate, EXPIRY_HOUR_UTC, EXPIRY_OFFSET_DAYS,
                    MAX_QUOTE_AGE_MIN, SLIPPAGE)
from Strategy import Strategy


def load_options(start=StartDate, end=EndDate, root="data", offset=EXPIRY_OFFSET_DAYS):
    '''
    Reads data/<trade date>/<expiry>/{calls,puts}.csv for the traded expiry only.
    Drops repeated candles and candles from after the contract expired: the
    exchange keeps publishing a frozen price for those.
    '''
    frames = []
    for day in pd.date_range(start, end):
        expiry = day + pd.Timedelta(days=offset)
        folder = os.path.join(root, day.strftime("%d-%m-%Y"), expiry.strftime("%d-%m-%Y"))
        for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
            df = pd.read_csv(path, usecols=["symbol", "time", "close"])
            df["time"] = pd.to_datetime(df["time"], unit="s")
            frames.append(df[df["time"] < expiry + pd.Timedelta(hours=EXPIRY_HOUR_UTC)])
    if not frames:
        raise FileNotFoundError(f"No option data under '{root}' for {start} to {end}")
    return (pd.concat(frames, ignore_index=True)
              .drop_duplicates(["symbol", "time"])
              .sort_values(["time", "symbol"], ignore_index=True))


def load_futures(path=os.path.join("data", "futures.csv")):
    '''Futures closes indexed by time. Sorted here because the API returns newest first.'''
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.drop_duplicates("time").set_index("time")["close"].sort_index()


class Simulator:
    def __init__(self, strategy_cls=Strategy, options=None, futures=None,
                 slippage=SLIPPAGE, **strategy_params):
        '''
        strategy_cls    : class with onMarketData(now) and onTradeConfirmation(...)
        options, futures: preloaded data; read from data/ when omitted
        slippage        : cost of each fill as a fraction of the option price
        strategy_params : passed to the strategy
        '''
        self.df = load_options() if options is None else options
        self.futures = load_futures() if futures is None else futures
        self.slippage = slippage

        self.now = None
        self.currentPrice = {}
        self.quoteTime = {}
        self.currQuantity = {}
        self.cash = 0.0
        self.total_turnover = 0.0
        self.pnl_history = []
        self.turnover_history = []
        self.execution_log = []

        self.strategy = strategy_cls(self, **strategy_params)
        self.startSimulation()

    def startSimulation(self):
        '''
        Steps through the candles one timestamp at a time. Every quote for a
        timestamp is loaded before the strategy runs, so the result does not
        depend on the order of rows in the files.
        '''
        for now, bars in self.df.groupby("time", sort=True):
            self.now = now
            for symbol, close in zip(bars["symbol"], bars["close"]):
                self.currentPrice[symbol] = close
                self.quoteTime[symbol] = now
            self.strategy.onMarketData(now)
            self.recordPnl()

    def getPrice(self, symbol):
        '''Latest quote of this contract, or None if it is missing or too old.'''
        quoted = self.quoteTime.get(symbol)
        if quoted is None or self.now - quoted > pd.Timedelta(minutes=MAX_QUOTE_AGE_MIN):
            return None
        return self.currentPrice[symbol]

    def getFuturesPrice(self, when=None):
        '''Last futures price at or before the given time (default: now), or None.'''
        price = self.futures.asof(self.now if when is None else when)
        return None if pd.isna(price) else price

    def getStrikes(self, option_type, expiry):
        '''Strikes of one expiry (ddmmyy) that can be traded right now, sorted.'''
        prefix, suffix = f"MARK:{option_type}-BTC-", f"-{expiry}"
        return sorted(int(s[len(prefix):-len(suffix)]) for s in self.quoteTime
                      if s.startswith(prefix) and s.endswith(suffix)
                      and self.getPrice(s) is not None)

    def onOrder(self, symbol, side, quantity):
        '''
        Fills an order at the contract's own quote, adjusted for slippage.
        Returns True if filled, False if there is no recent quote.
        '''
        side = side.upper()
        if side not in ("BUY", "SELL"):
            raise ValueError(f"Invalid trade side: {side}")
        quote = self.getPrice(symbol)
        if quote is None:
            print(f"[REJECTED] {self.now} {side} {symbol}: no recent quote")
            return False

        slip = self.slippage if side == "BUY" else -self.slippage
        self.recordFill(symbol, side, quantity, quote * (1 + slip))
        return True

    def recordFill(self, symbol, side, quantity, price):
        '''Books a completed fill and tells the strategy about it.'''
        sign = 1 if side == "BUY" else -1
        before = self.currQuantity.get(symbol, 0.0)
        after = before + sign * quantity
        self.currQuantity[symbol] = after
        self.cash -= sign * price * quantity
        self.total_turnover += price * quantity

        self.execution_log.append({
            "time": self.now,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": price,
            "tag": "entry" if abs(after) > abs(before) else "exit"
        })
        self.strategy.onTradeConfirmation(symbol, side, quantity, price)

    def getPnl(self):
        '''Cash plus open positions valued at their latest quotes.'''
        return self.cash + sum(q * self.currentPrice[s] for s, q in self.currQuantity.items() if q)

    def recordPnl(self):
        self.pnl_history.append({"time": self.now, "pnl": self.getPnl()})
        self.turnover_history.append({"time": self.now, "turnover": self.total_turnover})


# Instantiate and run the simulator
if __name__ == "__main__":
    sim = Simulator()
    sim.strategy.export_log("stats/trade_log.csv")
    pd.DataFrame(sim.pnl_history).to_csv("stats/pnl_history.csv", index=False)
    pd.DataFrame(sim.turnover_history).to_csv("stats/turnover_history.csv", index=False)
    pd.DataFrame(sim.execution_log).to_csv("stats/execution_log.csv", index=False)
    print(f"[SIMULATOR] Completed. {len(sim.execution_log)} fills, final PnL {sim.getPnl():.2f}")
