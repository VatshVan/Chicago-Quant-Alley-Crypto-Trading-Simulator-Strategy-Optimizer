# -*- coding: utf-8 -*-
'''
Strategy.py
This module implements a trading strategy for options based on futures prices,
using Market Direction Rules for entry and exit.

Once a day at 13:00 UTC it compares the futures price with the day's first price:
  up more than 0.5%   -> bull call spread
  down more than 0.5% -> bear put spread
  otherwise           -> iron butterfly (sell ATM call and put, buy wings)
'''
import pandas as pd
from config import EXPIRY_OFFSET_DAYS

class Strategy:
    def __init__(self, simulator, direction_threshold=0.005, exit_deviation=0.01,
                 pnl_limit=500, wing_steps=2, quantity=0.1, entry_hour=13,
                 min_hold_minutes=5):
        self.sim = simulator
        self.direction_threshold = direction_threshold
        self.exit_deviation = exit_deviation
        self.pnl_limit = pnl_limit
        self.wing_steps = wing_steps
        self.quantity = quantity
        self.entry_hour = entry_hour
        self.min_hold = pd.Timedelta(minutes=min_hold_minutes)

        self.trade_log = []
        self.legs = []             # open position: list of (symbol, side)
        self.current_day = None
        self.day_open = None       # first futures price of the day
        self.traded_today = False
        self.must_close = False    # position carried past midnight
        self.entry_price = None
        self.entry_time = None
        self.entry_pnl = 0.0       # portfolio PnL just before entry

    def onMarketData(self, now):
        if now.date() != self.current_day:
            self.current_day = now.date()
            self.day_open = None
            self.traded_today = False
            self.must_close = bool(self.legs)

        price = self.sim.getFuturesPrice()
        if price is None:
            return
        if self.day_open is None:
            self.day_open = price

        if self.legs:
            if self.must_close or self._should_exit(now, price):
                self._close()
        elif not self.traded_today and now.hour >= self.entry_hour:
            self._open(now, price)

    def _should_exit(self, now, price):
        if now - self.entry_time < self.min_hold:
            return False
        deviation = abs(price - self.entry_price) / self.entry_price
        trade_pnl = self.sim.getPnl() - self.entry_pnl
        return deviation > self.exit_deviation or abs(trade_pnl) > self.pnl_limit

    def _open(self, now, price):
        expiry = (now + pd.Timedelta(days=EXPIRY_OFFSET_DAYS)).strftime("%d%m%y")
        legs = self.pick_legs(price, expiry)
        if not legs:
            return                 # strikes not quoted yet; try again on the next candle
        self.entry_pnl = self.sim.getPnl()
        for symbol, side in legs:
            self.sim.onOrder(symbol, side, self.quantity)
        self.legs = legs
        self.entry_price = price
        self.entry_time = now
        self.traded_today = True

    def _close(self):
        # All legs or none, so a missing quote never leaves half a position open
        if any(self.sim.getPrice(symbol) is None for symbol, _ in self.legs):
            return
        for symbol, side in self.legs:
            self.sim.onOrder(symbol, "BUY" if side == "SELL" else "SELL", self.quantity)
        self.legs = []
        self.must_close = False

    def pick_legs(self, price, expiry):
        '''Returns [(symbol, side), ...], or [] if a needed strike is not quoted.'''
        move = price / self.day_open - 1
        if move > self.direction_threshold:
            return self._legs(price, expiry, [("C", 0, "BUY"), ("C", 1, "SELL")])
        if move < -self.direction_threshold:
            return self._legs(price, expiry, [("P", 0, "BUY"), ("P", -1, "SELL")])
        w = self.wing_steps
        return self._legs(price, expiry, [("C", 0, "SELL"), ("P", 0, "SELL"),
                                          ("C", w, "BUY"), ("P", -w, "BUY")])

    def _legs(self, price, expiry, spec):
        '''spec: list of (option type, strikes away from ATM, side).'''
        legs = []
        for option_type, steps, side in spec:
            strikes = self.sim.getStrikes(option_type, expiry)
            if not strikes:
                return []
            i = strikes.index(min(strikes, key=lambda k: abs(k - price))) + steps
            if not 0 <= i < len(strikes):
                return []
            legs.append((f"MARK:{option_type}-BTC-{strikes[i]}-{expiry}", side))
        return legs

    def onTradeConfirmation(self, symbol, side, quantity, price):
        self.trade_log.append({
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": price
        })

    def export_log(self, filename="trade_log.csv"):
        pd.DataFrame(self.trade_log).to_csv(filename, index=False)
        print(f"[INFO] {len(self.trade_log)} trades exported to {filename}")
