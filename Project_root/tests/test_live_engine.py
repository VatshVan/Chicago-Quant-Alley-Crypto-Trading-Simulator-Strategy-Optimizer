# -*- coding: utf-8 -*-
'''Uses a fake exchange, so no network or keys are needed.'''
import asyncio
import os
import sys
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from live_engine import LiveEngine, NotFilled, PaperBroker, walk_book

EXPIRY = (pd.Timestamp.now("UTC") + pd.Timedelta(days=1)).strftime("%d%m%y")

class FakeExchange:
    def __init__(self, broken=None):
        self.broken = broken             # market id whose book is empty after the first quotes
        self.calls = self.active = self.max_active = 0
        self.markets = {}
        for k in range(98000, 102001, 500):
            for kind in "CP":
                name = f"{kind}-BTC-{k}-{EXPIRY}"
                self.markets[name] = {"id": name, "symbol": name, "option": True, "base": "BTC",
                                      "strike": k, "contractSize": 0.001}

    async def load_markets(self):
        return self.markets

    async def fetch_ticker(self, symbol):
        return {"last": 100000}

    async def fetch_order_book(self, symbol):
        self.calls += 1
        quoted_before = self.calls > 19  # one round of quotes: the perpetual and 18 options
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        if symbol == self.broken and quoted_before:
            return {"bids": [], "asks": []}
        mid = 100000 if symbol == "BTC/USDT:USDT" else 1000
        return {"bids": [[mid - 10, 1000]], "asks": [[mid + 10, 1000]]}

def run(exchange):
    engine = LiveEngine(exchange, PaperBroker(exchange), poll_seconds=0.02, entry_hour=0, min_hold_minutes=0)
    asyncio.run(engine.run(0.3))
    return engine

def test_walk_book_averages_across_levels():
    asks = [[100.05, 300], [100.10, 500], [100.20, 1000]]
    assert walk_book(asks, 1000) == pytest.approx(100.105)
    with pytest.raises(NotFilled):
        walk_book(asks, 5000)

def test_position_is_opened_and_closed_and_pays_the_spread():
    exchange = FakeExchange()
    engine = run(exchange)
    assert [e["tag"] for e in engine.execution_log] == ["entry"] * 4 + ["exit"] * 4
    assert all(abs(q) < 1e-9 for q in engine.currQuantity.values())
    assert engine.getPnl() == pytest.approx(-4 * 20 * 0.1)   # 4 legs x 20 spread x 0.1 BTC
    assert exchange.max_active > 4                           # requests overlap

def test_failed_leg_reverses_the_others():
    exchange = FakeExchange(broken=f"C-BTC-101000-{EXPIRY}")
    engine = LiveEngine(exchange, PaperBroker(exchange), poll_seconds=0.02, entry_hour=0, min_hold_minutes=0)
    with pytest.raises(NotFilled, match="1 of 4 legs failed"):
        asyncio.run(engine.run(0.3))
    assert all(abs(q) < 1e-9 for q in engine.currQuantity.values())
