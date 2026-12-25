# -*- coding: utf-8 -*-
'''
live_engine.py
Runs the same Strategy classes on live Delta Exchange data through ccxt.

One queue connects two tasks:
  feed     fetches all order books at once and queues a "quotes" event
  consumer gives quotes to the strategy, which queues an "orders" event; all
           legs of a position are then sent at the same time

Orders are filled on paper against the live order book, or sent to Delta's
TESTNET with --testnet. There is no option to trade real money.

  python live_engine.py --seconds 60
  python live_engine.py --testnet      (needs DELTA_TESTNET_KEY and DELTA_TESTNET_SECRET)
'''
import argparse
import asyncio
import os
import time
import pandas as pd
import ccxt.async_support as ccxt
from config import EXPIRY_OFFSET_DAYS
from Simulator import Simulator
from Strategy import Strategy

PERPETUAL = "BTC/USDT:USDT"
STRIKES_EACH_SIDE = 4

class NotFilled(Exception):
    pass

def walk_book(levels, contracts):
    '''Average price for this many contracts against [[price, size], ...], best level first.'''
    left, value = contracts, 0.0
    for price, size, *_ in levels:
        take = min(left, size)
        value += take * price
        left -= take
        if left <= 1e-9:
            return value / contracts
    raise NotFilled(f"only {contracts - left:g} of {contracts:g} contracts available")

class PaperBroker:
    '''Fills against a fresh copy of the live order book, so size and spread both cost money.'''
    def __init__(self, exchange):
        self.exchange = exchange

    async def fill(self, market, side, contracts):
        book = await self.exchange.fetch_order_book(market["symbol"])
        return walk_book(book["asks" if side == "BUY" else "bids"], contracts)

class TestnetBroker:
    '''Sends market orders to Delta's testnet.'''
    def __init__(self, exchange):
        self.exchange = exchange

    async def fill(self, market, side, contracts):
        order = await self.exchange.create_order(market["symbol"], "market", side.lower(), contracts)
        order = await self.exchange.fetch_order(order["id"], market["symbol"])
        if order["status"] != "closed" or not order["average"]:
            raise NotFilled(f"order {order['id']} is {order['status']}")
        return order["average"]

class LiveEngine(Simulator):
    '''Same interface for the strategy as Simulator, driven by live events.'''
    def __init__(self, exchange, broker, strategy_cls=Strategy, poll_seconds=2, **strategy_params):
        self.exchange, self.broker, self.poll_seconds = exchange, broker, poll_seconds
        self.events = asyncio.Queue()
        self.pending = []            # orders from the current strategy call
        self.markets = {}            # MARK:C-BTC-<strike>-<ddmmyy> -> ccxt market
        self.futures_price = None
        self.latencies_ms = []

        self.now = None
        self.currentPrice, self.quoteTime, self.currQuantity = {}, {}, {}
        self.cash = self.total_turnover = 0.0
        self.pnl_history, self.turnover_history, self.execution_log = [], [], []
        self.strategy = strategy_cls(self, **strategy_params)

    def getFuturesPrice(self, when=None):
        return self.futures_price

    def onOrder(self, symbol, side, quantity):
        self.pending.append((symbol, side, quantity))
        return True

    def queue_orders(self):
        '''Queues the legs of one decision as a single event, so they are sent together.'''
        if self.pending:
            self.events.put_nowait(("orders", self.pending))
            self.pending = []

    async def select_markets(self):
        '''Watches the strikes nearest the money for the expiry the strategy trades.'''
        markets = await self.exchange.load_markets()
        price = (await self.exchange.fetch_ticker(PERPETUAL))["last"]
        expiry = (pd.Timestamp.now("UTC") + pd.Timedelta(days=EXPIRY_OFFSET_DAYS)).strftime("%d%m%y")
        options = [m for m in markets.values() if m["option"] and m["base"] == "BTC" and m["id"].endswith(expiry)]
        strikes = sorted({m["strike"] for m in options}, key=lambda k: abs(k - price))[:2 * STRIKES_EACH_SIDE + 1]
        self.markets = {"MARK:" + m["id"]: m for m in options if m["strike"] in strikes}
        if not self.markets:
            raise RuntimeError(f"No BTC options listed for expiry {expiry}")

    async def fetch_quotes(self):
        '''Mid prices of the perpetual and every watched option, fetched concurrently.'''
        names = list(self.markets)
        books = await asyncio.gather(
            self.exchange.fetch_order_book(PERPETUAL),
            *(self.exchange.fetch_order_book(self.markets[n]["symbol"]) for n in names))
        mids = [(b["bids"][0][0] + b["asks"][0][0]) / 2 if b["bids"] and b["asks"] else None for b in books]
        return mids[0], {n: mid for n, mid in zip(names, mids[1:]) if mid is not None}

    async def feed(self):
        while True:
            self.events.put_nowait(("quotes", await self.fetch_quotes()))
            await asyncio.sleep(self.poll_seconds)

    async def execute(self, orders):
        '''Sends all legs at once. If any leg fails, the filled ones are reversed.'''
        async def send(symbol, side, quantity):
            market = self.markets[symbol]
            return await self.broker.fill(market, side, round(quantity / market["contractSize"]))

        start = time.perf_counter()
        prices = await asyncio.gather(*(send(*o) for o in orders), return_exceptions=True)
        self.latencies_ms.append((time.perf_counter() - start) * 1000)
        filled = [(o, p) for o, p in zip(orders, prices) if not isinstance(p, BaseException)]
        for (symbol, side, quantity), price in filled:
            self.recordFill(symbol, side, quantity, price)
        if len(filled) < len(orders):
            for (symbol, side, quantity), _ in filled:
                back = "SELL" if side == "BUY" else "BUY"
                self.recordFill(symbol, back, quantity, await send(symbol, back, quantity))
            raise NotFilled(f"{len(orders) - len(filled)} of {len(orders)} legs failed; filled legs were reversed: "
                            f"{[str(p) for p in prices if isinstance(p, BaseException)]}")

    async def handle(self, kind, data):
        if kind == "quotes":
            self.now = pd.Timestamp.now("UTC").tz_localize(None)
            self.futures_price, mids = data
            for symbol, mid in mids.items():
                self.currentPrice[symbol], self.quoteTime[symbol] = mid, self.now
            self.strategy.onMarketData(self.now)
            self.queue_orders()
            self.recordPnl()
        else:
            await self.execute(data)

    async def consume(self):
        while True:
            await self.handle(*await self.events.get())

    async def run(self, seconds):
        '''Trades for this long, then closes any open position.'''
        await self.select_markets()
        tasks = [asyncio.create_task(self.feed()), asyncio.create_task(self.consume())]
        done, pending = await asyncio.wait(tasks, timeout=seconds, return_when=asyncio.FIRST_EXCEPTION)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            task.result()            # re-raise a failure
        if self.strategy.legs:
            await self.handle("quotes", await self.fetch_quotes())
            if self.strategy.legs:
                self.strategy._close()
                self.queue_orders()
        while not self.events.empty():
            await self.handle(*self.events.get_nowait())

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--testnet", action="store_true")
    args = parser.parse_args()

    exchange = ccxt.delta({"apiKey": os.getenv("DELTA_TESTNET_KEY"), "secret": os.getenv("DELTA_TESTNET_SECRET")}
                          if args.testnet else {})
    try:
        if args.testnet:
            exchange.set_sandbox_mode(True)
        broker = (TestnetBroker if args.testnet else PaperBroker)(exchange)
        engine = LiveEngine(exchange, broker, entry_hour=0, min_hold_minutes=0)
        await engine.run(args.seconds)
    finally:
        await exchange.close()

    for e in engine.execution_log:
        print(f"{e['time']:%H:%M:%S} {e['tag']:5} {e['side']:4} {e['quantity']} {e['symbol']} @ {e['price']:.1f}")
    print(f"PnL {engine.getPnl():.2f} after {len(engine.pnl_history)} quote updates; "
          f"time to fill all legs (ms): {[round(x) for x in engine.latencies_ms]}")

if __name__ == "__main__":
    asyncio.run(main())
