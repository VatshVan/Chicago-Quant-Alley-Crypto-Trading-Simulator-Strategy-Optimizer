# -*- coding: utf-8 -*-
'''Run from Project_root with: python -m pytest tests'''
import os
import sys
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from Simulator import Simulator, load_futures, load_options
from Strategy import Strategy
from Strategy_0 import ShortStraddle

STRIKES = range(95000, 105001, 500)
T0 = pd.Timestamp("2025-06-01")

def sym(kind, strike, expiry="020625"):
    return f"MARK:{kind}-BTC-{strike}-{expiry}"

def market(move=0.0, days=2, skip=()):
    '''Hourly quotes. Each contract has its own price. Futures move at 12:00 on day one.'''
    times = pd.date_range(T0, periods=24 * days, freq="h")
    futures = pd.Series([100000 * (1 + move * (t >= T0 + pd.Timedelta(hours=12))) for t in times], times)
    rows = []
    for t in times:
        expiry = (t.normalize() + pd.Timedelta(days=1)).strftime("%d%m%y")
        for k in STRIKES:
            for kind, base in (("C", 106000 - k), ("P", k - 94000)):
                if (kind, k, t) not in skip:
                    rows.append((sym(kind, k, expiry), t, base / 10 + t.hour))
        if t.hour == 0 and t != T0:   # yesterday's contracts still quoted at midnight
            for k in STRIKES:
                rows += [(sym("C", k, t.strftime("%d%m%y")), t, (106000 - k) / 10 + 24),
                         (sym("P", k, t.strftime("%d%m%y")), t, (k - 94000) / 10 + 24)]
    return pd.DataFrame(rows, columns=["symbol", "time", "close"]), futures

def run(strategy=Strategy, slippage=0.0, **kw):
    options, futures = market(**kw)
    return Simulator(strategy, options, futures, slippage), options

@pytest.mark.parametrize("move,kinds", [(0.02, ["C", "C"]), (-0.02, ["P", "P"]), (0.0, ["C", "P", "C", "P"])])
def test_direction_follows_the_market(move, kinds):
    sim, _ = run(move=move, days=1)
    entries = [e["symbol"].split(":")[1][0] for e in sim.execution_log if e["tag"] == "entry"]
    assert entries == kinds

@pytest.mark.parametrize("strategy", [Strategy, ShortStraddle])
def test_every_fill_uses_its_own_contract_price(strategy):
    sim, options = run(strategy)
    quotes = options.set_index(["symbol", "time"])["close"]
    assert len(sim.execution_log) >= 4
    for e in sim.execution_log:
        assert e["price"] == pytest.approx(quotes[e["symbol"], e["time"]])

def test_overnight_position_is_closed_at_midnight():
    sim, _ = run()
    first = [e for e in sim.execution_log if e["symbol"].endswith("020625")]
    assert [e["tag"] for e in first] == ["entry"] * 4 + ["exit"] * 4
    assert {e["time"] for e in first[4:]} == {T0 + pd.Timedelta(days=1)}
    assert all(abs(sim.currQuantity[e["symbol"]]) < 1e-12 for e in first)

def test_unquoted_strike_is_never_traded():
    # The upper wing is missing at 13:00, so the strategy uses the next listed strike instead
    t = T0 + pd.Timedelta(hours=13)
    sim, _ = run(days=1, skip={("C", 101000, t)})
    assert all(e["price"] > 0 for e in sim.execution_log)
    assert sym("C", 101000) not in {e["symbol"] for e in sim.execution_log}

def test_order_without_quote_is_rejected():
    sim, _ = run(days=1)
    before = len(sim.execution_log)
    assert sim.onOrder(sym("C", 999999), "BUY", 0.1) is False
    assert len(sim.execution_log) == before

def test_bad_side_raises():
    sim, _ = run(days=1)
    with pytest.raises(ValueError):
        sim.onOrder(sym("C", 100000), "HOLD", 0.1)

def test_pnl_equals_cash_flows_and_slippage_costs_money():
    free, _ = run()
    costly, _ = run(slippage=0.01)
    flows = sum((1 if e["side"] == "SELL" else -1) * e["price"] * e["quantity"] for e in free.execution_log)
    held = sum(q * free.currentPrice[s] for s, q in free.currQuantity.items())
    assert free.getPnl() == pytest.approx(flows + held)
    assert costly.getPnl() == pytest.approx(free.getPnl() - 0.01 * free.total_turnover)

def test_pnl_limit_is_per_trade():
    # A large profit from earlier days must not force today's trade to close
    sim, _ = run(days=1)
    s = sim.strategy
    s.legs, s.entry_time, s.entry_price = [("x", "BUY")], T0, 100000
    sim.cash += 10_000
    s.entry_pnl = sim.getPnl()
    assert not s._should_exit(T0 + pd.Timedelta(hours=2), 100000)

def test_futures_loaded_newest_first_are_sorted(tmp_path):
    p = tmp_path / "futures.csv"
    p.write_text("symbol,time,close\nB,600,3\nB,300,2\nB,0,1\nB,300,2\n")
    f = load_futures(p)
    assert f.index.is_monotonic_increasing
    assert f.asof(pd.Timestamp(400, unit="s")) == 2

def test_candles_after_expiry_are_dropped(tmp_path):
    folder = tmp_path / "01-06-2025" / "01-06-2025"
    folder.mkdir(parents=True)
    times = [int((T0 + pd.Timedelta(hours=h)).timestamp()) for h in (11, 11, 12, 13)]
    pd.DataFrame({"symbol": "MARK:C-BTC-100000-010625", "time": times, "close": 1.0}).to_csv(folder / "calls.csv")
    df = load_options("2025-06-01", "2025-06-01", tmp_path, offset=0)
    assert list(df["time"].dt.hour) == [11]
