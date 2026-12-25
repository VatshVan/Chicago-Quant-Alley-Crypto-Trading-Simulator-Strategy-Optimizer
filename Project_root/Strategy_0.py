# -*- coding: utf-8 -*-
'''
Strategy_0.py
Short straddle: sell the at-the-money call and put once a day. Entry time and
exit rules are the same as in Strategy.py.

Run with: Simulator(ShortStraddle)
'''
from Strategy import Strategy

class ShortStraddle(Strategy):
    def pick_legs(self, price, expiry):
        return self._legs(price, expiry, [("C", 0, "SELL"), ("P", 0, "SELL")])
