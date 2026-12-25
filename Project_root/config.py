# -*- coding: utf-8 -*-
'''
config.py
Settings for the simulator.
'''
StartDate = "2025-05-21"
EndDate   = "2025-06-20"

# Trade the contract expiring this many days after the trade date.
# 0 does not work with a 13:00 entry: options stop trading at 12:00 UTC on expiry day.
EXPIRY_OFFSET_DAYS = 1
EXPIRY_HOUR_UTC = 12

# Cost of each fill as a fraction of the option price. The data holds mark
# prices with no bid/ask, so this is an assumption, not a measured spread.
SLIPPAGE = 0.01

# A quote older than this cannot be traded on
MAX_QUOTE_AGE_MIN = 10
