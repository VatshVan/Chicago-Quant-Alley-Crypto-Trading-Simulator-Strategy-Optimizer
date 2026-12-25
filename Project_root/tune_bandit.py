# -*- coding: utf-8 -*-
'''
tune_bandit.py
Tunes the strategy's settings with the UCB1 bandit from Assignment_3.

Arm    : one combination of settings
Pull   : simulate that arm on one randomly chosen training day
Reward : that day's PnL, scaled to 0..1

The last third of the days is never used for tuning. The search is repeated
with several seeds, because one run of a bandit on noisy data proves little.

Run from Project_root with: python tune_bandit.py
'''
import itertools
import os
import sys
import numpy as np
import pandas as pd
from Simulator import Simulator, load_futures, load_options

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Assignment_3", "algorithm"))
from Upper_Confidence_Bound import UCB1

GRID = {
    "wing_steps": [1, 2, 3],
    "exit_deviation": [0.005, 0.01, 0.02],
    "direction_threshold": [0.0025, 0.005, 0.01],
}
DEFAULT = {"wing_steps": 2, "exit_deviation": 0.01, "direction_threshold": 0.005}
PULLS = 270
REWARD_SCALE = 50      # a day's PnL of -50 maps to 0 and +50 to 1; beyond that is clipped
SEEDS = 20

class DayRunner:
    '''PnL of one arm on one trade date. Results are cached: a replay is deterministic.'''
    def __init__(self, options, futures, arms):
        # Every contract is traded on one date only, so expiry identifies the day
        expiry = pd.to_datetime(options["symbol"].str[-6:], format="%d%m%y")
        self.days = [day for _, day in options.groupby(expiry)]
        self.futures, self.arms, self.cache = futures, arms, {}

    def pnl(self, arm, day):
        if (arm, day) not in self.cache:
            sim = Simulator(options=self.days[day], futures=self.futures, **self.arms[arm])
            self.cache[arm, day] = sim.getPnl()
        return self.cache[arm, day]

def tune(runner, train_days, seed, pulls=PULLS):
    '''Returns (index of the most-pulled arm, bandit).'''
    rng = np.random.default_rng(seed)
    bandit = UCB1(len(runner.arms))
    for _ in range(pulls):
        arm = int(bandit.select_arm())
        pnl = runner.pnl(arm, int(rng.choice(train_days)))
        bandit.update(arm, np.clip(0.5 + pnl / (2 * REWARD_SCALE), 0, 1))
    return int(np.argmax(bandit.counts)), bandit

if __name__ == "__main__":
    arms = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    runner = DayRunner(load_options(), load_futures(), arms)
    n = len(runner.days)
    train, test = range(n * 2 // 3), range(n * 2 // 3, n)

    def total(arm, days):
        return sum(runner.pnl(arm, d) for d in days)

    picks = []
    for seed in range(SEEDS):
        chosen, bandit = tune(runner, train, seed)
        picks.append(chosen)
        if seed == 0:
            print(f"One run: {PULLS} pulls needed {len(runner.cache)} simulations; "
                  f"the full grid needs {len(arms) * len(train)}")

    default = arms.index(DEFAULT)
    print(f"{len(arms)} arms, {len(train)} training days, {len(test)} test days, {SEEDS} seeds")
    print(f"Different arms chosen: {len(set(picks))}; most often: {arms[max(set(picks), key=picks.count)]}")
    print(f"Beat the default settings on test days: {sum(total(a, test) > total(default, test) for a in picks)} of {SEEDS}")
    print(f"\n{'':22}{'train PnL':>12}{'test PnL':>12}")
    for name, group in [("Bandit (mean of seeds)", picks), ("Default settings", [default]), ("Mean of all arms", range(len(arms)))]:
        print(f"{name:22}{np.mean([total(a, train) for a in group]):12.2f}{np.mean([total(a, test) for a in group]):12.2f}")
