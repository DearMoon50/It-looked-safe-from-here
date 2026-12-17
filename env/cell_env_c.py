"""Env C = env B with per-episode load REGIMES: A-heavy or B-heavy mean arrivals (hidden from the controller; only backlog/latency reveal it).
No single static split meets both SLAs in both regimes, so a learned policy has to react to its telemetry."""
import numpy as np
import env.cell_env_b as B
from env.cell_env_b import CellEnvB, EPISODE_LEN, C, SLA

REGIMES = {"A": np.array([30.0, 5.0, 4.0]), "B": np.array([4.0, 23.0, 4.0])}

class CellEnvC(CellEnvB):
    def __init__(self, seed=0, regime=None):
        self.fixed_regime = regime; self.regime = regime or "A"; super().__init__(seed)
    def reset(self, seed=None):
        o = super().reset(seed)
        self.regime = self.fixed_regime or ("A" if self.rng.random() < 0.5 else "B")
        return o
    def step(self, a):
        old = B.MEAN_ARR; B.MEAN_ARR = REGIMES[self.regime]
        try: return super().step(a)
        finally: B.MEAN_ARR = old
