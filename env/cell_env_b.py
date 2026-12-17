"""Environment B: a second, independently parameterized slicing simulator, used
only to test whether the telemetry-bias amplification result generalizes beyond
env/slicing_env.py (see results/part10_findings.md).

Differences from SlicingEnv (deliberate):
  * different capacity / SLAs / service rates (C=60, SLA 25 ms and 60 ms)
  * time-varying channel: per-slice service multiplier f_i(t), AR(1) log-normal, UNKNOWN to the verifier
    (the verifier's latency model uses nominal rates -> model mismatch)
  * bursty arrivals: 2-state Markov-modulated Poisson (burst x1.8)
  * larger finite buffers; observation has no arrival-rate channel
Same functional form for latency (1000*(backlog+1)/service), because the verifiers' physics is shared;
everything else is different so agreement of the theory is not a property of one parameter set.

State exposed to controllers/verifiers: obs = [backlog(3), last_latency_ms(3)].
"""
from __future__ import annotations

import numpy as np

NAMES = ("A", "B", "BE")
C = 60.0
M = 1.0                                   # PRBs reserved for the best-effort slice
SLA = np.array([25.0, 60.0])              # ms, slices A, B
RATE = np.array([2.0, 1.2, 0.6])          # nominal packets/PRB/step
MEAN_ARR = np.array([4.0, 9.0, 7.0])
BURST = 1.8
P_UP, P_DOWN = 0.05, 0.2
FADE_RHO, FADE_SIG = 0.9, 0.12
MAX_BACKLOG = 80.0
EPISODE_LEN = 200


class CellEnvB:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.backlog = np.zeros(3)
        self.lat = np.zeros(3)
        self.z = np.zeros(3)
        self.burst = np.zeros(3, dtype=bool)
        self.t = 0
        return self.obs()

    def obs(self):
        return np.concatenate([self.backlog, self.lat]).astype(np.float64)

    def step(self, a):
        a = np.maximum(np.asarray(a, dtype=np.float64), 1e-3)
        a = a * (C / a.sum())
        flip = self.rng.random(3)
        self.burst = np.where(self.burst, flip > P_DOWN, flip < P_UP)
        lam = MEAN_ARR * np.where(self.burst, BURST, 1.0)
        self.backlog = np.minimum(self.backlog + self.rng.poisson(lam), MAX_BACKLOG)
        self.z = FADE_RHO * self.z + np.sqrt(1 - FADE_RHO ** 2) * FADE_SIG * self.rng.standard_normal(3)
        fade = np.clip(np.exp(self.z), 0.8, 1.25)
        cap = np.maximum(a * RATE * fade, 1e-6)
        self.backlog = self.backlog - np.minimum(self.backlog, cap)
        self.lat = np.minimum(1000.0 * (self.backlog + 1.0) / cap, 1000.0)
        self.t += 1
        return self.obs(), self.lat.copy(), self.t >= EPISODE_LEN

    @staticmethod
    def unsafe(lat):
        return bool((lat[:2] > SLA).any())
