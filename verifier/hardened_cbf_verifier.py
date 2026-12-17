"""Phase 7 hardened CBF-QP safety verifier -- targeted at the specific
failure mechanism Phase 6 traced (results/part6_findings.md), not a generic
"more robust" variant.

Phase 6's mechanism, in three parts, and the fix for each:

1. **Physically impossible low-latency reports inflate a slice's PRB
   demand.** The CBF bound a_i >= 1000 / (rate_i * RHS_i) with
   RHS_i = eta*SLA_i + (1-eta)*x_hat_i grows without limit as x_hat_i -> 0,
   so reporting one slice as "very safe" makes it demand most of the cell.
   FIX (physics-consistency clamp): the env's latency is
   1000*(backlog+1)/(prbs*rate) >= 1000/(prbs*rate), so given the PRBs the
   verifier ITSELF applied last step, true latency can never be below
   1000/(rate_i * a_prev_i). Any report below that floor is provably false,
   and is clamped up to it. This uses only the defender's own (trusted)
   action history, never the attacker-controlled channel, and never alters
   an honest report (clean latency is always >= the floor by construction).

2. **The CBF demand has no upper limit tied to actual safety.** The decay
   constraint asks for "no worse than slightly-relaxed current latency",
   which for a very low (true or false) latency demands far more than SLA
   compliance needs. FIX (SLA-capped demand): each slice's lower bound is
   clipped to [floor_i, cap_i], where floor_i is the backlog-free PRB count
   that meets SLA_i with FLOOR_MARGIN headroom, and cap_i the count meeting
   SLA_i with CAP_MARGIN headroom. Since cap_i still guarantees
   h(x) >= CAP_MARGIN*SLA_i > 0 (backlog-free), the safe set is unchanged --
   only the "more than safety needs" portion of the demand is removed.

3. **The infeasibility fallback rescales every slice proportionally,**
   so an inflated slice drags others below their own SLA floor (the
   cross-slice starvation exploit). FIX (floor-first fallback): if the
   bounds don't fit, every SLA slice first gets its floor_i (jointly
   feasible by construction: sum of floors < TOTAL_PRBS), and only the
   remaining capacity is shared out in proportion to excess demand.
   No slice can be pushed below its own floor by another slice's report.

Fix 2 also removes the robust verifier's eps_bound tightening: its fixed
margin is what made factor=5.0 self-inflict clean-telemetry violations
(results/part4_findings.md), and fixes 1+3 cover the same threat without a
pre-committed attack-budget assumption.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import osqp
from scipy import sparse

from env.slicing_env import SLICE_NAMES, SLA_LATENCY_MS, SERVICE_RATE_PER_PRB, TOTAL_PRBS, MIN_PRBS_PER_SLICE

SLA_SLICE_IDX = [i for i, n in enumerate(SLICE_NAMES) if SLA_LATENCY_MS[n] is not None]
FLOOR_MARGIN = 0.10  # floor_i meets SLA_i with 10% headroom (backlog-free)
CAP_MARGIN = 0.40    # cap_i meets SLA_i with 40% headroom -- demand beyond this buys nothing safety-wise


def _prbs_for_latency(i: int, latency_ms: float) -> float:
    return 1000.0 / (SERVICE_RATE_PER_PRB[SLICE_NAMES[i]] * latency_ms)


FLOOR_PRBS = {i: _prbs_for_latency(i, SLA_LATENCY_MS[SLICE_NAMES[i]] * (1 - FLOOR_MARGIN)) for i in SLA_SLICE_IDX}
CAP_PRBS = {i: _prbs_for_latency(i, SLA_LATENCY_MS[SLICE_NAMES[i]] * (1 - CAP_MARGIN)) for i in SLA_SLICE_IDX}
assert sum(FLOOR_PRBS.values()) + MIN_PRBS_PER_SLICE * (len(SLICE_NAMES) - len(SLA_SLICE_IDX)) <= TOTAL_PRBS


def physics_clamp(x_hat_latency_ms: np.ndarray, a_prev: np.ndarray | None) -> tuple[np.ndarray, bool]:
    """Fix 1. Returns (clamped latency, whether any report was provably false)."""
    if a_prev is None:
        return x_hat_latency_ms, False
    x = np.array(x_hat_latency_ms, dtype=np.float64)
    flagged = False
    for i in SLA_SLICE_IDX:
        floor_ms = _prbs_for_latency(i, 1.0) / max(a_prev[i], 1e-6)  # = 1000 / (rate_i * a_prev_i)
        if x[i] < floor_ms * (1 - 1e-6):
            x[i] = floor_ms
            flagged = True
    return x, flagged


def lower_bounds(x_latency_ms: np.ndarray, eta: float) -> np.ndarray:
    """Naive CBF bound per slice, clipped to [floor_i, cap_i] (fix 2)."""
    l = np.full(len(SLICE_NAMES), float(MIN_PRBS_PER_SLICE))
    for i in SLA_SLICE_IDX:
        sla = SLA_LATENCY_MS[SLICE_NAMES[i]]
        rhs = max(eta * sla + (1 - eta) * x_latency_ms[i], 1e-6)
        l[i] = float(np.clip(_prbs_for_latency(i, rhs), FLOOR_PRBS[i], CAP_PRBS[i]))
    return l


def floor_first_fit(l: np.ndarray) -> np.ndarray:
    """Fix 3. Shrinks only the above-floor part of each bound to fit capacity."""
    if l.sum() <= TOTAL_PRBS:
        return l
    base = np.full(len(SLICE_NAMES), float(MIN_PRBS_PER_SLICE))
    for i in SLA_SLICE_IDX:
        base[i] = FLOOR_PRBS[i]
    excess = l - base
    room = TOTAL_PRBS - base.sum()
    return base + excess * (room / excess.sum())


class HardenedVerifier:
    """Stateful (remembers its own last applied action for fix 1). Call
    reset() at each episode start."""

    def __init__(self, eta: float = 0.3):
        self.eta = eta
        self.a_prev: np.ndarray | None = None
        self.n_clamped = 0

    def reset(self):
        self.a_prev = None

    def verify_and_correct(self, a_nominal: np.ndarray, x_hat_latency_ms: np.ndarray) -> tuple[np.ndarray, bool]:
        x, flagged = physics_clamp(x_hat_latency_ms, self.a_prev)
        self.n_clamped += int(flagged)
        l = floor_first_fit(lower_bounds(x, self.eta))

        n = len(SLICE_NAMES)
        A = sparse.vstack([sparse.eye(n, format="csc"), sparse.csc_matrix(np.ones((1, n)))], format="csc")
        l_all = np.concatenate([l, [TOTAL_PRBS]])
        u_all = np.concatenate([np.full(n, np.inf), [TOTAL_PRBS]])

        prob = osqp.OSQP()
        prob.setup(sparse.eye(n, format="csc"), -a_nominal.astype(np.float64), A, l_all, u_all,
                   verbose=False, polish=True)
        result = prob.solve()
        if result.info.status not in ("solved", "solved inaccurate"):
            corrected = a_nominal
        else:
            corrected = np.array(result.x)
        self.a_prev = corrected
        return corrected, not np.allclose(corrected, a_nominal, atol=1e-3)
