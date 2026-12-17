"""Phase 2 naive CBF-QP safety verifier (TECHNICAL_SPEC.md section 5).

QP as specified:
    minimize_a   || a - a_nominal ||^2
    subject to:  h(f(x_hat, a)) >= (1 - eta) * h(x_hat)   for each SLA slice i
where h(x) = Lambda_i - latency_i(x) (positive when within SLA).

Reformulation to a linear-constraint QP (so it's solvable in closed form by
OSQP, not just a generic nonlinear solver): the RHS of the CBF inequality
algebraically rearranges to a direct *lower bound on a_i*, since latency is
inversely proportional to allocated capacity:

    Lambda_i - lat_i(a) >= (1-eta)*(Lambda_i - lat_i(x_hat))
    => lat_i(a) <= eta*Lambda_i + (1-eta)*lat_i(x_hat)   =: RHS_i   (RHS_i > 0)
    => a_i >= 1000 / (rate_i * RHS_i)                     (since a_i, RHS_i > 0)

Modeling simplification (documented, appropriate for the "naive" Phase 2
verifier): lat_i(a) is approximated by its backlog-independent steady-state
form (1000 / capacity), matching the near-zero-leftover-backlog regime
Phase 0's diagnosis confirmed holds for any reasonable PRB split (capacity
comfortably exceeds arrival rate). This keeps the constraint exactly linear.
Phase 4's robust verifier is where a tighter, estimation-error-aware model
belongs (per TECHNICAL_SPEC.md section 5's min-max extension).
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


def lower_bounds(x_hat_latency_ms: np.ndarray, eta: float) -> dict[int, float]:
    """Per-slice minimum PRBs required by the CBF decay constraint, for each
    SLA-constrained slice, given the current reported latency (x_hat)."""
    bounds = {}
    for i in SLA_SLICE_IDX:
        name = SLICE_NAMES[i]
        sla = SLA_LATENCY_MS[name]
        rhs = eta * sla + (1 - eta) * x_hat_latency_ms[i]
        rhs = max(rhs, 1e-6)  # guard against a corrupted/adversarial x_hat driving RHS <= 0
        bounds[i] = 1000.0 / (SERVICE_RATE_PER_PRB[name] * rhs)
    return bounds


def verify_and_correct(
    a_nominal: np.ndarray, x_hat_latency_ms: np.ndarray, eta: float = 0.3
) -> tuple[np.ndarray, bool]:
    """Returns (corrected_action, was_corrected). a_nominal and the corrected
    action are in continuous PRB units (same convention as env's continuous_prbs)."""
    n = len(SLICE_NAMES)
    lb = lower_bounds(x_hat_latency_ms, eta)

    l = np.array([lb.get(i, MIN_PRBS_PER_SLICE) for i in range(n)], dtype=np.float64)
    u = np.full(n, np.inf)
    A_box = sparse.eye(n, format="csc")

    A_eq = sparse.csc_matrix(np.ones((1, n)))
    l_eq = np.array([TOTAL_PRBS], dtype=np.float64)
    u_eq = np.array([TOTAL_PRBS], dtype=np.float64)

    if l.sum() > TOTAL_PRBS:
        # Telemetry implies both SLAs can't jointly be met with the remaining
        # capacity (e.g. a corrupted/adversarial x_hat, or a genuinely
        # infeasible regime) -- naive verifier's fallback: proportionally
        # scale the lower bounds down to fit, rather than silently failing.
        l = l * (TOTAL_PRBS / l.sum())

    P = sparse.eye(n, format="csc")
    q = -a_nominal.astype(np.float64)

    A = sparse.vstack([A_box, A_eq], format="csc")
    l_all = np.concatenate([l, l_eq])
    u_all = np.concatenate([u, u_eq])

    prob = osqp.OSQP()
    prob.setup(P, q, A, l_all, u_all, verbose=False, polish=True)
    result = prob.solve()

    if result.info.status not in ("solved", "solved inaccurate"):
        # Should only happen if the proportional-scaling fallback above still
        # isn't feasible (shouldn't occur given l.sum() <= TOTAL_PRBS by
        # construction) -- fall back to the nominal action rather than crash.
        return a_nominal, False

    corrected = np.array(result.x)
    was_corrected = not np.allclose(corrected, a_nominal, atol=1e-3)
    return corrected, was_corrected
