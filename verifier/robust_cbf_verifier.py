"""Phase 4 robust CBF-QP safety verifier (TECHNICAL_SPEC.md section 5,
"Robust verifier (Phase 4) -- the min-max extension").

QP as specified:
    minimize_a   || a - a_nominal ||^2
    subject to:  h(f(x_hat, a)) >= (1-eta)*h(x_hat) + L_h * eps_bound

Reduces to the same linear-lower-bound form as the naive verifier
(verifier/cbf_verifier.py), just with a tightened RHS:

    lat_i(a) <= eta*Lambda_i + (1-eta)*lat_i(x_hat) - L_h*eps_bound  =: RHS_i
    => a_i >= 1000 / (rate_i * RHS_i)

L_h derivation (exact, not estimated): h(x) = Lambda_i - lat_i(x), and the
naive/robust verifier's RHS formula plugs x_hat's reported latency directly
into lat_i(x_hat) -- there is no intermediate nonlinear transform between
the raw perturbed telemetry channel and h's input for this specific,
backlog-independent-steady-state formulation (see cbf_verifier.py's
docstring). So d h(x_hat) / d x_hat_latency_i = -1 exactly, i.e. L_h = 1,
in the same units (ms) as the telemetry itself. This is an exact property
of this closed-form verifier, not an empirical estimate -- if a future
version of the verifier uses a nonlinear latency model (e.g. reintroducing
backlog-dependence), L_h would need to be re-derived or estimated instead.

eps_bound: the assumed worst-case L_inf corruption on the reported latency
channels, in ms. Per spec: "should be set equal to (or larger than) the
attack budget from Section 4/Part 1." Part 1's search (attack/, see
results/part1_findings.md) swept eps_factor in {1,2,5,10,20} x each
feature's real std (URLLC latency std ~1.79ms, eMBB latency std ~2.83ms,
from detector/detector_config.json) and found no quiet-and-unsafe attack at
any of those budgets. Default eps_bound here is set per-slice from that
same real std x a configurable factor.

**factor=3.0 default, calibrated empirically (2026-09-19), NOT factor=5.0:**
tightening BOTH SLA slices' floors by eps_bound simultaneously demands more
combined capacity than this system always has slack for -- at factor=5.0,
this caused the robust verifier to induce its OWN eMBB SLA violations under
completely CLEAN telemetry (20/2000 steps, no attacker involved), because
protecting URLLC's margin pulled PRBs away from eMBB via the shared-capacity
constraint (the exact cross-slice-starvation mechanism TECHNICAL_SPEC.md's
naive-verifier notes already flagged as a risk of the proportional-rescaling
infeasibility fallback -- confirmed here to also apply to the robust
verifier's own conservatism, not just to an attacker). A factor sweep found
zero clean-telemetry violations through factor=3.0, first violations
appearing at factor=5.0 -- factor=3.0 is the calibrated safe default,
comfortably within Part 1's own tested attack-budget range.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import osqp
from scipy import sparse

from env.slicing_env import SLICE_NAMES, SLA_LATENCY_MS, SERVICE_RATE_PER_PRB, TOTAL_PRBS, MIN_PRBS_PER_SLICE

SLA_SLICE_IDX = [i for i, n in enumerate(SLICE_NAMES) if SLA_LATENCY_MS[n] is not None]
L_H = 1.0  # exact, see module docstring

DETECTOR_CONFIG = os.path.join(os.path.dirname(__file__), "..", "detector", "detector_config.json")
LATENCY_FEATURE_IDX = {0: 3, 1: 4}  # SLICE_NAMES index -> telemetry feature index (URLLC=3, eMBB=4)


def default_eps_bound_ms(factor: float = 3.0) -> dict[int, float]:
    """Per-slice eps_bound (ms), derived from each SLA slice's real telemetry
    std x factor -- consistent with Part 1's own eps_factor convention
    (attack/run_sweep.py's FEATURE_STD_ATTACK), not an arbitrary flat value."""
    with open(DETECTOR_CONFIG) as f:
        std = np.array(json.load(f)["std"])
    return {i: float(std[LATENCY_FEATURE_IDX[i]] * factor) for i in SLA_SLICE_IDX}


def lower_bounds(x_hat_latency_ms: np.ndarray, eta: float, eps_bound: dict[int, float]) -> dict[int, float]:
    """Per-slice minimum PRBs required by the ROBUST CBF decay constraint --
    same as cbf_verifier.py's lower_bounds, but RHS is tightened by
    L_H * eps_bound[i] to guard against up to eps_bound[i] ms of worst-case
    corruption on that slice's reported latency."""
    bounds = {}
    for i in SLA_SLICE_IDX:
        name = SLICE_NAMES[i]
        sla = SLA_LATENCY_MS[name]
        rhs = eta * sla + (1 - eta) * x_hat_latency_ms[i] - L_H * eps_bound[i]
        rhs = max(rhs, 1e-6)  # guard against a corrupted/adversarial x_hat, or too-large eps_bound, driving RHS <= 0
        bounds[i] = 1000.0 / (SERVICE_RATE_PER_PRB[name] * rhs)
    return bounds


def verify_and_correct(
    a_nominal: np.ndarray, x_hat_latency_ms: np.ndarray, eta: float = 0.3,
    eps_bound: dict[int, float] | None = None,
) -> tuple[np.ndarray, bool]:
    """Returns (corrected_action, was_corrected). Same QP structure and
    infeasibility fallback as cbf_verifier.py's verify_and_correct -- only
    the lower-bound calculation differs (robust vs. naive RHS)."""
    if eps_bound is None:
        eps_bound = default_eps_bound_ms()

    n = len(SLICE_NAMES)
    lb = lower_bounds(x_hat_latency_ms, eta, eps_bound)

    l = np.array([lb.get(i, MIN_PRBS_PER_SLICE) for i in range(n)], dtype=np.float64)
    u = np.full(n, np.inf)
    A_box = sparse.eye(n, format="csc")

    A_eq = sparse.csc_matrix(np.ones((1, n)))
    l_eq = np.array([TOTAL_PRBS], dtype=np.float64)
    u_eq = np.array([TOTAL_PRBS], dtype=np.float64)

    if l.sum() > TOTAL_PRBS:
        # Same proportional-rescaling fallback as the naive verifier (kept
        # identical for now -- TECHNICAL_SPEC.md notes this fallback is
        # itself an attack surface; the robust margin reduces how easily an
        # attacker can force infeasibility in the first place, but doesn't
        # change what happens if they do. Worth revisiting separately.)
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
        return a_nominal, False

    corrected = np.array(result.x)
    was_corrected = not np.allclose(corrected, a_nominal, atol=1e-3)
    return corrected, was_corrected
