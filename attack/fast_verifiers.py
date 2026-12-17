"""Closed-form numpy twins of the OSQP verifiers, for attacker look-ahead.
The QP  min ||a - a_nom||^2  s.t. a >= l, sum(a) = TOTAL_PRBS  has the solution
a = max(a_nom - lam, l) with lam found by bisection (water-filling).
Used ONLY inside the attacker's internal model; the defended rollout always
uses the real OSQP verifiers. Agreement is checked in eval/phase9_adaptive_attack.py --selftest."""
from __future__ import annotations
import numpy as np
from env.slicing_env import TOTAL_PRBS, SLICE_NAMES, SLA_LATENCY_MS, SERVICE_RATE_PER_PRB, MIN_PRBS_PER_SLICE
from verifier import hardened_cbf_verifier as H
from verifier import robust_cbf_verifier as R
from verifier import cbf_verifier as N


def project(a_nom, l):
    lo, hi = -1e4, 1e4
    for _ in range(80):
        lam = (lo + hi) / 2
        if np.maximum(a_nom - lam, l).sum() > TOTAL_PRBS: lo = lam
        else: hi = lam
    return np.maximum(a_nom - hi, l)


def naive_lb(x_hat, eta=0.3):
    l = np.full(3, float(MIN_PRBS_PER_SLICE))
    for i in (0, 1):
        n = SLICE_NAMES[i]; rhs = max(eta * SLA_LATENCY_MS[n] + (1 - eta) * x_hat[i], 1e-6)
        l[i] = 1000.0 / (SERVICE_RATE_PER_PRB[n] * rhs)
    return l


def naive(a_nom, x_hat, eta=0.3):
    l = naive_lb(x_hat, eta)
    if l.sum() > TOTAL_PRBS: l = l * (TOTAL_PRBS / l.sum())
    return project(a_nom, l)


def robust(a_nom, x_hat, eps_bound, eta=0.3):
    lb = R.lower_bounds(x_hat, eta, eps_bound)
    l = np.array([lb.get(i, MIN_PRBS_PER_SLICE) for i in range(3)], dtype=float)
    if l.sum() > TOTAL_PRBS: l = l * (TOTAL_PRBS / l.sum())
    return project(a_nom, l)


def hardened(a_nom, x_hat, a_prev, eta=0.3):
    x, _ = H.physics_clamp(x_hat, a_prev)
    return project(a_nom, H.floor_first_fit(H.lower_bounds(x, eta)))
