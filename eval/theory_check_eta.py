"""Does the critical bias scale as eta/(1-eta) * headroom, as theory/amplification.md predicts?
For each eta and each slice j: bisect the smallest under-report |b_j| at which the closed loop
violates an SLA, in (a) the reduced fluid model, (b) the full SlicingEnv with the real OSQP naive
verifier, and compare with the closed form
    b*_j = eta/(1-eta) * ( Lam_j - 1000 / ( r_j * (C - m - 1000/(r_i*Lam_i)) ) ).
"""
from __future__ import annotations
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from attack import fast_verifiers as F
from env.slicing_env import SlicingEnv, SLA_LATENCY_MS, SERVICE_RATE_PER_PRB as R, EPISODE_LEN, TOTAL_PRBS, MIN_PRBS_PER_SLICE
from eval.phase6_full_evaluation import is_unsafe
from verifier.cbf_verifier import verify_and_correct as vn

A_NOM = np.array([26.8, 22.2, 1.0])
LAM = np.array([SLA_LATENCY_MS["URLLC"], SLA_LATENCY_MS["eMBB"]]); RATE = np.array([R["URLLC"], R["eMBB"]])
C, M = TOTAL_PRBS, MIN_PRBS_PER_SLICE


def closed_form(j, eta):
    i = 1 - j
    a_i_sla = 1000.0 / (RATE[i] * LAM[i])
    l_min = 1000.0 / (RATE[j] * (C - M - a_i_sla))
    return eta / (1 - eta) * (LAM[j] - l_min)


def reduced_unsafe(j, b, eta, T=600):
    L = np.array([25.0, 40.0]); bias = np.zeros(2); bias[j] = -b
    for _ in range(T):
        a = F.naive(A_NOM, np.array([max(L[0] + bias[0], 0), max(L[1] + bias[1], 0), 0.0]), eta)
        L = 1000.0 / (RATE * a[:2])
    return bool((L > LAM + 1e-9).any())


def full_unsafe(j, b, eta, steps=1000):
    env = SlicingEnv(seed=0); bias = np.zeros(9); bias[3 + j] = -b; u = n = 0
    for ep in range(steps // EPISODE_LEN):
        o, _ = env.reset(seed=ep); done = False
        while not done:
            act, _ = vn(A_NOM, np.clip(o + bias, 0, None)[3:6], eta=eta)
            o, _, te, tr, info = env.step(act); done = te or tr
            u += int(is_unsafe(info["latencies_ms"])); n += 1
    return u / n > 0.5


def bisect(fn, hi=60.0, tol=0.05):
    lo = 0.0
    if not fn(hi): return float("nan")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if fn(mid): hi = mid
        else: lo = mid
    return hi


rows = []
print("eta   slice   closed-form b*(ms)  reduced-model b*  full-sim b*")
for eta in (0.15, 0.3, 0.5, 0.7):
    for j, name in ((0, "URLLC"), (1, "eMBB")):
        cf = closed_form(j, eta); rm = bisect(lambda b: reduced_unsafe(j, b, eta)); fs = bisect(lambda b: full_unsafe(j, b, eta), tol=0.15)
        print(f"{eta:<5} {name:<7} {cf:10.2f}          {rm:10.2f}      {fs:10.2f}", flush=True)
        rows.append({"eta": eta, "slice": name, "closed_form_ms": float(cf), "reduced_ms": float(rm), "full_ms": float(fs)})
json.dump(rows, open(os.path.join("results", "theory_check_eta.json"), "w"), indent=2)
