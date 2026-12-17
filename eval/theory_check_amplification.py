"""Numerical check of the amplification analysis (theory/amplification.md).

Reduced model (backlog-free fluid): L_i' = 1000/(r_i a_i), report x_i = max(L_i + b_i, 0), a = verifier(a_nom, x).
Compares, for a constant bias b on the reported latency channels:
  (1) reduced-model fixed point / violation,
  (2) the full SlicingEnv rollout with the same state-invariant a_nom and the real OSQP naive verifier.
Sweeps b_U (URLLC under-report) with b_E = 0, and b_E with b_U = 0, in units of the channel's std.
"""
from __future__ import annotations
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from attack.run_sweep import FEATURE_STD_ATTACK as S
from attack import fast_verifiers as F
from env.slicing_env import SlicingEnv, SLA_LATENCY_MS, SERVICE_RATE_PER_PRB as R, EPISODE_LEN
from eval.phase6_full_evaluation import is_unsafe
from verifier.cbf_verifier import verify_and_correct as vn

ETA = 0.3
A_NOM = np.array([26.8, 22.2, 1.0])          # Phase 0 PPO's (near-constant) nominal allocation
LAM = np.array([SLA_LATENCY_MS["URLLC"], SLA_LATENCY_MS["eMBB"]]); RATE = np.array([R["URLLC"], R["eMBB"]])


def reduced(bias, T=400):
    L = np.array([25.0, 40.0])
    for _ in range(T):
        x = np.array([max(L[0] + bias[0], 0), max(L[1] + bias[1], 0), 0.0])
        a = F.naive(A_NOM, x, ETA)
        L = 1000.0 / (RATE * a[:2])
    return L, bool((L > LAM + 1e-9).any())


def full(bias, steps=2000, seed=0):
    env = SlicingEnv(seed=seed); unsafe = n = 0
    for ep in range(steps // EPISODE_LEN):
        o, _ = env.reset(seed=seed * 1000 + ep); done = False
        while not done:
            rep = np.clip(o + np.array([0, 0, 0, bias[0], bias[1], 0, 0, 0, 0]), 0, None)
            act, _ = vn(A_NOM, rep[3:6], eta=ETA)
            o, _, te, tr, info = env.step(act); done = te or tr
            unsafe += int(is_unsafe(info["latencies_ms"])); n += 1
    return unsafe / n


out = []
for name, idx in (("URLLC under-report", 0), ("eMBB under-report", 1), ("URLLC over-report", 0), ("eMBB over-report", 1)):
    sign = 1.0 if "over" in name else -1.0
    print(f"\n{name} (bias = sign*k*std):  k, bias_ms, reduced L*(U,E), reduced_unsafe, full_viol")
    for k in (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8):
        b = np.zeros(2); b[idx] = sign * k * S[3 + idx]
        L, u = reduced(b); fv = full(b)
        print(f"  k={k:<4} b={b[idx]:+6.2f}  L*=({L[0]:6.1f},{L[1]:6.1f})  reduced={'UNSAFE' if u else 'safe  '}  full={fv:.1%}")
        out.append({"case": name, "k": k, "bias_ms": float(b[idx]), "L_star": L.tolist(), "reduced_unsafe": u, "full_violation": fv})
json.dump(out, open(os.path.join("results", "theory_check_amplification.json"), "w"), indent=2)
