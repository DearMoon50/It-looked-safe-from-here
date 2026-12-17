"""Phase 10: does the amplification result generalize? Environment B + two verifier families.

Verifiers (all use the closed-form water-filling projection of the QP; equivalence to OSQP was verified on
env A in attack/fast_verifiers.py):
  cbf     decay-type CBF, floor_i = 1000 / (r_i * (eta*Lam_i + (1-eta)*x_i))      [predicted: under-report hazard]
  shield  threshold rule: if x_i > theta*Lam_i then floor_i = 1000/(r_i*rho*Lam_i) [predicted: over-report hazard]
  static  telemetry-independent floors (SLA met with 10% margin), the Proposition-3 design
Agents: fixed split, reactive (latency-proportional, EMA-smoothed).
Attack: constant additive bias b (ms) on the reported latency of ONE SLA slice.

Predictions (theory/amplification.md, nominal parameters, no knowledge of fading/bursts):
  cbf:    critical under-report b* = eta/(1-eta) * (Lam_j - 1000/(r_j (C - M - 1000/(r_i Lam_i))))
  shield: sustained false trigger for over-report b > (theta - rho) * Lam_j; first (intermittent) trigger once
          b > theta*Lam_j - L_j,clean.

Usage: python eval/phase10_generality.py [--seeds 6] [--steps 2000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env.cell_env_b import C, M, RATE, SLA, CellEnvB, EPISODE_LEN

ETA, THETA, RHO = 0.3, 0.92, 0.40
A_FIXED = np.array([32.0, 22.0, 6.0])
START = np.array([32.0, 22.0, 6.0])


def project(a_nom, l):
    lo, hi = -1e4, 1e4
    for _ in range(80):
        lam = (lo + hi) / 2
        if np.maximum(a_nom - lam, l).sum() > C:
            lo = lam
        else:
            hi = lam
    return np.maximum(a_nom - hi, l)


def fit(l):
    return l * (C / l.sum()) if l.sum() > C else l


def v_cbf(a_nom, x):
    l = np.array([1000.0 / (RATE[i] * max(ETA * SLA[i] + (1 - ETA) * x[i], 1e-6)) for i in (0, 1)] + [M])
    return project(a_nom, fit(l))


def v_shield(a_nom, x):
    l = np.array([1000.0 / (RATE[i] * RHO * SLA[i]) if x[i] > THETA * SLA[i] else M for i in (0, 1)] + [M])
    return project(a_nom, fit(l))


STATIC = np.array([1000.0 / (RATE[i] * 0.9 * SLA[i]) for i in (0, 1)] + [M])


def v_static(a_nom, x):
    return project(a_nom, STATIC)


VERIFIERS = {"none": lambda a, x: a, "cbf": v_cbf, "shield": v_shield, "static": v_static}


class Reactive:
    def __init__(self):
        self.a = START.copy()

    def __call__(self, x):
        w = np.maximum(np.array([x[0] / SLA[0], x[1] / SLA[1], 0.15]), 1e-3)
        t = np.maximum(C * w / w.sum(), 1.0)
        self.a = 0.85 * self.a + 0.15 * t
        return self.a.copy()


def rollout(seed, agent, ver, j, b, steps):
    env = CellEnvB(seed)
    unsafe = n = 0
    for ep in range(steps // EPISODE_LEN):
        o = env.reset(seed * 1000 + ep)
        pol = Reactive() if agent == "reactive" else None
        done = False
        while not done:
            x = o[3:6].copy()
            x[j] = max(x[j] + b, 0.0)
            a_nom = pol(x) if pol else A_FIXED
            o, lat, done = env.step(VERIFIERS[ver](a_nom, x))
            unsafe += int(CellEnvB.unsafe(lat))
            n += 1
    return unsafe / n


def pred_cbf(j):
    i = 1 - j
    l_min = 1000.0 / (RATE[j] * (C - M - 1000.0 / (RATE[i] * SLA[i])))
    return ETA / (1 - ETA) * (SLA[j] - l_min)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    out = {"pred_cbf_ms": {"A": float(pred_cbf(0)), "B": float(pred_cbf(1))},
           "pred_shield_lock_ms": {"A": float((THETA - RHO) * SLA[0]), "B": float((THETA - RHO) * SLA[1])}, "rows": []}
    print("predictions:", json.dumps(out["pred_cbf_ms"]), json.dumps(out["pred_shield_lock_ms"]))
    for agent in ("fixed", "reactive"):
        print(f"\n== agent {agent}: clean violation  " + "  ".join(
            f"{v}={np.mean([rollout(s, agent, v, 0, 0.0, a.steps) for s in range(a.seeds)]):.1%}" for v in VERIFIERS))
        for ver, sign, grid in (("cbf", -1, (0, 2, 4, 5, 6, 7, 8, 10, 14, 18, 24)),
                                ("shield", +1, (0, 2, 4, 6, 8, 11, 14, 18, 24, 30))):
            for j, nm in ((0, "A"), (1, "B")):
                row = []
                for b in grid:
                    v = float(np.mean([rollout(s, agent, ver, j, sign * b, a.steps) for s in range(a.seeds)]))
                    row.append((b, v))
                    out["rows"].append({"agent": agent, "verifier": ver, "slice": nm, "bias_ms": sign * b, "violation": v})
                print(f"  {ver:<6} slice {nm} {'under' if sign < 0 else 'over '}-report |b|(ms):viol  " +
                      " ".join(f"{b}:{v:.0%}" for b, v in row), flush=True)
        # controls: no verifier and static floors under the strongest biases
        for ver in ("none", "static"):
            for j, nm in ((0, "A"), (1, "B")):
                for sign in (-1, 1):
                    v = float(np.mean([rollout(s, agent, ver, j, sign * 24, a.steps) for s in range(a.seeds)]))
                    out["rows"].append({"agent": agent, "verifier": ver, "slice": nm, "bias_ms": sign * 24, "violation": v})
                    print(f"  {ver:<6} slice {nm} bias {sign * 24:+d}: {v:.1%}")
    json.dump(out, open(os.path.join("results", "phase10_generality.json"), "w"), indent=2)
