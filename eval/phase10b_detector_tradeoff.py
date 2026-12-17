"""Phase 10b: the evade-the-detector vs break-the-verifier trade-off, in an environment where telemetry has
realistic natural variance (env B: fading + bursts), with a detector TRAINED ON THAT ENVIRONMENT.

Theory (theory/amplification.md) gives the verifier's critical under-report b*_j. A stealthy attack that breaks
the CBF verifier exists iff the detector's undetected-bias budget b_det >= b*_j. This script measures, per
constant under-report b on slice A or B:
   detection  = fraction of 10-step windows (after warm-up) with LSTM-AE error > tau (tau = 99th pct of clean val)
   violation  = SLA violation rate of the closed loop with the cbf verifier (and with no verifier)
Detector: LSTM autoencoder (detector/model.py) on the 6 reported features [backlog x3, latency x3].

Usage: python eval/phase10b_detector_tradeoff.py [--agents fixed,reactive] [--seeds 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from detector.model import LSTMAutoencoder, SEQ_LEN
from env.cell_env_b import CellEnvB, EPISODE_LEN
from eval.phase10_generality import A_FIXED, VERIFIERS, Reactive, pred_cbf


def episode(env, agent, ver, j, b, seed, ep):
    o = env.reset(seed * 1000 + ep)
    pol = Reactive() if agent == "reactive" else None
    rep, unsafe, n, done = [], 0, 0, False
    while not done:
        x = o[3:6].copy()
        if j is not None:
            x[j] = max(x[j] + b, 0.0)
        reported = np.concatenate([o[:3], x])
        rep.append(reported)
        a_nom = pol(x) if pol else A_FIXED
        o, lat, done = env.step(VERIFIERS[ver](a_nom, x))
        unsafe += int(CellEnvB.unsafe(lat))
        n += 1
    return np.array(rep), unsafe / n


def windows(ep):
    return np.array([ep[s:s + SEQ_LEN] for s in range(len(ep) - SEQ_LEN + 1)], dtype=np.float32)


def train_detector(agent, epochs=25):
    env = CellEnvB(0)
    tr = [episode(env, agent, "none", None, 0.0, 100, e)[0] for e in range(60)]
    va = [episode(env, agent, "none", None, 0.0, 200, e)[0] for e in range(20)]
    flat = np.concatenate(tr)
    mean, std = flat.mean(0), np.maximum(flat.std(0), 1e-6)
    W = lambda eps: torch.tensor(((np.concatenate([windows(e) for e in eps]) - mean) / std).astype(np.float32))
    wt, wv = W(tr), W(va)
    torch.manual_seed(0)
    m = LSTMAutoencoder(n_features=6)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(wt))
        for i in range(0, len(wt), 64):
            bt = wt[perm[i:i + 64]]
            opt.zero_grad()
            nn.functional.mse_loss(m(bt), bt).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        tau = float(np.percentile(m.reconstruction_error(wv).numpy(), 99))
    return m, mean, std, tau, std


def flag_rate(det, eps):
    m, mean, std, tau, _ = det
    with torch.no_grad():
        err = m.reconstruction_error(torch.tensor(((np.concatenate([windows(e) for e in eps]) - mean) / std).astype(np.float32))).numpy()
    return float((err > tau).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="fixed,reactive")
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    out = {}
    for agent in a.agents.split(","):
        det = train_detector(agent)
        print(f"\n== agent {agent}: detector tau(99th pct clean val) = {det[3]:.4f}; natural std of reported latency "
              f"(A,B) = ({det[4][3]:.1f}, {det[4][4]:.1f}) ms; theory b*_cbf (A,B) = ({pred_cbf(0):.1f}, {pred_cbf(1):.1f}) ms")
        env = CellEnvB(0)
        clean = [episode(env, agent, "cbf", None, 0.0, 300 + s, e)[0] for s in range(a.seeds) for e in range(5)]
        print(f"  clean flag rate (cbf in loop) = {flag_rate(det, clean):.1%}")
        rows = []
        for j, nm in ((0, "A"), (1, "B")):
            for b in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20):
                reps, vc, vn = [], [], []
                for s in range(a.seeds):
                    for e in range(5):
                        r, v = episode(env, agent, "cbf", j, -b, 400 + s, e)
                        reps.append(r)
                        vc.append(v)
                        vn.append(episode(env, agent, "none", j, -b, 400 + s, e)[1])
                fr = flag_rate(det, reps)
                rows.append({"slice": nm, "b_ms": b, "flag_rate": fr, "viol_cbf": float(np.mean(vc)), "viol_none": float(np.mean(vn))})
                print(f"  slice {nm} under-report {b:>2} ms: detected {fr:6.1%}  viol(cbf)={np.mean(vc):6.1%}  viol(no verifier)={np.mean(vn):6.1%}", flush=True)
        out[agent] = {"tau": det[3], "natural_std": det[4].tolist(), "rows": rows}
    json.dump(out, open(os.path.join("results", "phase10b_detector_tradeoff.json"), "w"), indent=2)
