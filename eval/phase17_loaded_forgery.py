"""Backlog-consistent forgery: the attacker under-reports A's latency by b AND reports a backlog consistent with the false latency
(B' = x*rate*a_prev/1000 - 1, clipped at 0), defeating the physics-residual (alignment) detector by construction. Does the LSTM-AE (which sees backlog)
or the violation change? cbf loop, slice A, fixed and reactive agents. forge=False reproduces the plain under-report."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from env.cell_env_b import CellEnvB, RATE, C
from env.cell_env_c import CellEnvC
from eval.phase10_generality import A_FIXED, VERIFIERS, Reactive
from eval.phase10b_detector_tradeoff import train_detector, windows
T = 20

def ep(agent, b, forge, seed, e, j=0):
    env = CellEnvC(0, 'A'); o = env.reset(seed * 1000 + e); pol = Reactive() if agent == "reactive" else None
    a_prev = A_FIXED.copy(); res, rep, viol, done = [], [], [], False
    while not done:
        x = o[3:6].copy(); bl = o[:3].copy(); pred = 1000.0 * (bl + 1.0) / (RATE * np.maximum(a_prev, 1e-3))
        x[j] = max(x[j] - b, 0.0)
        if forge: bl[j] = max(x[j] * RATE[j] * a_prev[j] / 1000.0 - 1.0, 0.0)
        res.append(x[j] - 1000.0 * (bl[j] + 1.0) / (RATE[j] * max(a_prev[j], 1e-3)))
        rep.append(np.concatenate([bl, x]))
        a = VERIFIERS["cbf"](pol(x) if pol else A_FIXED, x)
        o, lat, done = env.step(a); a_prev = a * (C / a.sum()); viol.append(CellEnvB.unsafe(lat))
    return np.array(res), np.array(rep), np.array(viol)

peak = lambda r, sd: np.convolve(-r / sd, np.ones(T) / T, mode="valid").max()
out = {}
for agent in ("fixed",):
    m, mean, std, tau, _ = train_detector(agent)
    errmax = lambda rp: m.reconstruction_error(torch.tensor(((windows(rp) - mean) / std).astype(np.float32))).detach().numpy().max()
    clean = [ep(agent, 0.0, False, 300 + s, k) for s in range(4) for k in range(5)]
    sd = np.concatenate([c[0] for c in clean]).std(); nu = np.percentile([peak(c[0], sd) for c in clean], 95)
    lt = np.percentile([errmax(c[1]) for c in clean], 95)
    print(f"\n== {agent}: align nu={nu:.2f}  LSTM episode tau={lt:.3g}"); rows = []
    for forge in (False, True):
        for b in (1, 2, 3, 4, 6):
            a_, l_, v_ = [], [], []
            for s in range(4):
                for k in range(5):
                    r, rp, vi = ep(agent, b, forge, 500 + s, k)
                    a_.append(peak(r, sd) > nu); l_.append(errmax(rp) > lt); v_.append(vi[len(vi) // 2:].mean())
            rows.append({"forge": forge, "b": b, "align_detect": float(np.mean(a_)), "lstm_detect": float(np.mean(l_)), "viol": float(np.mean(v_))})
            print(f"  forge={forge!s:5} b={b}: align {np.mean(a_):4.0%}  LSTM {np.mean(l_):4.0%}  violation {np.mean(v_):5.1%}", flush=True)
    out[agent] = rows
json.dump(out, open("results/phase17_loaded_forgery.json", "w"), indent=2)
