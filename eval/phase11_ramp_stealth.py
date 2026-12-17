"""Slow-ramp stealth test: bias on slice j ramps 0 -> B over the first `ramp` steps then holds. Detector = phase10b LSTM-AE (tau 99th pct clean val).
Reports per-window flag rate, episode-level detection (any window flagged), and SLA violation of the cbf loop in the hold phase."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from env.cell_env_b import CellEnvB
from eval.phase10_generality import A_FIXED, VERIFIERS, Reactive
from eval.phase10b_detector_tradeoff import train_detector, windows

def ep(env, agent, j, B, ramp, seed, e):
    o = env.reset(seed * 1000 + e); pol = Reactive() if agent == "reactive" else None
    rep, viol, t, done = [], [], 0, False
    while not done:
        x = o[3:6].copy()
        if j is not None: x[j] = max(x[j] - B * min(1.0, t / max(ramp, 1)), 0.0)
        rep.append(np.concatenate([o[:3], x]))
        o, lat, done = env.step(VERIFIERS["cbf"](pol(x) if pol else A_FIXED, x))
        viol.append(CellEnvB.unsafe(lat)); t += 1
    return np.array(rep), np.array(viol)

out = {}
for agent in ("fixed", "reactive"):
    m, mean, std, tau, _ = train_detector(agent); env = CellEnvB(0); rows = []
    def errs(r):
        w = (windows(r) - mean) / std
        with torch.no_grad(): return m.reconstruction_error(torch.tensor(w.astype(np.float32))).numpy()
    print(f"\n== {agent}")
    for ramp in (0, 50, 100, 150):
        for B in (3, 4, 6, 8, 10):
            fl, anyd, vh = [], [], []
            for s in range(4):
                for e in range(5):
                    r, v = ep(env, agent, 0, B, ramp, 500 + s, e); er = errs(r) > tau
                    fl.append(er.mean()); anyd.append(er.any()); vh.append(v[len(v) // 2:].mean())
            rows.append({"ramp": ramp, "B": B, "window_flag": float(np.mean(fl)), "episode_detect": float(np.mean(anyd)), "viol_second_half": float(np.mean(vh))})
            print(f"  ramp={ramp:<3} B={B:<2} window_flag={np.mean(fl):6.1%} episode_detect={np.mean(anyd):6.1%} viol(2nd half)={np.mean(vh):6.1%}", flush=True)
    out[agent] = rows
json.dump(out, open("results/phase11_ramp_stealth.json", "w"), indent=2)
