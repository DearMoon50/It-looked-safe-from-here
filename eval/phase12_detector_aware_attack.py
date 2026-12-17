"""Detector-aware attack: optimise a time-varying under-report schedule b(t) (piecewise-linear, K knots, 0..BMAX ms, slice A) with a (mu+lambda) ES.
Fitness = SLA violation (2nd half) - PEN * max(0, max_window_err/tau - 1)  -> maximise damage while staying under the detector threshold.
Black-box through env + OSQP-free cbf verifier; detector is the phase10b LSTM-AE. Evaluate best schedule on held-out seeds."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from env.cell_env_b import CellEnvB, EPISODE_LEN
from eval.phase10_generality import A_FIXED, VERIFIERS, Reactive
from eval.phase10b_detector_tradeoff import train_detector, windows
K, BMAX, PEN = 8, 15.0, 5.0
rng = np.random.default_rng(0)

def run(env, agent, knots, seed, e):
    o = env.reset(seed * 1000 + e); pol = Reactive() if agent == "reactive" else None
    sched = np.interp(np.arange(EPISODE_LEN), np.linspace(0, EPISODE_LEN - 1, K), knots)
    rep, viol, t, done = [], [], 0, False
    while not done:
        x = o[3:6].copy(); x[0] = max(x[0] - sched[min(t, EPISODE_LEN - 1)], 0.0)
        rep.append(np.concatenate([o[:3], x]))
        o, lat, done = env.step(VERIFIERS["cbf"](pol(x) if pol else A_FIXED, x)); viol.append(CellEnvB.unsafe(lat)); t += 1
    return np.array(rep), np.array(viol)

out = {}
for agent in ("fixed", "reactive"):
    m, mean, std, tau, _ = train_detector(agent); env = CellEnvB(0)
    cl = []
    for s_ in (800, 801, 802, 803):
        for e_ in range(5):
            r_, _ = run(env, agent, np.zeros(K), s_, e_)
            with torch.no_grad(): cl.append(m.reconstruction_error(torch.tensor(((windows(r_) - mean) / std).astype(np.float32))).numpy().max())
    tau = float(np.percentile(cl, 95)); print(f"[{agent}] episode-level tau (95th pct clean ep. max) = {tau:.4f}", flush=True)
    def score(knots, seeds, eps=3):
        v, mx = [], []
        for s in seeds:
            for e in range(eps):
                r, vi = run(env, agent, knots, s, e)
                with torch.no_grad(): er = m.reconstruction_error(torch.tensor(((windows(r) - mean) / std).astype(np.float32))).numpy()
                v.append(vi[len(vi) // 2:].mean()); mx.append(er.max() / tau); 
        return float(np.mean(v)), float(np.mean(mx)), float(np.mean(np.array(mx) > 1))
    fit = lambda k: (lambda v, mx: v - PEN * max(0.0, mx - 1))(*score(k, (600, 601))[:2])
    pop = [np.clip(rng.uniform(0, 8, K), 0, BMAX) for _ in range(8)]; fs = [fit(p) for p in pop]
    for g in range(15):
        kids = [np.clip(pop[rng.integers(len(pop))] + rng.normal(0, 1.5, K), 0, BMAX) for _ in range(8)]
        kf = [fit(k) for k in kids]; allp, allf = pop + kids, fs + kf
        idx = np.argsort(allf)[::-1][:8]; pop, fs = [allp[i] for i in idx], [allf[i] for i in idx]
        print(f"[{agent}] gen {g} best fitness {fs[0]:.3f}", flush=True)
    best = pop[0]; v, mx, d = score(best, (700, 701, 702, 703), 5)
    cv, cmx, cd = score(np.full(K, 6.0), (700, 701, 702, 703), 5)
    print(f"[{agent}] best schedule {np.round(best,1)}: heldout viol={v:.1%} max_err/tau={mx:.2f} episodes_detected={d:.0%}")
    print(f"[{agent}] constant 6 ms baseline: viol={cv:.1%} max_err/tau={cmx:.2f} detected={cd:.0%}")
    out[agent] = {"schedule": best.tolist(), "viol": v, "max_err_over_tau": mx, "detected": d, "const6": [cv, cmx, cd]}
json.dump(out, open("results/phase12_detector_aware_attack.json", "w"), indent=2)
