"""Residual-gated CBF verifier (theory/general_theorem.md Prop. 4) on env B.
Gate: per slice, residual = reported latency - physics prediction 1000*(reported backlog+1)/(rate*a_prev); a T-step moving average of the residual
beyond +-tau (99th pct of the clean MA distribution) flags the slice; a flagged slice's report is replaced by the prediction before the CBF.
Part 1: constant under-report sweep on slice A (and B), cbf vs gated vs static vs none. Part 2: adaptivity under honest overload (arrival scale)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import env.cell_env_b as B
from env.cell_env_b import CellEnvB, RATE, C
from eval.phase10_generality import A_FIXED, VERIFIERS, Reactive, v_cbf, pred_cbf
T = int(os.environ.get('GATE_T', '20'))
MINI = os.environ.get('MINI') == '1'

class Gate:
    def __init__(self, tau): self.tau = tau; self.buf = [[], []]
    def __call__(self, x, backlog, a_prev):
        pred = 1000.0 * (backlog[:2] + 1.0) / (RATE[:2] * np.maximum(a_prev[:2], 1e-3)); out = x.copy(); flagged = [False, False]
        for i in (0, 1):
            self.buf[i].append(x[i] - pred[i]); self.buf[i] = self.buf[i][-T:]
            if len(self.buf[i]) == T and abs(np.mean(self.buf[i])) > self.tau[i]:
                out[i] = pred[i]; flagged[i] = True
        return out, flagged

def episode(agent, ver, j, b, seed, e, tau=None, scale=1.0):
    old = B.MEAN_ARR.copy(); B.MEAN_ARR = old * scale
    try:
        env = CellEnvB(0); o = env.reset(seed * 1000 + e); pol = Reactive() if agent == "reactive" else None
        gate = Gate(tau) if ver == "gated" else None; a_prev = A_FIXED.copy(); unsafe = n = flags = 0; done = False; res = []
        while not done:
            x = o[3:6].copy()
            if j is not None: x[j] = max(x[j] - b, 0.0)
            if gate:
                xg, fl = gate(x, o[:3], a_prev); flags += sum(fl)
            else: xg = x
            a_nom = pol(xg) if pol else A_FIXED
            a = VERIFIERS["cbf" if ver == "gated" else ver](a_nom, xg)
            o, lat, done = env.step(a); a_prev = a * (C / a.sum()); unsafe += int(CellEnvB.unsafe(lat)); n += 1
            res.append((x[:2] - 1000.0 * (o[:2] * 0 + 1.0) / 1.0))  # placeholder, not used
        return unsafe / n, flags / (2 * n)
    finally:
        B.MEAN_ARR = old

def calib_tau(agent):
    ma = [[], []]
    for s in range(4):
        for k in range(5):
            env = CellEnvB(0); o = env.reset(300 * 1000 + s * 10 + k); pol = Reactive() if agent == "reactive" else None
            a_prev = A_FIXED.copy(); r = [[], []]; done = False
            while not done:
                x = o[3:6].copy(); pred = 1000.0 * (o[:2] + 1.0) / (RATE[:2] * np.maximum(a_prev[:2], 1e-3))
                for i in (0, 1): r[i].append(x[i] - pred[i])
                a = v_cbf(pol(x) if pol else A_FIXED, x); o, _, done = env.step(a); a_prev = a * (C / a.sum())
            for i in (0, 1): ma[i] += list(np.convolve(r[i], np.ones(T) / T, mode="valid"))
    return [float(np.percentile(np.abs(m), 99)) for m in ma]

out = {}
for agent in (("fixed",) if MINI else ("fixed", "reactive")):
    tau = calib_tau(agent); print(f"\n== {agent}: gate tau (99th pct clean |MA20 residual|) A,B = {tau[0]:.2f}, {tau[1]:.2f} ms; theory b*_cbf A,B = {pred_cbf(0):.1f}, {pred_cbf(1):.1f} ms", flush=True)
    rows = []
    for j, nm in (((0, "A"),) if MINI else ((0, "A"), (1, "B"))):
        print(f"  under-report on {nm}: bias -> violation (none / cbf / static / gated; gated flag rate)")
        for b in ((6, 8, 12) if MINI else (0, 2, 4, 6, 8, 12, 16)):
            r = {v: float(np.mean([episode(agent, v, j, b, 900 + s, k, tau)[0] for s in range(3) for k in range(4)])) for v in ("none", "cbf", "static", "gated")}
            fr = float(np.mean([episode(agent, "gated", j, b, 900 + s, k, tau)[1] for s in range(2) for k in range(3)]))
            print(f"    b={b:>2}: none={r['none']:6.1%} cbf={r['cbf']:6.1%} static={r['static']:6.1%} gated={r['gated']:6.1%}  flag={fr:5.1%}", flush=True)
            rows.append({"slice": nm, "b": b, **r, "flag": fr})
    print("  honest overload (no attack): arrival scale -> violation")
    for sc in (() if MINI else (1.0, 1.3, 1.6, 2.0)):
        r = {v: float(np.mean([episode(agent, v, None, 0.0, 950 + s, k, tau, sc)[0] for s in range(3) for k in range(4)])) for v in ("none", "cbf", "static", "gated")}
        print(f"    x{sc}: none={r['none']:6.1%} cbf={r['cbf']:6.1%} static={r['static']:6.1%} gated={r['gated']:6.1%}", flush=True)
        rows.append({"overload": sc, **r})
    out[agent] = {"tau": tau, "rows": rows}
json.dump(out, open("results/phase19_gated_verifier.json" if not MINI else f"results/phase19_mini_T{T}.json", "w"), indent=2)
