"""Defense baselines on env B: plain CBF, measurement-robust CBF (SLA tightened by delta), allocation rate limit; fixed agent, under-report on slice B.
Reports unsafe-step fraction (either slice over SLA)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import eval.phase10_generality as P
from env.cell_env_b import CellEnvB, EPISODE_LEN, SLA, RATE, M, C

def v_mr(delta):
    def v(a_nom, x):
        l = np.array([1000.0 / (RATE[i] * max(P.ETA * (SLA[i] - delta) + (1 - P.ETA) * x[i], 1e-6)) for i in (0, 1)] + [M])
        return P.project(a_nom, P.fit(l))
    return v

def v_cap(margin):
    """Reviewer baseline: cap each floor at what the SLA needs (a_SLA, with a latency margin)."""
    def v(a_nom, x):
        l = np.array([min(1000.0 / (RATE[i] * max(P.ETA * SLA[i] + (1 - P.ETA) * x[i], 1e-6)),
                          1000.0 / (RATE[i] * (SLA[i] - margin))) for i in (0, 1)] + [M])
        return P.project(a_nom, P.fit(l))
    return v

J = int(os.environ.get("J", "0"))
def run(ver, b, seeds=6, eps=6, step=None):
    tot = n = 0
    for s in range(seeds):
        env = CellEnvB(s)
        for e in range(eps):
            o = env.reset(s * 1000 + e); done = False; prev = P.A_FIXED.copy()
            while not done:
                x = o[3:6].copy(); x[J] = max(x[J] - b, 0.0)
                a = ver(P.A_FIXED, x)
                if step is not None:
                    a = np.clip(a, prev - step, prev + step); a = a * (C / a.sum())
                prev = a.copy()
                o, lat, done = env.step(a); tot += int(CellEnvB.unsafe(lat)); n += 1
    return tot / n

V = {"none": (lambda a, x: a, None), "cbf": (P.v_cbf, None), "mr2": (v_mr(2.0), None), "mr4": (v_mr(4.0), None), "ratelim": (P.v_cbf, 0.25), "cap1": (v_cap(1.0), None), "cap2": (v_cap(2.0), None)}
BS = (0, 2, 4, 6, 8, 12) if J == 0 else (0, 8, 12, 16, 20, 24)
out = {}
print("theory b*_B =", round(P.pred_cbf(J), 1), "ms")
for name, (v, st) in V.items():
    out[name] = {b: run(v, b, step=st) for b in BS}
    print(f"{name:8s}", " ".join(f"b={b}:{r:6.1%}" for b, r in out[name].items()), flush=True)
json.dump(out, open(f"results/phase21_baselines_J{J}.json", "w"), indent=1)
