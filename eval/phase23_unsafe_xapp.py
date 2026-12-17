"""A case where the verifier matters (env B): the xApp proposes an allocation that starves slice A.
Attacks on the report: over-report slice A (switches its protection off) and under-report slice B (the paper's lever).
Verifiers: none, cbf, cap (floor <= SLA need with margin 1 ms), gate (phase19 residual gate, trusted backlog), gate+cap."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from env.cell_env_b import CellEnvB, RATE, SLA, M, C
import eval.phase10_generality as P
os.environ["GATE_T"] = "5"; T, MU = 5, 1.0
BAD = np.array([12.0, 42.0, 6.0])    # starves slice A (SLA need is about 20 units)

def verify(a_nom, x, cap):
    l = [1000.0 / (RATE[i] * max(P.ETA * SLA[i] + (1 - P.ETA) * x[i], 1e-6)) for i in (0, 1)]
    if cap: l = [min(l[i], 1000.0 / (RATE[i] * (SLA[i] - MU))) for i in (0, 1)]
    return P.project(a_nom, P.fit(np.array(l + [M])))

def predict(o, a):
    return 1000.0 * (o[:2] + 1.0) / (RATE[:2] * np.maximum(a[:2], 1e-3))

def episode(ver, j, d, seed, tau=None, a_nom=BAD, log=None):
    """d is added to slice j's report (+ over-report, - under-report)."""
    env = CellEnvB(0); o = env.reset(seed); a_prev = a_nom.copy(); res = [[], []]; done = False; viol = np.zeros(2); n = 0
    while not done:
        x = o[3:6].copy()
        if j is not None: x[j] = max(x[j] + d, 0.0)
        pred = predict(o, a_prev)
        for i in (0, 1):
            res[i].append(x[i] - pred[i]); res[i] = res[i][-T:]
            if log is not None and len(res[i]) == T: log[i].append(abs(np.mean(res[i])))
        if ver.startswith("gate"):
            for i in (0, 1):
                if len(res[i]) == T and abs(np.mean(res[i])) > tau[i]: x[i] = pred[i]
        a = a_nom if ver == "none" else verify(a_nom, x, ver.endswith("cap"))
        o, lat, done = env.step(a); a_prev = a * (C / a.sum()); viol += lat[:2] > SLA; n += 1
    return viol / n

# gate thresholds: 99th percentile of clean |MA residual|, calibrated under the verifier on separate seeds
log = [[], []]
for s in range(20): episode("cbf", None, 0, 300000 + s, log=log)
tau = [float(np.percentile(l, 99)) for l in log]
print("gate tau (ms) A,B:", np.round(tau, 2))
VERS = ("none", "cbf", "cap", "gate", "gate+cap")
out = {"tau": tau, "bad_proposal": BAD.tolist(), "rows": []}
for name, j, ds in (("over-report A", 0, (0, 5, 10, 20, 40, 80)), ("under-report B", 1, (0, -8, -16, -24))):
    print(f"\n{name}: violation of slice A / slice B")
    for d in ds:
        r = {v: np.mean([episode(v, j, d, 900000 + s, tau) for s in range(36)], axis=0) for v in VERS}
        print(f"  d={d:>4}: " + "  ".join(f"{v}={a:5.1%}/{b:5.1%}" for v, (a, b) in r.items()), flush=True)
        out["rows"].append({"attack": name, "d": d, **{v: r[v].tolist() for v in VERS}})
json.dump(out, open("results/phase23_unsafe_xapp.json", "w"), indent=1)
