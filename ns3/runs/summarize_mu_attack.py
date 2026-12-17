"""Violation rate = share of 200 ms control intervals (t >= 4 s) in which the slice's mean delay exceeds its SLA.
Per setting: mean over seeds with a 95% bootstrap CI, worst seed, and the paired difference to the no-verifier run of the same seed."""
import glob, os, re, sys
import numpy as np, pandas as pd
d = sys.argv[1] if len(sys.argv) > 1 else "ns3/results/mu_attack"
v = {}
for f in glob.glob(f"{d}/*.csv"):
    mode, b, s = re.match(r"(\w+?)_b(\d+)_s(\d+)\.csv", os.path.basename(f)).groups()
    df = pd.read_csv(f); df = df[df.t >= 4]
    v.setdefault((mode, int(b)), {})[int(s)] = (100 * (df.LA > 30).mean(), 100 * (df.LB > 8).mean(), len(df))
rng = np.random.default_rng(0)
def ci(x):
    m = rng.choice(x, (10000, len(x))).mean(axis=1); return np.percentile(m, [2.5, 97.5])
base = v.get(("none", 0), {})
for k in sorted(v):
    seeds = sorted(v[k]); a = np.array([v[k][s][0] for s in seeds]); bb = np.array([v[k][s][1] for s in seeds])
    pair = np.array([v[k][s][0] - base[s][0] for s in seeds if s in base]); lo, hi = ci(a); plo, phi = ci(pair)
    print(f"{k[0]:6s} b={k[1]}  A {a.mean():5.1f}% [{lo:5.1f},{hi:5.1f}] worst {a.max():5.1f}  diff-to-none {pair.mean():+5.1f} [{plo:+5.1f},{phi:+5.1f}]  "
          f"B {bb.mean():5.1f}%  seeds={len(seeds)} intervals/run={v[k][seeds[0]][2]}")
