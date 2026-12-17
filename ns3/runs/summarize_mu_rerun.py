"""Summary of sweep_mu_rerun.sh plus the reused mu_attack runs (same binary and seeds).
Violation = % of control intervals (t >= 4 s) with slice A delay above its SLA. Mean over seeds, 95% bootstrap CI,
paired difference to a reference run of the same seed."""
import glob, os, re
import numpy as np, pandas as pd

rows = {}


def add(key, seed, f, sla_a, sla_b):
    df = pd.read_csv(f); df = df[df.t >= 4]
    rows.setdefault(key, {})[seed] = (100 * (df.LA > sla_a).mean(), 100 * (df.LB > sla_b).mean(), df.aA.mean(),
                                      100 * df.flagA.mean(), 100 * df.flagB.mean(), len(df))


for f in glob.glob("ns3/results/mu_rerun/*.csv"):
    tag, s = re.match(r"(.+)_s(\d+)\.csv", os.path.basename(f)).groups()
    m = re.match(r"cfg(\d+)x(\d+)-", tag)
    add(tag, int(s), f, *(map(int, m.groups()) if m else (30, 8)))
for f in glob.glob("ns3/results/mu_attack/*.csv"):
    mode, b, s = re.match(r"(\w+?)_b(\d+)_s(\d+)\.csv", os.path.basename(f)).groups()
    mode = "g95" if mode == "gated" else mode
    add(f"{mode}_const{b}", int(s), f, 30, 8)

rng = np.random.default_rng(0)


def ci(x):
    return np.percentile(rng.choice(x, (10000, len(x))).mean(axis=1), [2.5, 97.5])


def ref_of(tag):
    m = re.match(r"(cfg\d+x\d+)-", tag)
    return f"{m.group(1)}-none_const0" if m else "none_const0"


for tag in sorted(rows):
    r = rows[tag]; seeds = sorted(r); x = np.array([r[s] for s in seeds]); mean = x.mean(0); lo, hi = ci(x[:, 0])
    ref = rows[ref_of(tag)]
    pair = np.array([r[s][0] - ref[s][0] for s in seeds if s in ref]); plo, phi = ci(pair)
    print(f"{tag:26s} A {mean[0]:5.1f} [{lo:5.1f},{hi:5.1f}] worst {x[:,0].max():5.1f} diff {pair.mean():+5.1f} [{plo:+5.1f},{phi:+5.1f}] "
          f"B {mean[1]:5.1f} aA {mean[2]:.2f} flagA {mean[3]:5.1f} flagB {mean[4]:5.1f} n={len(seeds)}")
