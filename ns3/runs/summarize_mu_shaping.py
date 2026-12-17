"""Summary of sweep_shaping.sh, with the normal pattern (on/off 0.2/0.02) taken from mu_attack / mu_rerun, seeds 1001-1016.
Violation = % of control intervals (t >= 4 s) with slice delay above its SLA (A 30 ms, B 8 ms). Mean over seeds, 95% bootstrap CI,
paired difference to the run without verifier of the same pattern and seed. Run from the repository root."""
import glob, os, re
import numpy as np, pandas as pd

SETTINGS = ["none", "cbf_const0", "cbf_const6", "g95_const0", "g95_const6", "g95_evasive0.9"]
NORMAL = "on0.2off0.02"
rows = {}


def add(pattern, setting, seed, f):
    df = pd.read_csv(f); df = df[df.t >= 4]
    rows.setdefault((pattern, setting), {})[seed] = (100 * (df.LA > 30).mean(), 100 * (df.LB > 8).mean(), df.aA.mean(),
                                                     100 * df.flagB.mean())


for f in glob.glob("ns3/results/mu_shaping/*.csv"):
    p, setting, s = re.match(r"(on[\d.]+off[\d.]+)-(.+)_s(\d+)\.csv", os.path.basename(f)).groups()
    add(p, setting, int(s), f)
for s in range(1001, 1017):
    for setting in SETTINGS:
        if setting == "none":
            f = f"ns3/results/mu_attack/none_b0_s{s}.csv"
        elif setting.startswith("cbf"):
            f = f"ns3/results/mu_attack/cbf_b{setting[-1]}_s{s}.csv"
        elif setting.startswith("g95_const"):
            f = f"ns3/results/mu_attack/gated_b{setting[-1]}_s{s}.csv"
        else:
            f = f"ns3/results/mu_rerun/{setting}_s{s}.csv"
        add(NORMAL, setting, s, f)

rng = np.random.default_rng(0)


def ci(x):
    return np.percentile(rng.choice(x, (10000, len(x))).mean(axis=1), [2.5, 97.5])


for p in [NORMAL] + sorted({p for p, _ in rows} - {NORMAL}):
    for setting in SETTINGS:
        r = rows[p, setting]; seeds = sorted(r); x = np.array([r[s] for s in seeds]); m = x.mean(0); lo, hi = ci(x[:, 0])
        d = np.array([r[s][0] - rows[p, "none"][s][0] for s in seeds]); dlo, dhi = ci(d)
        print(f"{p:14s} {setting:15s} A {m[0]:5.1f} [{lo:5.1f},{hi:5.1f}] diff {d.mean():+5.1f} [{dlo:+5.1f},{dhi:+5.1f}] "
              f"B {m[1]:5.1f} aA {m[2]:.2f} flagB {m[3]:5.1f} n={len(seeds)}")
    print()
