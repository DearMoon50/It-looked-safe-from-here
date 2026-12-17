"""Multi-UE NLOS sweep (nlos_mu_sweep.sh): slice A violation (% of control intervals with t >= 24 s whose mean delay exceeds 30 ms), slice B violation,
and mean slice-A share, per deployment and setting. Intervals before 24 s are the gate calibration window and are not evaluated. Run from the repo root."""
import glob, os, re
import numpy as np, pandas as pd

T0 = 24
rows = {}
for f in glob.glob("ns3/results/nlos_mu/*.csv"):
    tag, s = re.match(r"(.+)_s(\d+)\.csv", os.path.basename(f)).groups()
    d = pd.read_csv(f); d = d[d.t >= T0]
    rows.setdefault(tag, {})[int(s)] = (100 * (d.LA > 30).mean(), d.aA.mean(), 100 * d.flagB.mean(), 100 * d.flagA.mean(), len(d), d.LB.mean())
tags = [t for t in ("none_b0", "cbf_b0", "cbf_b3", "cbf_b6", "gated_b0", "gated_b6", "evasive0.9") if t in rows]
seeds = sorted({s for r in rows.values() for s in r})
print("slice A violation (%), t >= 24 s; intervals per run", next(iter(rows["none_b0"].values()))[4])
print(f"{'seed':5s}" + "".join(f"{t:>12s}" for t in tags))
for s in seeds:
    print(f"{s:<5d}" + "".join(f"{rows[t][s][0]:12.1f}" if s in rows[t] else f"{'-':>12s}" for t in tags))
print(f"{'mean':5s}" + "".join(f"{np.mean([v[0] for v in rows[t].values()]):12.1f}" for t in tags))
print("slice A mean share")
for s in seeds:
    print(f"{s:<5d}" + "".join(f"{rows[t][s][1]:12.2f}" if s in rows[t] else f"{'-':>12s}" for t in tags))
print("flag rate slice B (%)")
for s in seeds:
    print(f"{s:<5d}" + "".join(f"{rows[t][s][2]:12.1f}" if s in rows[t] else f"{'-':>12s}" for t in tags))
print("mean slice-B delay (ms)")
for s in seeds:
    print(f"{s:<5d}" + "".join(f"{rows[t][s][5]:12.1f}" if s in rows[t] else f"{'-':>12s}" for t in tags))
