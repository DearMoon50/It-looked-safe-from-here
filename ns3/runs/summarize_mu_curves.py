"""Multi-UE maps from curve_mu.sh: per run, mean slice delay and mean attached UEs; per cell, median [min, max] over seeds (t >= 4 s)."""
import glob, os, re, sys
import numpy as np, pandas as pd
d = sys.argv[1] if len(sys.argv) > 1 else "ns3/results/mu_curves"
cells, bad = {}, []
for f in glob.glob(f"{d}/*.csv"):
    sl, r, a, s = re.match(r"([AB])_r(\d+)_a([\d.]+)_s(\d+)\.csv", os.path.basename(f)).groups()
    log = f[:-4] + ".log"
    df = pd.read_csv(f); df = df[df.t >= 4]
    n = df["n" + sl]
    if len(df) == 0 or n.sum() == 0: bad.append(os.path.basename(f)); continue
    cells.setdefault((sl, int(r), float(a)), []).append(df["L" + sl][n > 0].mean())
for k in sorted(cells):
    v = cells[k]
    print(f"slice {k[0]} loadB={k[1]:3d} share={k[2]:4.1f}: median {np.median(v):7.1f} ms  [{min(v):7.1f}, {max(v):7.1f}]  n={len(v)}")
print("runs without delivered packets:", len(bad), bad[:10])
