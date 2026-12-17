"""Little's-law prediction error on clean runs: residual r = L - lhat per slice, T-interval moving average; prints percentiles per seed and pooled.
Usage: python gate_residuals.py <dir> <prefix> [T]   (files <dir>/<prefix>_s<seed>.csv, rows with t >= 4 s)"""
import sys, glob, numpy as np, pandas as pd
d, pre = sys.argv[1], sys.argv[2]; T = int(sys.argv[3]) if len(sys.argv) > 3 else 5
pool = {"A": [], "B": []}
for f in sorted(glob.glob(f"{d}/{pre}_s*.csv")):
    df = pd.read_csv(f); df = df[df.t >= 4]
    row = [f.split("/")[-1]]
    for sl, L, lh in (("A", "LA", "lhA"), ("B", "LB", "lhB")):
        r = (df[L] - df[lh]).to_numpy(); ma = np.convolve(r, np.ones(T) / T, mode="valid"); pool[sl] += list(ma)
        row.append(f"{sl}: mean|r|={np.mean(np.abs(r)):6.2f} MA mean={ma.mean():6.2f} p99|MA|={np.percentile(np.abs(ma), 99):6.2f}")
    print("  ".join(row))
for sl in "AB":
    m = np.abs(pool[sl]); print(f"pooled {sl}: p50|MA|={np.percentile(m, 50):.2f} p95={np.percentile(m, 95):.2f} p99={np.percentile(m, 99):.2f} max={m.max():.2f}")
