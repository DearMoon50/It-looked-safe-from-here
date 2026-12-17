"""Summary of sweep_gate_attacks.sh: slice-A violation % (mean +- 95% CI over seeds), aA, flag rate on B; t >= 4 s."""
import glob, re, numpy as np, pandas as pd, sys
d = sys.argv[1] if len(sys.argv) > 1 else "ns3/results/ga"
rows = {}
for f in glob.glob(f"{d}/ga_*.csv"):
    v, a, p, s = re.search(r"ga_(\w+?)_(\w+?)_([\d.]+)_s(\d+)\.csv", f.replace("\\", "/")).groups()
    df = pd.read_csv(f); df = df[df.t >= 4]
    rows.setdefault((a, float(p), v), []).append((100 * (df.LA > 30).mean(), df.aA.mean(), 100 * df.flagB.mean(), (df.xB - df.LB).mean()))
for k in sorted(rows):
    x = np.array(rows[k]); m = x.mean(0); ci = 1.96 * x[:, 0].std(ddof=1) / np.sqrt(len(x))
    print(f"{k[0]:8s} {k[1]:5.1f} {k[2]:4s}  viol_A={m[0]:5.1f} +-{ci:4.1f} ({x[:,0].min():3.0f}-{x[:,0].max():3.0f})  aA={m[1]:.2f}  flagB={m[2]:5.1f}%  eff.bias={m[3]:6.2f}  n={len(x)}")
