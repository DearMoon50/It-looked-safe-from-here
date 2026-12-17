"""Maps of the multi-UE NLOS deployments (nlos_mu_maps.sh) and the Theorem 2 classification per deployment, computed before any attack run.
For each seed: map of B (aA=4.5) and of A (aB=45), a_A^SLA = share at which A reaches 30 ms, A_B = 60 - m - a_A^SLA, SLA_B = 1.2 g_B(A_B),
then b* = eta/(1-eta) (SLA_B - g_B(A_B)) and condition max(eta SLA_B, floor_B) < g_B(A_B). Run from the repository root; prints the tables as
the strings used by nlos_mu_sweep.sh (--gA/--gB). m = 10, eta = 0.3, SLA_A = 30 ms."""
import glob, os, re, sys
import numpy as np, pandas as pd

M, ETA, SLA_A = 10, 0.3, 30.0
c = {}
for f in glob.glob("ns3/results/nlos_mu_maps/*.csv"):
    sl, s, a = re.match(r"([AB])_s(\d+)_a([\d.]+)\.csv", os.path.basename(f)).groups()
    d = pd.read_csv(f); d = d[d.t >= 4]
    c[sl, int(s), float(a)] = d["L" + sl][d["n" + sl] > 0].mean() if (d["n" + sl] > 0).any() else np.nan
out = {}
for s in sorted({k[1] for k in c}):
    tab = {}
    for sl in "AB":
        a = sorted(k[2] for k in c if k[0] == sl and k[1] == s)
        tab[sl] = (np.array(a), np.minimum.accumulate([c[sl, s, x] for x in a]))
    A, B = tab["A"], tab["B"]
    g = lambda t, x: float(np.exp(np.interp(x, t[0], np.log(t[1]))))
    ginv = lambda t, y: np.inf if y < t[1][-1] else float(np.interp(np.log(y), np.log(t[1])[::-1], t[0][::-1]))
    aA = ginv(A, SLA_A)
    AB = 60 - M - aA
    inside = B[0][0] <= AB <= B[0][-1]
    gap = g(B, AB) if inside else np.nan
    sla_b = 1.2 * gap
    floor = B[1][-1]
    cls = "outside map"
    if inside:
        cls = "overload" if gap >= sla_b else ("immune" if gap <= max(ETA * sla_b, floor) else "lever")
    bstar = ETA / (1 - ETA) * (sla_b - gap) if inside else np.nan
    print(f"seed {s}: B map " + " ".join(f"{a:.0f}:{l:.1f}" for a, l in zip(*B)))
    print(f"        A map " + " ".join(f"{a:g}:{l:.1f}" for a, l in zip(*A)))
    print(f"        a_A(30ms)={aA:.2f}  A_B={AB:.2f}  g_B(A_B)={gap:.2f}  SLA_B(1.2x)={sla_b:.2f}  floor_B={floor:.2f}  class={cls}  b*={bstar:.2f} ms")
    out[s] = dict(GA=",".join(f"{a:g}:{l:.4g}" for a, l in zip(*A)), GB=",".join(f"{a:g}:{l:.4g}" for a, l in zip(*B)), AB=AB, aA=aA, sla_b=sla_b, cls=cls, bstar=bstar)
if len(sys.argv) > 1:
    import json; json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
