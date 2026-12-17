"""Gate calibration per NLOS deployment from the clean CBF run (bias 0) of the same deployment, window 4 <= t < 24 s only:
offset = mean(L - lhat), tau = 95th percentile of the centred 5-interval moving-average residual. Writes ~/nlmu_sweep/gate.txt and a copy in the repo."""
import csv, os, shutil

H = os.path.expanduser("~/nlmu_sweep")
lines = []
for s in range(1, 9):
    rows = [r for r in csv.DictReader(open(f"{H}/cbf_b0_s{s}.csv")) if 4 <= float(r["t"]) < 24]
    off, tau = {}, {}
    for sl in "AB":
        d = [float(r["L" + sl]) - float(r["lh" + sl]) for r in rows]
        off[sl] = sum(d) / len(d)
        ma = sorted(abs(sum(d[i:i + 5]) / 5 - off[sl]) for i in range(len(d) - 4))
        tau[sl] = ma[int(0.95 * (len(ma) - 1))]
    lines.append(f"{s} --lBaseA={off['A']} --lBaseB={off['B']} --tauA={tau['A']} --tauB={tau['B']}")
open(f"{H}/gate.txt", "w").write("\n".join(lines) + "\n")
os.makedirs(os.environ["REPO"] + "/ns3/results/nlos_mu", exist_ok=True)
shutil.copy(f"{H}/gate.txt", os.environ["REPO"] + "/ns3/results/nlos_mu/gate.txt")
print("\n".join(lines))
