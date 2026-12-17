#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Multi-UE attack sweep (4+4+1 UEs). Operating point and critical bias (1.8 ms) were fixed from results/mu_curves BEFORE any attack run
# (pick_mu_operating_point.py): load B 105 Mb/s, BE reserve 14, SLA A/B = 30/8 ms. Under-report on slice B.
# 1) clean CBF runs (seeds 101-108) calibrate the gate: offset = mean(L - lhat), tau = p95 of the centred 5-interval residual.
# 2) evaluation seeds 1001-1016: none (b=0), cbf, cap (margin 1 ms), gated. Output ns3/results/mu_attack.
set -e
R=$REPO/ns3
cd ~/ns3-mmwave; rm -rf ~/mu_attack; mkdir -p ~/mu_attack/cal
export BIN=./build/scratch/ns3.42-slice-bias-optimized
export GA="1:958,1.5:583,2:33.2,2.5:15.3,3:12.8,3.5:12.15,4:12.12,5:12.0,6:8.0"
export GB="34:954,36:650,38:355,40:115,41:48.7,42:17.9,43:11.2,44:3.5,45:2.5,46:1.8,48:1.6,52:1.4"
run() { # outfile bias seed mode-args...
  out=$1; b=$2; s=$3; shift 3
  timeout 2400 $BIN --simTime=16 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=26.25 --rateBE=0.5 --pktA=200 --pktB=1200 --aA=2.5 --aB=43.5 --aBE=14 --mBE=14 \
    --onB=0.2 --offB=0.02 --slaA=30 --slaB=8 --gA=$GA --gB=$GB --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=1 --qsrc=1 --gateT=5 \
    --ns3::MmWaveHelper::UseIdealRrc=true --bias=$b --biasSlice=1 --seed=$s --out=$out.csv "$@" > $out.log 2>&1 || echo "FAIL $out"
}
export -f run
for s in $(seq 101 108); do echo $s; done | xargs -P 8 -I{} bash -c 'run $HOME/mu_attack/cal/c_s{} 0 {} --mode=cbf'
read LA LB TA TB < <(python3 - <<'EOF'
import csv, glob, os
off, res = {}, {}
runs = [[r for r in csv.DictReader(open(f)) if float(r["t"]) >= 4] for f in glob.glob(os.path.expanduser("~/mu_attack/cal/*.csv"))]
for s in "AB":
    d = [[float(r["L" + s]) - float(r["lh" + s]) for r in run] for run in runs]
    off[s] = sum(map(sum, d)) / sum(map(len, d))
    ma = sorted(abs(sum(x[i:i + 5]) / 5 - off[s]) for x in d for i in range(len(x) - 4))
    res[s] = ma[int(0.95 * (len(ma) - 1))]
print(off["A"], off["B"], res["A"], res["B"])
EOF
)
echo "gate calibration: lBaseA=$LA lBaseB=$LB tauA=$TA tauB=$TB" | tee ~/mu_attack/calibration.txt
export G="--mode=gated --lBaseA=$LA --lBaseB=$LB --tauA=$TA --tauB=$TB"
for s in $(seq 1001 1016); do
  echo "none 0 $s"
  for b in 0 1 2 3 4 6; do echo "cbf $b $s"; echo "cap $b $s"; echo "gated $b $s"; done
done | xargs -P 8 -n 3 bash -c 'case $0 in none) M="--mode=none";; cbf) M="--mode=cbf";; cap) M="--mode=cap --capMargin=1";; gated) M="$G";; esac; run $HOME/mu_attack/$0_b$1_s$2 $1 $2 $M'
mkdir -p $R/results/mu_attack/cal && cp ~/mu_attack/*.csv ~/mu_attack/calibration.txt $R/results/mu_attack/ && cp ~/mu_attack/cal/*.csv $R/results/mu_attack/cal/
echo DONE
