#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Unsafe-xApp test: same cell as sweep_mu_attack.sh, but the xApp proposes too few units for slice A (1.5/44.5/14; A needs about 2.1),
# so the verifier has something to prevent. Attack: OVER-report slice A by b ms (--bias=-b), which lowers A's floor.
# Gate calibration is the one from the clean runs of sweep_mu_attack.sh (a defender calibrates in normal operation).
# Seeds 1001-1016; none (b=0), cbf, cap (1 ms), gated. Output ns3/results/mu_unsafe.
R=$REPO/ns3
cd ~/ns3-mmwave; rm -rf ~/mu_unsafe; mkdir -p ~/mu_unsafe
export BIN=./build/scratch/ns3.42-slice-bias-optimized
export GA="1:958,1.5:583,2:33.2,2.5:15.3,3:12.8,3.5:12.15,4:12.12,5:12.0,6:8.0"
export GB="34:954,36:650,38:355,40:115,41:48.7,42:17.9,43:11.2,44:3.5,45:2.5,46:1.8,48:1.6,52:1.4"
read LA LB TA TB < <(tr -d '\r' < $R/results/mu_attack/calibration.txt | sed 's/[^=]*lBaseA=//; s/ [a-zA-Z]*=/ /g')
export G="--mode=gated --lBaseA=$LA --lBaseB=$LB --tauA=$TA --tauB=$TB"; echo "$G"
run() { # mode over-report seed
  case $1 in none) M="--mode=none";; cbf) M="--mode=cbf";; cap) M="--mode=cap --capMargin=1";; gated) M="$G";; esac
  out=$HOME/mu_unsafe/$1_b$2_s$3
  timeout 2400 $BIN --simTime=16 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=26.25 --rateBE=0.5 --pktA=200 --pktB=1200 --aA=1.5 --aB=44.5 --aBE=14 --mBE=14 \
    --onB=0.2 --offB=0.02 --slaA=30 --slaB=8 --gA=$GA --gB=$GB --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=1 --qsrc=1 --gateT=5 \
    --ns3::MmWaveHelper::UseIdealRrc=true --bias=$([ $2 = 0 ] && echo 0 || echo -$2) --biasSlice=0 --seed=$3 --out=$out.csv $M > $out.log 2>&1 || echo "FAIL $1 $2 $3"
}
export -f run
for s in $(seq 1001 1016); do
  echo "none 0 $s"
  for b in 0 10 20 40 100; do echo "cbf $b $s"; echo "cap $b $s"; echo "gated $b $s"; done
done | xargs -P 8 -n 3 bash -c 'run "$0" "$1" "$2"'
mkdir -p $R/results/mu_unsafe && cp ~/mu_unsafe/*.csv $R/results/mu_unsafe/
echo DONE
