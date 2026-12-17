#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Tenant traffic-shaping attack: tenant B keeps its mean rate but changes the on/off pattern of its traffic, and also under-reports.
# The verifier map and the gate calibration stay those of the normal pattern (mean on/off 200/20 ms), as they would in a deployment.
# Same cell as sweep_mu_attack.sh, seeds 1001-1016. The normal pattern is reused from mu_attack / mu_rerun.
# Patterns (mean on/off, ms): 200/200, 50/50, 1000/100, 100/200. Settings: none; cbf b=0,6; gate p95 b=0,6; gate-aware evasive 0.9.
# 4 x 6 x 16 = 384 runs. Resumable. Usage: bash sweep_shaping.sh [parallel runs, default 10]
export R=$REPO/ns3
cd ~/ns3-mmwave; mkdir -p ~/mu_shaping $R/results/mu_shaping
export BIN=./build/scratch/ns3.42-slice-bias-optimized
export GA="1:958,1.5:583,2:33.2,2.5:15.3,3:12.8,3.5:12.15,4:12.12,5:12.0,6:8.0"
export GB="34:954,36:650,38:355,40:115,41:48.7,42:17.9,43:11.2,44:3.5,45:2.5,46:1.8,48:1.6,52:1.4"
export G="--mode=gated --lBaseA=6.701413058333333 --lBaseB=0.7817140750000001 --tauA=5.484628941666665 --tauB=1.068848075"
run() { # tag onB offB seed mode-args...
  tag=$1; on=$2; off=$3; s=$4; shift 4
  out=$HOME/mu_shaping/${tag}_s$s
  grep -q '^SUMMARY' $out.log 2>/dev/null && return 0
  timeout 2400 $BIN --simTime=16 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=26.25 --rateBE=0.5 --pktA=200 --pktB=1200 --aA=2.5 --aB=43.5 --aBE=14 --mBE=14 \
    --onB=$on --offB=$off --slaA=30 --slaB=8 --gA=$GA --gB=$GB --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=1 --qsrc=1 --gateT=5 \
    --ns3::MmWaveHelper::UseIdealRrc=true --biasSlice=1 --seed=$s --out=$out.csv "$@" > $out.log 2>&1
  if grep -q '^SUMMARY' $out.log; then cp $out.csv $R/results/mu_shaping/; echo "ok ${tag}_s$s"; else echo "FAIL ${tag}_s$s"; fi
}
export -f run
jobs() {
  for s in $(seq 1001 1016); do
    for p in 0.2:0.2 0.05:0.05 1.0:0.1 0.1:0.2; do
      on=${p%:*}; off=${p#*:}; t=on${on}off${off}
      echo "$t-none $on $off $s --mode=none"
      for b in 0 6; do echo "$t-cbf_const$b $on $off $s --mode=cbf --bias=$b"; echo "$t-g95_const$b $on $off $s $G --bias=$b"; done
      echo "$t-g95_evasive0.9 $on $off $s $G --attack=evasive --margin=0.9"
    done
  done
}
echo "total $(jobs | wc -l) runs"
jobs | xargs -P ${1:-10} -L 1 bash -c 'run "$0" "$@"'
echo "DONE"
