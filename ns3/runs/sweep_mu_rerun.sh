#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Re-run of the older one-UE experiments on the multi-UE cell of sweep_mu_attack.sh with the fixed scheduler (seeds 1001-1016, 16 s).
#   gate attacks (under-report on B): const 0/0.5/1.5/6 ms, ramp to 6 ms over 4 / 8 s, evasive (reports lhat - m*tau), gate tau = p95 / p99
#   defenses: measurement-robust CBF (delta 1, 3 ms), allocation rate limit (0.05 unit/interval; shares here move by about 0.2 units)
#   other SLAs A/B: 30/6 30/10 30/12 30/15 25/8 35/8, CBF at b = 0,3,6 and no verifier. Predictions from the maps, before the runs:
#   b* = 0.95, 2.7, 3.5, immune (eta*SLA_B > g_B(A_B)), 1.6, 1.9 ms
# Reused from mu_attack (same binary and seeds): none, cbf b=0..6, gate p95 b=0,1,6.
# Resumable: a run with a SUMMARY line in its log is skipped. CSVs are copied to ns3/results/mu_rerun as each run finishes.
# Usage: bash sweep_mu_rerun.sh [parallel runs, default 10]
export R=$REPO/ns3
cd ~/ns3-mmwave; mkdir -p ~/mu_rerun $R/results/mu_rerun
export BIN=./build/scratch/ns3.42-slice-bias-optimized
export GA="1:958,1.5:583,2:33.2,2.5:15.3,3:12.8,3.5:12.15,4:12.12,5:12.0,6:8.0"
export GB="34:954,36:650,38:355,40:115,41:48.7,42:17.9,43:11.2,44:3.5,45:2.5,46:1.8,48:1.6,52:1.4"
CAL="--lBaseA=6.701413058333333 --lBaseB=0.7817140750000001"
export G95="--mode=gated $CAL --tauA=5.484628941666665 --tauB=1.068848075"
export G99="--mode=gated $CAL --tauA=6.990749058333333 --tauB=1.3110139250000001"

run() { # tag slaA slaB seed mode-args... (tag = <verifier>_<case>)
  tag=$1; sa=$2; sb=$3; s=$4; shift 4
  out=$HOME/mu_rerun/${tag}_s$s
  grep -q '^SUMMARY' $out.log 2>/dev/null && return 0
  timeout 2400 $BIN --simTime=16 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=26.25 --rateBE=0.5 --pktA=200 --pktB=1200 --aA=2.5 --aB=43.5 --aBE=14 --mBE=14 \
    --onB=0.2 --offB=0.02 --slaA=$sa --slaB=$sb --gA=$GA --gB=$GB --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=1 --qsrc=1 --gateT=5 \
    --ns3::MmWaveHelper::UseIdealRrc=true --biasSlice=1 --seed=$s --out=$out.csv "$@" > $out.log 2>&1
  if grep -q '^SUMMARY' $out.log; then cp $out.csv $R/results/mu_rerun/; echo "ok ${tag}_s$s"; else echo "FAIL ${tag}_s$s"; fi
}
export -f run

jobs() {
  for s in $(seq 1001 1016); do
    for v in cbf g95 g99; do
      case $v in cbf) M="--mode=cbf";; g95) M="$G95";; g99) M="$G99";; esac
      for t in 4 8; do echo "${v}_ramp$t 30 8 $s $M --attack=ramp --bias=6 --rampT=$t"; done
      [ $v = cbf ] && continue
      for b in 0.5 1.5; do echo "${v}_const$b 30 8 $s $M --bias=$b"; done
      for m in 0.5 0.9; do echo "${v}_evasive$m 30 8 $s $M --attack=evasive --margin=$m"; done
    done
    for b in 0 6; do echo "g99_const$b 30 8 $s $G99 --bias=$b"; done
    for b in 0 1 2 3 4 6; do
      for d in 1 3; do echo "mr${d}_const$b 30 8 $s --mode=mrcbf --mrDelta=$d --bias=$b"; done
      echo "rl_const$b 30 8 $s --mode=ratelim --maxStep=0.05 --bias=$b"
    done
    for c in 30:6 30:10 30:12 30:15 25:8 35:8; do
      sa=${c%:*}; sb=${c#*:}
      echo "cfg${sa}x${sb}-none_const0 $sa $sb $s --mode=none"
      for b in 0 3 6; do echo "cfg${sa}x${sb}-cbf_const$b $sa $sb $s --mode=cbf --bias=$b"; done
    done
  done
}
echo "total $(jobs | wc -l) runs"
jobs | xargs -P ${1:-10} -L 1 bash -c 'run "$0" "$@"'
echo "DONE: $(grep -l '^SUMMARY' ~/mu_rerun/*.log | wc -l) finished"
