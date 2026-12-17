#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Extends every multi-UE experiment from 16 to 30 seeds (1017-1030): same binary, cell, calibration and settings as
# sweep_mu_attack.sh, sweep_mu_unsafe.sh and sweep_mu_rerun.sh. 93 runs per seed, 1302 runs. Jobs are ordered by seed.
# Resumable: a run with a SUMMARY line in its log is skipped. CSVs are copied to ns3/results/<campaign> as each run finishes.
# Usage: bash sweep_seeds30.sh [parallel runs, default 10]
export R=$REPO/ns3
cd ~/ns3-mmwave; mkdir -p ~/seeds30/{mu_attack,mu_unsafe,mu_rerun}
export BIN=./build/scratch/ns3.42-slice-bias-optimized
export GA="1:958,1.5:583,2:33.2,2.5:15.3,3:12.8,3.5:12.15,4:12.12,5:12.0,6:8.0"
export GB="34:954,36:650,38:355,40:115,41:48.7,42:17.9,43:11.2,44:3.5,45:2.5,46:1.8,48:1.6,52:1.4"
CAL="--lBaseA=6.701413058333333 --lBaseB=0.7817140750000001"
export G95="--mode=gated $CAL --tauA=5.484628941666665 --tauB=1.068848075"
export G99="--mode=gated $CAL --tauA=6.990749058333333 --tauB=1.3110139250000001"

run() { # campaign tag slaA slaB aA aB biasSlice seed mode-args...
  d=$1; tag=$2; sa=$3; sb=$4; aa=$5; ab=$6; bs=$7; s=$8; shift 8
  out=$HOME/seeds30/$d/${tag}_s$s
  grep -q '^SUMMARY' $out.log 2>/dev/null && return 0
  timeout 2400 $BIN --simTime=16 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=26.25 --rateBE=0.5 --pktA=200 --pktB=1200 --aA=$aa --aB=$ab --aBE=14 --mBE=14 \
    --onB=0.2 --offB=0.02 --slaA=$sa --slaB=$sb --gA=$GA --gB=$GB --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=1 --qsrc=1 --gateT=5 \
    --ns3::MmWaveHelper::UseIdealRrc=true --biasSlice=$bs --seed=$s --out=$out.csv "$@" > $out.log 2>&1
  if grep -q '^SUMMARY' $out.log; then cp $out.csv $R/results/$d/; echo "ok $d/${tag}_s$s"; else echo "FAIL $d/${tag}_s$s"; fi
}
export -f run

jobs() {
  for s in $(seq 1017 1030); do
    # under-report on B, adequate proposal
    A="30 8 2.5 43.5 1 $s"
    echo "mu_attack none_b0 $A --mode=none"
    for b in 0 1 2 3 4 6; do
      echo "mu_attack cbf_b$b $A --mode=cbf --bias=$b"
      echo "mu_attack cap_b$b $A --mode=cap --capMargin=1 --bias=$b"
      echo "mu_attack gated_b$b $A $G95 --bias=$b"
    done
    # over-report on A, unsafe proposal
    U="30 8 1.5 44.5 0 $s"
    echo "mu_unsafe none_b0 $U --mode=none --bias=0"
    for b in 0 10 20 40 100; do
      n=$([ $b = 0 ] && echo 0 || echo -$b)
      echo "mu_unsafe cbf_b$b $U --mode=cbf --bias=$n"
      echo "mu_unsafe cap_b$b $U --mode=cap --capMargin=1 --bias=$n"
      echo "mu_unsafe gated_b$b $U $G95 --bias=$n"
    done
    # gate attacks, defenses, other SLAs
    for v in cbf g95 g99; do
      case $v in cbf) M="--mode=cbf";; g95) M="$G95";; g99) M="$G99";; esac
      for t in 4 8; do echo "mu_rerun ${v}_ramp$t $A $M --attack=ramp --bias=6 --rampT=$t"; done
      [ $v = cbf ] && continue
      for b in 0.5 1.5; do echo "mu_rerun ${v}_const$b $A $M --bias=$b"; done
      for m in 0.5 0.9; do echo "mu_rerun ${v}_evasive$m $A $M --attack=evasive --margin=$m"; done
    done
    for b in 0 6; do echo "mu_rerun g99_const$b $A $G99 --bias=$b"; done
    for b in 0 1 2 3 4 6; do
      for d in 1 3; do echo "mu_rerun mr${d}_const$b $A --mode=mrcbf --mrDelta=$d --bias=$b"; done
      echo "mu_rerun rl_const$b $A --mode=ratelim --maxStep=0.05 --bias=$b"
    done
    for c in 30:6 30:10 30:12 30:15 25:8 35:8; do
      sa=${c%:*}; sb=${c#*:}; C="$sa $sb 2.5 43.5 1 $s"
      echo "mu_rerun cfg${sa}x${sb}-none_const0 $C --mode=none"
      for b in 0 3 6; do echo "mu_rerun cfg${sa}x${sb}-cbf_const$b $C --mode=cbf --bias=$b"; done
    done
  done
}
# sanity: one old run repeated with the current binary must reproduce the saved CSV
chk=$HOME/seeds30/check
$BIN --simTime=16 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=26.25 --rateBE=0.5 --pktA=200 --pktB=1200 --aA=2.5 --aB=43.5 --aBE=14 --mBE=14 \
  --onB=0.2 --offB=0.02 --slaA=30 --slaB=8 --gA=$GA --gB=$GB --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=1 --qsrc=1 --gateT=5 \
  --ns3::MmWaveHelper::UseIdealRrc=true --bias=6 --biasSlice=1 --seed=1001 --mode=cbf --out=$chk.csv > $chk.log 2>&1
if cmp -s <(tr -d '\r' < $chk.csv) <(tr -d '\r' < $R/results/mu_attack/cbf_b6_s1001.csv); then echo "CHECK reproduces saved run"; else echo "CHECK MISMATCH"; exit 1; fi
echo "total $(jobs | wc -l) runs"
jobs | xargs -P ${1:-10} -L 1 bash -c 'run "$0" "$@"'
echo "DONE"
