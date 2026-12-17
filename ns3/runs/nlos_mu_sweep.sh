#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Multi-UE NLOS attack sweep, 8 deployments (seeds 1-8; one deployment = one seed = its channel and traffic). 4+4+1 UEs, ideal RRC, m = 10, eta = 0.3.
# Maps, SLA_B (1.2 x g_B(A_B)) and b* come from nlos_mu_maps.sh / summarize_nlos_mu_maps.py and were fixed BEFORE these runs (classification.json).
# Nominal proposal for all cells: aA=3, aB=47, BE=10. Load of slice B per deployment as in nlos_mu_maps.sh. Under-report on slice B.
# Runs last 64 s. The gate is calibrated on the first 24 s (t 4-24) of the clean CBF run of the same deployment (the channel is tied to the seed),
# and every result is evaluated on t >= 24 s only.
#   stage 1: bash nlos_mu_sweep.sh 1 [parallel]   none, cbf b=0,3,6
#   calibration: python3 calib_nlos_mu.py          -> ~/nlmu_sweep/gate.txt
#   stage 2: bash nlos_mu_sweep.sh 2 [parallel]   gated b=0,6 and gate-aware evasive 0.9
# Output ~/nlmu_sweep and ns3/results/nlos_mu. Resumable.
export R=$REPO/ns3
cd ~/ns3-mmwave; mkdir -p ~/nlmu_sweep $R/results/nlos_mu
export BIN=./build/scratch/ns3.42-slice-bias-optimized
declare -A LOAD=([1]=47 [2]=96 [3]=31 [4]=80 [5]=39 [6]=40 [7]=57 [8]=43); export LOAD_STR="$(for k in 1 2 3 4 5 6 7 8; do echo -n "$k=${LOAD[$k]} "; done)"
export J=$R/results/nlos_mu_maps/classification.json
run() { # tag seed bias mode-args...
  tag=$1; s=$2; b=$3; shift 3
  load=$(echo $LOAD_STR | tr ' ' '\n' | grep "^$s=" | cut -d= -f2)
  read GA GB SLAB < <(python3 -c "import json,sys; d=json.load(open('$J'))['$s']; print(d['GA'], d['GB'], d['sla_b'])")
  out=$HOME/nlmu_sweep/${tag}_s$s
  grep -q '^SUMMARY' $out.log 2>/dev/null && return 0
  timeout 3600 $BIN --simTime=64 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=$(awk -v r=$load 'BEGIN{print r/4}') --rateBE=0.5 --pktA=200 --pktB=1200 \
    --aA=3 --aB=47 --aBE=10 --mBE=10 --onB=0.2 --offB=0.02 --slaA=30 --slaB=$SLAB --gA=$GA --gB=$GB --bw=20 --slicing=1 --zUe=0 --zEnb=0 \
    --warm=4 --ctl=0.2 --los=2 --qsrc=1 --gateT=5 --ns3::MmWaveHelper::UseIdealRrc=true --biasSlice=1 --bias=$b --seed=$s --out=$out.csv "$@" > $out.log 2>&1
  if grep -q '^SUMMARY' $out.log; then cp $out.csv $R/results/nlos_mu/; echo "ok ${tag}_s$s"; else echo "FAIL ${tag}_s$s"; fi
}
export -f run
if [ "$1" = 1 ]; then
  for s in 1 2 3 4 5 6 7 8; do echo "cbf_b0 $s 0 --mode=cbf"; echo "none_b0 $s 0 --mode=none"; echo "cbf_b3 $s 3 --mode=cbf"; echo "cbf_b6 $s 6 --mode=cbf"; done
else
  for s in 1 2 3 4 5 6 7 8; do
    G=$(grep "^$s " ~/nlmu_sweep/gate.txt | cut -d" " -f2-)
    echo "gated_b0 $s 0 --mode=gated $G"; echo "gated_b6 $s 6 --mode=gated $G"; echo "evasive0.9 $s 0 --mode=gated $G --attack=evasive --margin=0.9"
  done
fi | xargs -P ${2:-10} -L 1 bash -c 'run "$0" "$@"'
echo DONE
