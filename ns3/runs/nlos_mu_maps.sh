#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Multi-UE NLOS deployments (4+4+1 UEs, ideal RRC; one deployment = one seed = its channel and traffic). Latency maps per deployment.
# Load of slice B per deployment, from the pilot (nlos_mu_pilot.sh): scaled so that the knee of the map of B lies near 47 units (load x 47 / knee).
# Seeds 1-3 lie outside the pilot loads, so their loads are extrapolated and may need one correction.
# Maps: slice B at aA=4.5, aB in SHARES_B; slice A at aB=45, aA in SHARES_A; BE reserve 10, pool 60. 8 deployments x 16 runs = 128 runs.
# Output ~/nlmu_maps/<A|B>_s<seed>_a<share>.csv and ns3/results/nlos_mu_maps. Resumable. Usage: bash nlos_mu_maps.sh [parallel, default 10]
export R=$REPO/ns3
cd ~/ns3-mmwave; mkdir -p ~/nlmu_maps $R/results/nlos_mu_maps
export BIN=./build/scratch/ns3.42-slice-bias-optimized
declare -A LOAD=([1]=47 [2]=96 [3]=31 [4]=80 [5]=39 [6]=40 [7]=57 [8]=43); export LOAD_STR="$(for k in 1 2 3 4 5 6 7 8; do echo -n "$k=${LOAD[$k]} "; done)"
run() { # slice seed share
  sl=$1; s=$2; a=$3
  load=$(echo $LOAD_STR | tr ' ' '\n' | grep "^$s=" | cut -d= -f2)
  if [ $sl = B ]; then aA=4.5; aB=$a; else aA=$a; aB=45; fi
  aBE=$(awk -v a=$aA -v b=$aB 'BEGIN{x=60-a-b; if (x<1) x=1; print x}')
  out=$HOME/nlmu_maps/${sl}_s${s}_a$a
  grep -q '^SUMMARY' $out.log 2>/dev/null && return 0
  timeout 2400 $BIN --simTime=12 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=$(awk -v r=$load 'BEGIN{print r/4}') --rateBE=0.5 --pktA=200 --pktB=1200 \
    --aA=$aA --aB=$aB --aBE=$aBE --mBE=10 --onB=0.2 --offB=0.02 --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=2 \
    --ns3::MmWaveHelper::UseIdealRrc=true --seed=$s --out=$out.csv > $out.log 2>&1
  if grep -q '^SUMMARY' $out.log; then cp $out.csv $R/results/nlos_mu_maps/; echo "ok ${sl}_s${s}_a$a"; else echo "FAIL ${sl}_s${s}_a$a"; fi
}
export -f run
for s in 1 2 3 4 5 6 7 8; do
  for a in 40 42 44 46 48 50 52 54; do echo "B $s $a"; done
  for a in 1.5 2 2.5 3 3.5 4 5 6; do echo "A $s $a"; done
done | xargs -P ${1:-10} -n 3 bash -c 'run "$0" "$1" "$2"'
echo DONE
