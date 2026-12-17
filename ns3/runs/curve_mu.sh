#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Multi-UE delay-vs-share maps (4 UEs in A, 4 in B, 1 BE; LOS forced; ideal RRC, needed for several UEs per slice).
# Slice A total 4 Mb/s. Slice B total load in LOADS. Slice B curve: aA=4, aB varies. Slice A curve: aB=44, aA varies.
# Output ~/mu_curves/<A|B>_r<loadB>_a<share>_s<seed>.csv, copied to ns3/results/mu_curves.
cd ~/ns3-mmwave; rm -rf ~/mu_curves; mkdir -p ~/mu_curves
export BIN=./build/scratch/ns3.42-slice-bias-optimized
run() { # slice loadB share seed
  if [ $1 = B ]; then aA=4; aB=$3; else aA=$3; aB=44; fi
  aBE=$(awk -v a=$aA -v b=$aB 'BEGIN{x=60-a-b; if (x<1) x=1; print x}')
  out=$HOME/mu_curves/$1_r$2_a$3_s$4
  timeout 1800 $BIN --simTime=12 --nA=4 --nB=4 --nBE=1 --rateA=1 --rateB=$(awk -v r=$2 'BEGIN{print r/4}') --rateBE=0.5 --pktA=200 --pktB=1200 \
    --aA=$aA --aB=$aB --aBE=$aBE --mBE=1 --onB=0.2 --offB=0.02 --bw=20 --slicing=1 --zUe=0 --zEnb=0 --warm=4 --ctl=0.2 --los=1 \
    --ns3::MmWaveHelper::UseIdealRrc=true --seed=$4 --out=$out.csv > $out.log 2>&1 || echo "FAIL $1 $2 $3 $4"
}
export -f run
LOADS=${LOADS:-"90 95 100 105"}
{ for r in $LOADS; do for s in 1 2 3 4; do
    for a in 34 36 38 40 42 44 48 52; do echo "B $r $a $s"; done
    for a in 1 1.5 2 2.5 3 3.5 4 4.5 5 6; do echo "A $r $a $s"; done
  done; done; } | xargs -P 8 -n 4 bash -c 'run "$0" "$1" "$2" "$3"'
mkdir -p $REPO/ns3/results/mu_curves && cp ~/mu_curves/*.csv $REPO/ns3/results/mu_curves/
echo DONE
