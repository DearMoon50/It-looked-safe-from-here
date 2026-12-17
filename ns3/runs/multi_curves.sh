#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# 3 UEs per slice (LOS), same slice totals as the 1-UE setting: A 3 x 1.333 Mbps, B 3 x 36.67 Mbps. Delay curves, 4 seeds.
D=$REPO/ns3/runs
M="--nA=3 --nB=3 --rateA=1.333 --rateB=36.67 --los=1 --qsrc=1"
bash $D/curve.sh mB B "42 43 44 45 46 47 48 50 52" "1 2 3 4" $M
bash $D/curve.sh mA A "3.0 3.25 3.5 3.75 4.0 4.25 4.5 5.0" "1 2 3 4" $M
