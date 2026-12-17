#!/bin/bash
: "${REPO:?set REPO to the path of this repository}"
# Opens the rerun in its own window; progress is also written to ~/mu_rerun.txt. Run again to resume.
tr -d '\r' < $REPO/ns3/runs/sweep_mu_rerun.sh > ~/sweep_mu_rerun.sh
bash ~/sweep_mu_rerun.sh 10 2>&1 | tee ~/mu_rerun.txt
read -p "Finished. Press Enter to close."
