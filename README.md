# Cross-slice effects of telemetry bias in runtime verification for O-RAN slicing

Code and data for the paper "It Looked Safe From Here: Cross-Slice Effects of Telemetry Bias in Runtime Verification for O-RAN Slicing".

## Layout

| Folder | Content |
|---|---|
| `env`, `verifier`, `agent`, `detector`, `attack` | Slicing simulators, CBF verifiers, PPO xApps, detector, attacks |
| `eval` | Analysis and experiment scripts |
| `results` | Saved outputs of `eval` |
| `ns3` | ns-3 scenario, scheduler patch, run scripts and per-run CSV files |
| `figures` | Figure scripts |

## Quick start

```
pip install -r requirements.txt
python eval/phase24_review_checks.py
python figures/make_figs.py
```

Run all commands from the repository root.

## ns-3

1. Clone `nyuwireless-unipd/ns3-mmwave` at the commit in `ns3/UPSTREAM_COMMIT.txt`.
2. Apply `ns3/mmwave_slicing.patch` with `git apply`.
3. Copy `ns3/slice-bias.cc` to `scratch/` and configure with `./ns3 configure -d optimized --enable-examples`.
4. The scripts in `ns3/runs` record how the runs were launched (WSL2, Ubuntu 22.04). Set `REPO` to this repository. They assume the clone is at `~/ns3-mmwave`.

The verifier runs inside the simulator. There is no RIC or E2 integration. The gate reads queue occupancy from the base station scheduler and delivered bytes from UE-side PDCP receptions, and treats both as trusted.

`slice-bias.cc` includes a clamp of the latency target at the floor of the delay map. It was added after the line-of-sight runs, where it does not trigger (seven runs were repeated and match byte for byte).

## Where the results come from

SLA violation is the share of 200 ms control intervals whose mean delay exceeds the SLA. Line-of-sight runs drop the first 4 s. NLOS runs are evaluated from 24 s.

| Result | Data in `ns3/results` | Seeds | Script |
|---|---|---|---|
| Delay maps | `mu_curves` | 1-4 | `ns3/runs/summarize_mu_curves.py` |
| Underreport table and figure | `mu_attack` | 1001-1030 | `ns3/runs/summarize_mu_attack.py` |
| Overreport table | `mu_unsafe` | 1001-1030 | `ns3/runs/summarize_mu_attack.py ns3/results/mu_unsafe` |
| Paired changes, attack region, gate error | `mu_attack`, `mu_unsafe`, `mu_rerun`, `mu_curves` | 1001-1030 | `eval/phase24_review_checks.py` |
| SLA pairs, gate attacks, other defenses | `mu_rerun` | 1001-1030 | `ns3/runs/summarize_mu_rerun.py`, `summarize_gate_attacks.py` |
| Traffic shaping | `mu_shaping` | 16 per setting | `ns3/runs/summarize_mu_shaping.py` |
| NLOS cases | `nlos_mu`, `nlos_mu_maps` | deployments 1-8 | `ns3/runs/summarize_nlos_mu.py`, `summarize_nlos_mu_maps.py` |

Simulator results come from `eval/phase10*` to `phase23*`, with outputs under the same names in `results`.

## Trace replay

`eval/phase18_trace_replay.py` needs the public ColO-RAN dataset, which is not included. Set `COLORAN_DIR` to the folder with the per-slice metric files.
