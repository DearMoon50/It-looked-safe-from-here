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

## Reproduction manifest

| Item | Value |
|---|---|
| Result data | commit `f938414e49852b68970ed97313781a10f10f6ae6` |
| Upstream ns-3 mmWave | commit in `ns3/UPSTREAM_COMMIT.txt` |
| Scheduler | `ns3/mmwave_slicing.patch`, one revision for every dataset in `ns3/results` |
| Scenario | `ns3/slice-bias.cc`. `nlos_mu` uses the version with the latency floor clamp. The other datasets were produced before the clamp, which does not trigger in line-of-sight runs |
| SLA metric | share of 200 ms control intervals whose mean delay exceeds the SLA |
| Warmup | line of sight runs drop the first 4 s. NLOS runs are evaluated from 24 s |
| Bootstrap for paired changes | 20000 resamples of the 30 per-seed differences, 95% percentile interval |

Results from earlier scheduler versions are historical and are not included.

| Paper item | Data in `ns3/results` | Seeds | Script |
|---|---|---|---|
| Delay maps figure | `mu_curves` | 1-4 | `ns3/runs/summarize_mu_curves.py` |
| Underreport table (IV) and figure | `mu_attack` | 1001-1030 | `ns3/runs/summarize_mu_attack.py` |
| Overreport table (V) | `mu_unsafe` | 1001-1030 | `ns3/runs/summarize_mu_attack.py ns3/results/mu_unsafe` |
| Paired changes, gate error | `mu_attack`, `mu_unsafe`, `mu_rerun` | 1001-1030 | `eval/phase24_review_checks.py` |
| SLA pairs table (VI), gate attacks, other defenses | `mu_rerun` | 1001-1030 | `ns3/runs/summarize_mu_rerun.py`, `summarize_gate_attacks.py` |
| Analytical grid table (VII) | `mu_curves` | 1-4 | `eval/phase24_review_checks.py` |
| Traffic shaping table (VIII) | `mu_shaping` | 16 per setting | `ns3/runs/summarize_mu_shaping.py` |
| Eight-case NLOS table (IX) | `nlos_mu`, `nlos_mu_maps` | deployments 1-8 | `ns3/runs/summarize_nlos_mu.py`, `summarize_nlos_mu_maps.py` |
| Simulator defenses table (X) | `results/phase21_baselines*.json` | six | `eval/phase21_baselines.py` |

Figures are built by `figures/make_figs.py` and `figures/fig_system.py`. The other simulator results come from `eval/phase10*` to `phase23*`, with outputs under the same names in `results`.

## Trace replay

`eval/phase18_trace_replay.py` needs the public ColO-RAN dataset, which is not included. Set `COLORAN_DIR` to the folder with the per-slice metric files.
