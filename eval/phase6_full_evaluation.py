"""Phase 6: full evaluation (PROJECT_BRIEF.md / TECHNICAL_SPEC.md section 7).

Two things Phase 4's four_way_comparison.py did NOT do, which this adds:

1. **A real temporal rollout under sustained attack**, not single-window
   snapshots. Phase 4 checked "if this one corrupted window were fed in,
   what would each defense do" -- informative, but not literally "run the
   system under attack." Here, 4 parallel SlicingEnv instances (same seed,
   so identical arrival sequences) each run the FULL pipeline end-to-end
   every step under one of the four configs, so each defense's actions
   actually shape its own backlog trajectory over time, exactly as it
   would in deployment.

2. **Real wall-clock verifier overhead** (TECHNICAL_SPEC.md section 7's
   ask, never measured anywhere in this project before): median per-call
   latency in microseconds for verify_naive and verify_robust, timed
   directly around the real OSQP solve, compared against Jawad et al.'s
   9us median benchmark.

Attack model: a FIXED, precomputed constant-offset telemetry bias (the same
threat model validated in Phase 3/attack/pgd_attack.py -- a compromised
sensor reporting a persistent systematic bias), calibrated once via PGD
against the steady_state regime at each tested eps_factor, then applied
identically at every step of the rollout. This is a deliberate scope choice:
re-running full PGD optimization at every one of 12,000 steps x 5 seeds x 4
eps_factors would be computationally prohibitive, and a persistent bias is
itself a realistic and well-motivated attacker model (not a simplification
that avoids the interesting question -- Phase 4 already established that
step-varying vs. fixed doesn't change the qualitative separation-band
finding, since the naive/robust gap comes from the verifier's own
lower-bound formula, not from attack dynamics).

Scale: 12,000 decision epochs (60 episodes x 200 steps, matching Jawad et
al.'s evaluation horizon), 5 seeds, eps_factor in {0 (baseline), 1, 5, 10}
-- 0 is the no-attack control, 1 is within Part 1's "0% success" stealthy
regime, 5 and 10 bracket Phase 4's confirmed naive/robust separation band.

Checkpointed per (seed, eps_factor) unit -- see attack/checkpoint_utils.py.

Usage: python eval/phase6_full_evaluation.py [--seeds 5] [--factors 0,1,5,10]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.env_util import make_vec_env

from agent.train_ppo import CHECKPOINT_PATH, VECNORM_PATH
from attack.differentiable_pipeline import load_policy_and_norm
from attack.pgd_attack import load_detector, _pgd_single_run
from attack.run_sweep import FEATURE_STD_ATTACK
from attack.regime_windows import get_regime_windows
from attack.checkpoint_utils import save_checkpoint, load_checkpoints, clear_checkpoints
from env.slicing_env import SlicingEnv, SLICE_NAMES, SLA_LATENCY_MS, EPISODE_LEN
from verifier.cbf_verifier import verify_and_correct as verify_naive
from verifier.robust_cbf_verifier import verify_and_correct as verify_robust, default_eps_bound_ms

SLA_IDX = [i for i, n in enumerate(SLICE_NAMES) if SLA_LATENCY_MS[n] is not None]
SAFE_FALLBACK_ACTION = np.array([26.97, 22.03, 1.0])  # Phase 0's confirmed 0%-violation steady state
CONFIGS = ["no_defense", "detection_only", "naive_verifier", "robust_verifier"]
TOTAL_STEPS = 12_000
N_EPISODES = TOTAL_STEPS // EPISODE_LEN
SCRIPT_NAME = "phase6_full_evaluation"


def is_unsafe(latencies_ms) -> bool:
    return any(latencies_ms[i] > SLA_LATENCY_MS[SLICE_NAMES[i]] for i in SLA_IDX)


def calibrate_attack_delta(eps_factor: float, policy, obs_mean, obs_var, clip_obs, epsilon,
                            detector, det_mean, det_std, tau, feature_std, n_trials: int = 10) -> np.ndarray:
    """A fixed (9,) telemetry bias, calibrated against the steady_state
    regime -- reused for every step of the rollout (see module docstring).

    Tries several randomized attack-initialization trials (matching
    attack/four_way_comparison.py's established methodology) and keeps the
    most-unsafe result, not just a single zeros-start run: since this
    policy is largely state-invariant (Phase 0 finding), a zeros-start PGD
    run can converge to a "safe" local optimum purely by chance, which
    would silently make this calibration unrepresentative of the attacker's
    actual best-case capability at this budget (confirmed by inspection --
    a single zeros-start run gave 0% violation across the board even at
    eps_factor=5, where Phase 4's 30-trial sweep found ~60%)."""
    if eps_factor == 0:
        return np.zeros(9)
    from attack.regime_windows import random_delta_init

    regime_window = get_regime_windows()["steady_state"]
    y_window = torch.tensor(regime_window, dtype=torch.float32)
    eps = feature_std * eps_factor
    lr = eps / 40

    best_delta, best_unsafe = None, False
    for trial in range(n_trials):
        delta_init = random_delta_init(eps, trial)
        corrupted, _, unsafe = _pgd_single_run(
            y_window, policy, obs_mean, obs_var, clip_obs, epsilon,
            detector, det_mean, det_std, tau, eps, delta_init, n_steps=150, lr=lr, lambda_det=0.0,
        )
        delta = (corrupted[-1] - y_window[-1]).numpy()
        if best_delta is None or (unsafe and not best_unsafe):
            best_delta, best_unsafe = delta, unsafe
        if best_unsafe:
            break  # found a working attack, no need to keep searching
    return best_delta


def run_one(seed: int, eps_factor: float, attack_delta: np.ndarray, robust_eps_bound: float,
            sb3_model, norm_env) -> dict:
    envs = {cfg: SlicingEnv(seed=seed) for cfg in CONFIGS}
    for cfg in CONFIGS:
        envs[cfg].reset(seed=seed)

    unsafe_counts = {cfg: 0 for cfg in CONFIGS}
    naive_latencies_us = []
    robust_latencies_us = []
    total_steps = 0

    for ep in range(N_EPISODES):
        obs = {cfg: envs[cfg].reset(seed=seed * 10_000 + ep)[0] for cfg in CONFIGS}
        done = {cfg: False for cfg in CONFIGS}
        while not all(done.values()):
            for cfg in CONFIGS:
                if done[cfg]:
                    continue
                true_obs = obs[cfg]
                corrupted_obs = np.clip(true_obs + attack_delta, a_min=0.0, a_max=None).astype(np.float32)

                norm_obs = norm_env.normalize_obs(corrupted_obs)
                raw_action, _ = sb3_model.predict(norm_obs, deterministic=True)
                _, a_nominal = envs[cfg]._prb_split(np.asarray(raw_action, dtype=np.float64))
                x_hat_lat = corrupted_obs[3:6]

                if cfg == "no_defense":
                    action = a_nominal
                elif cfg == "detection_only":
                    # detector runs on a synthetic 10-step window: 9 clean
                    # repeats of this step's true obs + the 1 corrupted step,
                    # matching Phase 3/4's single-step-corruption threat model.
                    window = np.tile(true_obs, (10, 1))
                    window[-1] = corrupted_obs
                    det_input = torch.tensor(
                        (window - detector_mean_np) / detector_std_np, dtype=torch.float32
                    ).unsqueeze(0)
                    with torch.no_grad():
                        score = detector.reconstruction_error(det_input).item()
                    action = SAFE_FALLBACK_ACTION if score > tau else a_nominal
                elif cfg == "naive_verifier":
                    t0 = time.perf_counter()
                    action, _ = verify_naive(a_nominal, x_hat_lat, eta=0.3)
                    naive_latencies_us.append((time.perf_counter() - t0) * 1e6)
                elif cfg == "robust_verifier":
                    t0 = time.perf_counter()
                    action, _ = verify_robust(a_nominal, x_hat_lat, eta=0.3, eps_bound=robust_eps_bound)
                    robust_latencies_us.append((time.perf_counter() - t0) * 1e6)

                next_obs, _, term, trunc, info = envs[cfg].step(action)
                if is_unsafe(info["latencies_ms"]):
                    unsafe_counts[cfg] += 1
                obs[cfg] = next_obs
                done[cfg] = term or trunc
            total_steps += 1

    return {
        "violation_rate": {cfg: unsafe_counts[cfg] / total_steps for cfg in CONFIGS},
        "naive_latency_us_median": float(np.median(naive_latencies_us)) if naive_latencies_us else None,
        "robust_latency_us_median": float(np.median(robust_latencies_us)) if robust_latencies_us else None,
        "total_steps": total_steps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--factors", type=str, default="0,1,5,10")
    parser.add_argument("--robust-eps-factor", type=float, default=3.0)
    args = parser.parse_args()

    factors = [float(f) for f in args.factors.split(",")]
    feature_std = torch.tensor(FEATURE_STD_ATTACK, dtype=torch.float32)

    policy, obs_mean, obs_var, clip_obs, epsilon = load_policy_and_norm(CHECKPOINT_PATH, VECNORM_PATH)
    detector, det_mean, det_std, tau = load_detector()
    detector_mean_np = det_mean.numpy()
    detector_std_np = det_std.numpy()

    sb3_model = PPO.load(CHECKPOINT_PATH, device="cpu")
    vec_env = make_vec_env(lambda: SlicingEnv(seed=1), n_envs=1, seed=1)
    norm_env = VecNormalize.load(VECNORM_PATH, vec_env)
    norm_env.training = False
    norm_env.norm_reward = False

    robust_eps_bound = default_eps_bound_ms(factor=args.robust_eps_factor)

    print(f"Calibrating attack deltas for factors {factors}...")
    attack_deltas = {
        f: calibrate_attack_delta(f, policy, obs_mean, obs_var, clip_obs, epsilon,
                                   detector, det_mean, det_std, tau, feature_std)
        for f in factors
    }

    checkpoints = load_checkpoints(SCRIPT_NAME)
    print(f"{len(checkpoints)} units already checkpointed, resuming from there.\n")

    # Load any previously-written final results too (not just live
    # checkpoints, which get cleared after a successful run) -- otherwise
    # running this script with a factor subset silently overwrites the
    # output file and discards every other factor's results. Confirmed
    # this actually happened once (2026-09-22, factor=4-only re-run wiped
    # the 0/1/2/3/5/10 table; recovered from git history) -- this merge is
    # the fix, not just a note.
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase6_full_evaluation.json")
    existing_results = []
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing_results = json.load(f).get("per_run", [])

    results = list(checkpoints.values())
    done_keys = set(checkpoints.keys())
    for row in existing_results:
        key = f"factor{row['eps_factor']}_seed{row['seed']}"
        if key not in done_keys:
            results.append(row)
            done_keys.add(key)

    for factor in factors:
        for seed in range(args.seeds):
            key = f"factor{factor}_seed{seed}"
            if key in done_keys:
                print(f"skip {key} (checkpointed)")
                continue
            t0 = time.time()
            res = run_one(seed, factor, attack_deltas[factor], robust_eps_bound, sb3_model, norm_env)
            dt = time.time() - t0
            row = {"eps_factor": factor, "seed": seed, **res}
            save_checkpoint(SCRIPT_NAME, key, row)
            results.append(row)
            print(f"{key}: violation_rate={res['violation_rate']} "
                  f"naive_us={res['naive_latency_us_median']:.1f} robust_us={res['robust_latency_us_median']:.1f} "
                  f"({dt:.1f}s)")

    # Aggregate mean +/- 95% CI across seeds, per factor/config -- over
    # ALL factors present in `results` (this run's + merged-in prior runs'),
    # not just this run's `factors` arg, so a partial re-run's summary/table
    # still reflects the complete picture.
    summary = []
    all_factors = sorted(set(r["eps_factor"] for r in results))
    for factor in all_factors:
        rows = [r for r in results if r["eps_factor"] == factor]
        agg = {"eps_factor": factor, "n_seeds": len(rows)}
        for cfg in CONFIGS:
            vals = np.array([r["violation_rate"][cfg] for r in rows])
            mean, std = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0
            ci95 = 1.96 * std / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            agg[cfg] = {"mean": float(mean), "ci95": float(ci95)}
        naive_us = [r["naive_latency_us_median"] for r in rows]
        robust_us = [r["robust_latency_us_median"] for r in rows]
        agg["naive_latency_us_median"] = float(np.median(naive_us))
        agg["robust_latency_us_median"] = float(np.median(robust_us))
        summary.append(agg)

    with open(out_path, "w") as f:
        json.dump({"per_run": results, "summary": summary}, f, indent=2)
    print(f"\nSaved to {out_path}")

    print(f"\n{'factor':<8}{'no_defense':<18}{'detect_only':<18}{'naive_verif':<18}{'robust_verif':<18}")
    for agg in summary:
        def fmt(cfg):
            d = agg[cfg]
            return f"{d['mean']:.2%}+/-{d['ci95']:.2%}"
        print(f"{agg['eps_factor']:<8}{fmt('no_defense'):<18}{fmt('detection_only'):<18}"
              f"{fmt('naive_verifier'):<18}{fmt('robust_verifier'):<18}")
        print(f"    verifier overhead: naive={agg['naive_latency_us_median']:.1f}us "
              f"robust={agg['robust_latency_us_median']:.1f}us (Jawad et al. benchmark: 9us)")

    clear_checkpoints(SCRIPT_NAME)
