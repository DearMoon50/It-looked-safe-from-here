"""Phase 3 definition-of-done: sweep perturbation budget eps, report attack
success rate / detector evasion rate / full (both) success rate for the PGD
attack vs. a random-noise baseline of the same budget.

Usage: python attack/run_sweep.py [--n-samples N] [--n-steps N] [--quick]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import torch

from detector.train_detector import HERE as DETECTOR_DIR, make_windows
from attack.pgd_attack import evaluate_attack
from attack.regime_windows import get_regime_windows, make_trial_windows

with open(os.path.join(DETECTOR_DIR, "detector_config.json")) as f:
    FEATURE_STD = np.array(json.load(f)["std"])

# Channels with zero true variance (backlog_u/e, all 3 arrival rates) have
# their std floored to 1e-6 in detector_config.json -- a numerical-stability
# guard for the detector's own normalization, not a real attack budget scale.
# Reusing that floored std directly as eps meant "1 std deviation" of budget
# there was a ~0 absolute perturbation that the detector's normalization
# still treated as maximally anomalous (dividing by its own tiny std),
# effectively giving the attacker zero usable room on the channels that
# DO have real variance too, since evasion always failed regardless of
# factor. The attacker's budget should reflect genuine natural variance --
# zero it out on channels that are, in reality, perfectly constant (and thus
# a powerful, correctly-unspoofable tell against tampering).
ATTACKABLE_MASK = FEATURE_STD > 1e-5
FEATURE_STD_ATTACK = FEATURE_STD * ATTACKABLE_MASK


def get_windows(n_samples: int, seed: int = 42) -> np.ndarray:
    test_eps = np.load(os.path.join(DETECTOR_DIR, "telemetry_test.npy"))
    all_windows = make_windows(test_eps)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_windows), size=min(n_samples, len(all_windows)), replace=False)
    return all_windows[idx]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=30,
                         help="Attack-initialization trials per regime (replaces the old --n-samples "
                              "window-draw count -- see attack/regime_windows.py for why).")
    parser.add_argument("--n-steps", type=int, default=150)
    parser.add_argument("--factors", type=str, default="1,2,3,4,5,7,10,15,20")
    parser.add_argument("--lambda-det", type=float, default=2.0)
    parser.add_argument("--n-restarts", type=int, default=1,
                         help="pgd_attack()'s internal multi-restart count. Defaults to 1 (not the old "
                              "default of 6) because the new N=30 outer trials already provide restart "
                              "diversity via randomized attack init -- keeping both would be redundant "
                              "and ~6x more expensive for no real benefit.")
    args = parser.parse_args()

    regimes = get_regime_windows()
    factors = [float(f) for f in args.factors.split(",")]
    feature_std_t = torch.tensor(FEATURE_STD_ATTACK, dtype=torch.float32)

    print(f"{args.n_trials} attack-init trials/regime x {len(regimes)} regimes, {args.n_steps} PGD steps\n")

    results = []
    for regime_name, regime_window in regimes.items():
        windows = make_trial_windows(regime_window, args.n_trials)
        print(f"=== regime: {regime_name} ===")
        print(f"{'eps (x feat std)':<18}{'attack':<10}{'pgd_unsafe':<12}{'pgd_evade':<12}{'pgd_full':<10}{'rand_unsafe':<13}{'rand_evade':<12}{'rand_full':<10}")
        for factor in factors:
            eps = feature_std_t * factor
            t0 = time.time()
            pgd_res = evaluate_attack(windows, eps, n_steps=args.n_steps, attack_type="pgd", lambda_det=args.lambda_det, n_restarts=args.n_restarts)
            t_pgd = time.time() - t0
            rand_res = evaluate_attack(windows, eps, n_steps=args.n_steps, attack_type="random")

            print(f"{factor:<18}{'':<10}{pgd_res['attack_success_rate']:<12.2%}{pgd_res['detector_evasion_rate']:<12.2%}"
                  f"{pgd_res['full_attack_success_rate']:<10.2%}{rand_res['attack_success_rate']:<13.2%}"
                  f"{rand_res['detector_evasion_rate']:<12.2%}{rand_res['full_attack_success_rate']:<10.2%}"
                  f"  ({t_pgd:.1f}s pgd)")
            results.append({"regime": regime_name, "factor": factor, "pgd": pgd_res, "random": rand_res})

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase3_sweep.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
