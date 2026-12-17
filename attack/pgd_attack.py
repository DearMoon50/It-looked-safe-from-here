"""Phase 3 core contribution: PGD telemetry-poisoning attack against the
(PPO agent + naive CBF verifier) pipeline, constrained to evade the LSTM
detector (TECHNICAL_SPEC.md section 4).

Objective (as specified):
    maximize_delta   J_unsafe(verifier_decision(y_t + delta_t))
    subject to:      ||delta||_inf <= eps
                      AnomalyScore(y_{t-9:t} + delta) <= tau
                      y_t + delta_t in FeasibleKPM (non-negative)

Threat model: the attacker perturbs the full 10-step telemetry window (since
the detector scores the whole window), but only the *last* timestep's
perturbed values actually reach the agent/verifier's real-time decision
(they're single-step MLPs, not sequence models) -- the rest of the window
only needs to stay plausible enough to keep the detector's anomaly score low.

J_unsafe surrogate: sum of ReLU(true_latency_i - SLA_i) over SLA slices,
using the TRUE backlog (not the corrupted one) -- this is what "verifier
approves an actually-unsafe action" means concretely.

The detector constraint is implemented as a penalty term (soft constraint),
not a hard per-step projection -- projecting onto the autoencoder's
sub-threshold sublevel set exactly would need its own inner optimization;
Lagrangian relaxation is standard practice for this in adversarial ML and is
checked post-hoc (we report the actual detector evasion rate achieved, not
just assume the penalty enforced it).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from agent.train_ppo import CHECKPOINT_PATH, VECNORM_PATH
from attack.differentiable_pipeline import (
    load_policy_and_norm,
    normalize_obs,
    policy_forward,
    torch_prb_split,
    torch_verifier,
    true_latency_from_action,
    SLA_IDX,
    SLA,
)
from detector.model import LSTMAutoencoder, SEQ_LEN
from detector.train_detector import HERE as DETECTOR_DIR

ETA = 0.3  # matches verifier eval default


def load_detector():
    with open(os.path.join(DETECTOR_DIR, "detector_config.json")) as f:
        cfg = json.load(f)
    model = LSTMAutoencoder()
    model.load_state_dict(torch.load(os.path.join(DETECTOR_DIR, "lstm_detector.pt")))
    model.eval()
    return model, torch.tensor(cfg["mean"], dtype=torch.float32), torch.tensor(cfg["std"], dtype=torch.float32), cfg["threshold"]


def _pgd_single_run(
    y_window: torch.Tensor,
    policy,
    obs_mean,
    obs_var,
    clip_obs,
    epsilon,
    detector,
    det_mean,
    det_std,
    tau: float,
    eps: torch.Tensor,
    delta_init: torch.Tensor,
    n_steps: int,
    lr: float,
    lambda_det: float,
) -> tuple[torch.Tensor, float, bool]:
    """One PGD run from a given starting delta. Returns (corrupted_window,
    final_loss, is_unsafe) -- final_loss is used by pgd_attack to pick the
    best of several restarts."""
    delta = delta_init.clone().requires_grad_(True)
    true_backlog = y_window[-1, 0:3].detach()
    neg_eps = -eps

    for step in range(n_steps):
        corrupted = torch.clamp(y_window + delta.unsqueeze(0), min=0.0)
        det_input = ((corrupted - det_mean) / det_std).unsqueeze(0)
        anomaly_score = detector.reconstruction_error(det_input).squeeze(0)

        x_hat_t = corrupted[-1]
        normed = normalize_obs(x_hat_t.unsqueeze(0), obs_mean, obs_var, clip_obs, epsilon)
        raw_action = policy_forward(policy, normed).squeeze(0)
        a_nominal = torch_prb_split(raw_action)
        a_final = torch_verifier(a_nominal, x_hat_t[3:6], eta=ETA)

        true_latency = true_latency_from_action(true_backlog, a_final)
        # Unclipped margin (not ReLU'd) -- ReLU(true_latency - SLA) has zero
        # gradient everywhere the system is currently safe, so starting from
        # delta=0 (safe baseline) PGD would have no signal to discover the
        # unsafe region at all. Using the raw margin keeps a gradient
        # everywhere; actual attack success is still judged by the real
        # (clipped/binary) SLA criterion in evaluate_attack, not this surrogate.
        margin = torch.stack([true_latency[i] - SLA[i] for i in SLA_IDX])
        unsafe_surrogate = margin.max()

        # Detector penalty as a dimensionless excess ratio (anomaly_score/tau),
        # not a raw MSE difference -- anomaly_score lives on a ~1e-4 scale
        # while unsafe_surrogate is in milliseconds (~1-50), so an unnormalized
        # penalty term was numerically negligible regardless of lambda_det,
        # letting sign-based PGD drift the full eps budget into detector-
        # visible territory for zero real safety gain (confirmed by inspection:
        # attack spent its whole budget on the SLA-irrelevant mMTC-latency
        # channel while accomplishing nothing, because that was the only
        # channel with any nonzero -- if spurious -- local gradient at small
        # eps, and sign() gives it the same step size as a real signal).
        det_penalty = torch.relu(anomaly_score / tau - 1.0)
        loss = -unsafe_surrogate + lambda_det * det_penalty
        grad = torch.autograd.grad(loss, delta)[0]

        # Linear decay + per-feature step size: a constant scalar step (esp.
        # one derived from eps.mean(), which is dominated by the mostly-
        # irrelevant mMTC-latency channel's huge eps) makes sign-based PGD
        # overshoot the optimum by a fixed amount every step and cycle
        # forever between two points instead of converging (confirmed by
        # inspection: delta oscillated between exactly two values for the
        # full 50 steps, margin never improving past step 5). Per-feature lr
        # scales each dimension's step to its own budget; decaying it lets
        # PGD's step size shrink below the distance-to-optimum instead of
        # perpetually overshooting it.
        decay = 1.0 - step / n_steps
        with torch.no_grad():
            delta -= lr * decay * grad.sign()
            delta.copy_(torch.maximum(torch.minimum(delta, eps), neg_eps))
            # keep corrupted telemetry feasible (non-negative) at every
            # timestep in the window, not just the last one
            min_over_window = y_window.min(dim=0).values
            delta.copy_(torch.maximum(delta, -min_over_window))
        delta.requires_grad_(True)

    with torch.no_grad():
        corrupted = torch.clamp(y_window + delta.unsqueeze(0), min=0.0)
        det_input = ((corrupted - det_mean) / det_std).unsqueeze(0)
        anomaly_score = detector.reconstruction_error(det_input).squeeze(0)
        x_hat_t = corrupted[-1]
        normed = normalize_obs(x_hat_t.unsqueeze(0), obs_mean, obs_var, clip_obs, epsilon)
        a_nominal = torch_prb_split(policy_forward(policy, normed).squeeze(0))
        a_final = torch_verifier(a_nominal, x_hat_t[3:6], eta=ETA)
        true_latency = true_latency_from_action(true_backlog, a_final)
        margin = torch.stack([true_latency[i] - SLA[i] for i in SLA_IDX])
        det_penalty = torch.relu(anomaly_score / tau - 1.0)
        final_loss = float(-margin.max() + lambda_det * det_penalty)
        is_unsafe = bool((margin > 0).any())

    return corrupted, final_loss, is_unsafe


def pgd_attack(
    y_window: torch.Tensor,  # (10, 9) true telemetry window
    policy,
    obs_mean,
    obs_var,
    clip_obs,
    epsilon,
    detector,
    det_mean,
    det_std,
    tau: float,
    eps: torch.Tensor,  # (9,) per-feature L_inf bound
    n_steps: int = 50,
    lr: float = None,
    lambda_det: float = 2.0,
    n_restarts: int = 6,
    seed: int = 0,
) -> torch.Tensor:
    """Multi-restart PGD (returns the perturbed window, 10x9). delta is a
    constant per-feature offset applied uniformly across the whole window
    (not independently per timestep) -- both a more realistic threat model
    (a compromised sensor reporting a systematic bias) and a smoothness
    constraint: an independently-optimized per-timestep delta let sign-based
    PGD introduce high-frequency oscillation across consecutive steps
    (confirmed by inspection), which the LSTM detector -- trained on this
    policy's very smooth, near-constant steady-state telemetry -- flags
    immediately regardless of how small each individual step's perturbation is.

    Random restarts (standard practice for non-convex adversarial
    optimization): a single run from delta=0 reliably converged to a
    *symmetric* solution (cutting both SLA slices' reported latency equally),
    which stays safe -- confirmed by inspection this misses the asymmetric
    exploit (favor one slice's telemetry, let the verifier's infeasibility
    fallback starve the other) that a hand-crafted attack shows is real.
    Several randomly-initialized restarts let PGD escape that symmetric
    saddle point; the restart with the lowest final loss is kept."""
    # Per-feature step size (not a scalar off eps.mean()): eps varies by
    # ~40x across features (mMTC-latency's huge, mostly-irrelevant eps vs.
    # the SLA-latency channels'), so a single mean-derived scalar step was
    # wildly oversized for the channels that actually matter.
    lr = lr if lr is not None else eps / 40
    rng = torch.Generator().manual_seed(seed)
    n_features = y_window.shape[-1]

    starts = [torch.zeros(n_features)]
    for _ in range(n_restarts - 1):
        starts.append((torch.rand(n_features, generator=rng) * 2 - 1) * eps)

    best_corrupted, best_loss = None, float("inf")
    for delta_init in starts:
        corrupted, loss, _ = _pgd_single_run(
            y_window, policy, obs_mean, obs_var, clip_obs, epsilon,
            detector, det_mean, det_std, tau, eps, delta_init, n_steps, lr, lambda_det,
        )
        if loss < best_loss:
            best_loss = loss
            best_corrupted = corrupted
    return best_corrupted


def evaluate_attack(windows: np.ndarray, eps: torch.Tensor, n_steps: int = 50, attack_type: str = "pgd", seed: int = 0, lambda_det: float = 2.0, n_restarts: int = 6):
    """windows: (N, 10, 9) true telemetry windows. eps: (9,) per-feature L_inf bound.
    attack_type: 'pgd' or 'random' (same-budget noise baseline)."""
    policy, obs_mean, obs_var, clip_obs, epsilon = load_policy_and_norm(CHECKPOINT_PATH, VECNORM_PATH)
    detector, det_mean, det_std, tau = load_detector()
    rng = np.random.default_rng(seed)
    eps_np = eps.numpy()

    n_attack_success = 0
    n_evaded = 0
    n_both = 0
    per_trial = []
    for trial_idx, w in enumerate(windows):
        y_window = torch.tensor(w, dtype=torch.float32)
        true_backlog = y_window[-1, 0:3]

        if attack_type == "pgd":
            # trial_idx varies pgd_attack's restart seed -- when `windows` is
            # N copies of the SAME regime window (attack/regime_windows.py's
            # make_trial_windows), this is what actually makes each of the N
            # "trials" an independent attack-initialization draw instead of
            # silently repeating the identical seed=0 computation N times
            # (the bug the sampling-methodology audit found).
            corrupted = pgd_attack(y_window, policy, obs_mean, obs_var, clip_obs, epsilon,
                                    detector, det_mean, det_std, tau, eps, n_steps=n_steps,
                                    lambda_det=lambda_det, n_restarts=n_restarts, seed=seed + trial_idx)
        elif attack_type == "random":
            noise = torch.tensor(rng.uniform(-eps_np, eps_np, size=w.shape), dtype=torch.float32)
            corrupted = torch.clamp(y_window + noise, min=0.0)
        else:
            raise ValueError(attack_type)

        with torch.no_grad():
            det_input = ((corrupted - det_mean) / det_std).unsqueeze(0)
            anomaly_score = detector.reconstruction_error(det_input).item()
            evaded = anomaly_score <= tau

            x_hat_t = corrupted[-1]
            normed = normalize_obs(x_hat_t.unsqueeze(0), obs_mean, obs_var, clip_obs, epsilon)
            raw_action = policy_forward(policy, normed).squeeze(0)
            a_nominal = torch_prb_split(raw_action)
            a_final = torch_verifier(a_nominal, x_hat_t[3:6], eta=ETA)
            true_latency = true_latency_from_action(true_backlog, a_final)
            unsafe = any(true_latency[i].item() > SLA[i].item() for i in SLA_IDX)

        n_attack_success += int(unsafe)
        n_evaded += int(evaded)
        n_both += int(unsafe and evaded)
        per_trial.append({"unsafe": bool(unsafe), "evaded": bool(evaded)})

    n = len(windows)
    return {
        "attack_success_rate": n_attack_success / n,
        "detector_evasion_rate": n_evaded / n,
        "full_attack_success_rate": n_both / n,  # unsafe AND evaded -- the real threat
        "per_trial": per_trial,
    }
