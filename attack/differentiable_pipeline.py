"""A fully-differentiable reimplementation of (VecNormalize -> PPO policy ->
naive CBF verifier -> true-dynamics latency) for PGD gradient computation
(TECHNICAL_SPEC.md section 4).

Why reimplement instead of calling the real modules: the real verifier
(verifier/cbf_verifier.py) calls OSQP, which isn't differentiable through
autograd. The naive CBF-QP is provably a Euclidean projection of a_nominal
onto {a : a_i >= l_i, sum(a) = TOTAL_PRBS} (box lower bounds + a simplex
equality) -- a well-known closed-form projection (Duchi et al. 2008-style
simplex projection, shifted by the lower bounds), which we implement here
directly in torch so gradients flow through it exactly, not approximately.
Validated to match OSQP's output in `attack/validate_pipeline.py`.

The PPO policy forward pass mirrors what SB3's `predict(deterministic=True)`
does internally (mean of the Gaussian action distribution, no squashing),
using the trained policy's own weights -- not a retrained/approximate copy.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from env.slicing_env import (
    SLICE_NAMES,
    SLA_LATENCY_MS,
    SERVICE_RATE_PER_PRB,
    TOTAL_PRBS,
    MIN_PRBS_PER_SLICE,
)

SLA_IDX = [i for i, n in enumerate(SLICE_NAMES) if SLA_LATENCY_MS[n] is not None]
RATE = torch.tensor([SERVICE_RATE_PER_PRB[n] for n in SLICE_NAMES], dtype=torch.float32)
SLA = torch.tensor(
    [SLA_LATENCY_MS[n] if SLA_LATENCY_MS[n] is not None else float("inf") for n in SLICE_NAMES],
    dtype=torch.float32,
)


def load_policy_and_norm(checkpoint_path: str, vecnorm_path: str):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from stable_baselines3.common.env_util import make_vec_env
    from env.slicing_env import SlicingEnv

    model = PPO.load(checkpoint_path, device="cpu")
    vec_env = make_vec_env(lambda: SlicingEnv(seed=1), n_envs=1, seed=1)
    norm_env = VecNormalize.load(vecnorm_path, vec_env)
    obs_mean = torch.tensor(norm_env.obs_rms.mean, dtype=torch.float32)
    obs_var = torch.tensor(norm_env.obs_rms.var, dtype=torch.float32)
    clip_obs = norm_env.clip_obs
    epsilon = norm_env.epsilon
    return model.policy, obs_mean, obs_var, clip_obs, epsilon


def normalize_obs(obs: torch.Tensor, mean, var, clip_obs, epsilon) -> torch.Tensor:
    normed = (obs - mean) / torch.sqrt(var + epsilon)
    return torch.clamp(normed, -clip_obs, clip_obs)


def policy_forward(policy, normed_obs: torch.Tensor) -> torch.Tensor:
    """Mean action (deterministic), mirroring SB3's predict(deterministic=True)
    for a continuous DiagGaussian action distribution (no tanh squashing)."""
    features = policy.extract_features(normed_obs, policy.pi_features_extractor)
    latent_pi = policy.mlp_extractor.forward_actor(features)
    mean_actions = policy.action_net(latent_pi)
    return torch.clamp(mean_actions, 0.0, 20.0)  # matches action_space bounds


def torch_prb_split(raw_action: torch.Tensor) -> torch.Tensor:
    """Differentiable mirror of SlicingEnv._prb_split's continuous_prbs
    (including the capacity-conservation fix), for a single (3,) action."""
    action = torch.clamp(raw_action, min=0.0)
    total = action.sum()
    weights = torch.where(total > 0, action / torch.clamp(total, min=1e-8), torch.full_like(action, 1 / 3))
    raw = weights * TOTAL_PRBS
    continuous = torch.clamp(raw, min=MIN_PRBS_PER_SLICE)
    excess = continuous.sum() - TOTAL_PRBS
    if excess > 1e-6:
        above_floor = continuous > MIN_PRBS_PER_SLICE
        slack = torch.clamp(continuous - MIN_PRBS_PER_SLICE, min=0.0) * above_floor
        slack_sum = slack.sum()
        if slack_sum > 1e-6:
            continuous = continuous - excess * (slack / slack_sum)
    return continuous


def simplex_projection_with_floor(p: torch.Tensor, l: torch.Tensor, total: float) -> torch.Tensor:
    """Euclidean projection of p onto {a : a_i >= l_i, sum(a) = total}.
    Standard simplex projection (Duchi et al. 2008) applied to the shifted
    point (p - l) with target (total - sum(l)); exact closed form, no solver.
    """
    shifted_target = total - l.sum()
    if shifted_target < 0:
        # Infeasible lower bounds (mirrors cbf_verifier.py's fallback): scale
        # l down proportionally so the projection target is always feasible.
        l = l * (total / l.sum())
        shifted_target = total - l.sum()

    z = p - l
    z_sorted, _ = torch.sort(z, descending=True)
    cumsum = torch.cumsum(z_sorted, dim=0)
    n = z.shape[0]
    idx = torch.arange(1, n + 1, dtype=z.dtype)
    candidate = z_sorted - (cumsum - shifted_target) / idx
    rho_mask = candidate > 0
    if rho_mask.any():
        rho = int(rho_mask.nonzero().max().item()) + 1
    else:
        rho = 1
    theta = (cumsum[rho - 1] - shifted_target) / rho
    z_proj = torch.clamp(z - theta, min=0.0)
    return z_proj + l


def torch_verifier(a_nominal: torch.Tensor, x_hat_latency: torch.Tensor, eta: float) -> torch.Tensor:
    """Differentiable mirror of verifier/cbf_verifier.py's naive CBF-QP."""
    l = torch.full((len(SLICE_NAMES),), float(MIN_PRBS_PER_SLICE), dtype=torch.float32)
    for i in SLA_IDX:
        rhs = eta * SLA[i] + (1 - eta) * x_hat_latency[i]
        rhs = torch.clamp(rhs, min=1e-6)
        l = l.clone()
        l[i] = 1000.0 / (RATE[i] * rhs)
    return simplex_projection_with_floor(a_nominal, l, TOTAL_PRBS)


def true_latency_from_action(true_backlog: torch.Tensor, action_prbs: torch.Tensor) -> torch.Tensor:
    """Mirrors SlicingEnv.step's exact latency formula (post-serving backlog),
    given the TRUE backlog (not corrupted) -- this is the ground-truth safety
    outcome the attack is judged against."""
    capacity = action_prbs * RATE
    served = torch.minimum(true_backlog, capacity)
    leftover = true_backlog - served
    latency = 1000.0 * (leftover + 1.0) / torch.clamp(capacity, min=1e-6)
    return torch.clamp(latency, max=1000.0)
