"""Phase 0: train a PPO baseline on the clean (unattacked) slicing env.

Usage: python agent/train_ppo.py [--timesteps N] [--seed S]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from env.slicing_env import SlicingEnv

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "ppo_slicing_baseline")
VECNORM_PATH = os.path.join(os.path.dirname(__file__), "vecnormalize.pkl")


def train(timesteps: int = 200_000, seed: int = 0, device: str = "cpu", n_envs: int = 1):
    env = make_vec_env(lambda: SlicingEnv(seed=seed), n_envs=n_envs, seed=seed)
    # Raw obs mixes latency (0-1000ms), backlog, and arrival-rate scales, which
    # stalls PPO's value function without normalization.
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Standard SB3 PPO defaults (TECHNICAL_SPEC.md section 6) — not domain-tuned.
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        n_steps=2048,
        batch_size=64,
        ent_coef=0.005,  # SB3's default (0.0) let this env's policy collapse to a bad
                          # near-uniform PRB split before finding the SLA-satisfying one
        seed=seed,
        device=device,
        verbose=1,
    )
    model.learn(total_timesteps=timesteps)
    model.save(CHECKPOINT_PATH)
    env.save(VECNORM_PATH)
    print(f"Saved checkpoint to {CHECKPOINT_PATH}.zip")
    print(f"Saved VecNormalize stats to {VECNORM_PATH}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-envs", type=int, default=1)
    args = parser.parse_args()
    train(timesteps=args.timesteps, seed=args.seed, device=args.device, n_envs=args.n_envs)
