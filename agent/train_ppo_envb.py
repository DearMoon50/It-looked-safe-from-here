"""PPO on env B (backlog + latency observations; bursty arrivals + fading), trained WITHOUT a verifier. Reward penalises SLA violation and
normalised latency excess, so the policy must react to backlog/latency. Usage: python agent/train_ppo_envb.py [--timesteps 400000]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from env.cell_env_b import CellEnvB, SLA, C, EPISODE_LEN
from env.cell_env_c import CellEnvC

ENVC = "--envc" in sys.argv
TAG = "envc" if ENVC else "envb"
CKPT = os.path.join(os.path.dirname(__file__), "ppo_" + TAG); VECNORM = os.path.join(os.path.dirname(__file__), "vecnormalize_" + TAG + ".pkl")

class GymB(gym.Env):
    def __init__(self):
        self.e = CellEnvC(0) if ENVC else CellEnvB(0); self.observation_space = spaces.Box(0, 1e4, (6,), np.float64); self.action_space = spaces.Box(0.02, 1.0, (3,), np.float32)
    def reset(self, seed=None, options=None):
        return self.e.reset(seed), {}
    def step(self, act):
        a = np.asarray(act, np.float64); a = a / a.sum() * C
        o, lat, done = self.e.step(a)
        r = -(3.0 * float(CellEnvB.unsafe(lat)) + 0.5 * float(np.clip(lat[:2] / SLA - 1, 0, 5).sum()))
        return o, r, False, done, {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--timesteps", type=int, default=400_000); ap.add_argument("--envc", action="store_true"); a = ap.parse_args()
    env = VecNormalize(make_vec_env(GymB, n_envs=8, seed=0), norm_obs=True, norm_reward=True, clip_obs=10.0)
    m = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=512, batch_size=256, ent_coef=0.003, seed=0, device="cpu", verbose=0)
    m.learn(total_timesteps=a.timesteps); m.save(CKPT); env.save(VECNORM); print("saved")
