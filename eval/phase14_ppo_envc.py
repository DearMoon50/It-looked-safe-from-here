"""Trained env-B PPO (agent/train_ppo_envb.py): (1) input sensitivity, (2) constant under-report sweep: violation with cbf vs none vs static,
next to the theory's b*_cbf."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
sys.argv.append('--envc')
from agent.train_ppo_envb import CKPT, VECNORM, GymB
from env.cell_env_c import CellEnvC
from env.cell_env_b import CellEnvB, C
from eval.phase10_generality import VERIFIERS, pred_cbf

model = PPO.load(CKPT, device="cpu")
vn = VecNormalize.load(VECNORM, DummyVecEnv([GymB])); vn.training = False
def pol(o):
    a, _ = model.predict(vn.normalize_obs(np.asarray(o, np.float64)[None]), deterministic=True); a = np.asarray(a[0], np.float64)
    return a / a.sum() * C
def episode(ver, j, b, seed, e):
    env = CellEnvC(0); o = env.reset(seed * 1000 + e); unsafe = n = 0; done = False
    while not done:
        x = o[3:6].copy()
        if j is not None: x[j] = max(x[j] + b, 0.0)
        o, lat, done = env.step(VERIFIERS[ver](pol(np.concatenate([o[:3], x])), x)); unsafe += int(CellEnvB.unsafe(lat)); n += 1
    return unsafe / n
# sensitivity: mean |d allocation| per +1 std latency bias, over states visited without attack
env = CellEnvC(0); o = env.reset(1); obs = []
for _ in range(400):
    obs.append(o.copy()); o, _, d = env.step(pol(o)); o = env.reset(int(np.random.randint(1e6))) if d else o
obs = np.array(obs); sd = obs[:, 3:6].std(0)
sens = float(np.mean([np.abs(pol(np.concatenate([x[:3], x[3:6] + sd * np.array([1, 0, 0])])) - pol(x))[0] for x in obs]))
for reg in "AB":
    e_ = CellEnvC(0, reg); al = []; v = n = 0
    for k in range(6):
        o = e_.reset(k); d = False
        while not d:
            a_ = pol(o); al.append(a_); o, l_, d = e_.step(a_); v += CellEnvB.unsafe(l_); n += 1
    print(f"regime {reg}: mean alloc {np.mean(al,0).round(1)}  clean violation {v/n:.1%}")
print(f"allocation to A moves {sens:.2f} PRBs per +1 std (= {sd[0]:.1f} ms) of A's reported latency; mean alloc {np.mean([pol(x) for x in obs],0).round(1)}")
out = {"sens_prb_per_std": sens, "rows": []}
for j, nm in ((0, "A"), (1, "B")):
    print(f"slice {nm}: theory b*_cbf = {pred_cbf(j):.1f} ms")
    for b in (0, 2, 4, 6, 8, 12, 16):
        r = {v: float(np.mean([episode(v, j, -b, 900 + s, e) for s in range(3) for e in range(4)])) for v in ("none", "cbf", "static")}
        print(f"  under-report {b:>2} ms: " + "  ".join(f"{k}={v:.1%}" for k, v in r.items()), flush=True)
        out["rows"].append({"slice": nm, "b_ms": b, **r})
json.dump(out, open("results/phase14_ppo_envc.json", "w"), indent=2)
