"""
Phase 0 slicing environment: a simplified reimplementation of the setup in
Raftopoulos et al., "DRL-based Latency-Aware Network Slicing in O-RAN with
Time-Varying SLAs" (arXiv:2401.05042), as a pure-Python Gymnasium env.

Fixed parameters (from TECHNICAL_SPEC.md — do not change without updating the spec):
  - C = 50 PRBs total capacity, split across 3 slices (eMBB, URLLC, mMTC).
  - URLLC SLA: latency <= 30 ms (Lambda_1).
  - eMBB SLA: latency <= 50 ms (Lambda_2); mMTC has no latency SLA (density/throughput slice).
  - Traffic arrivals: Poisson (Phase 0 simplification, documented in TECHNICAL_SPEC.md).

Queueing model: each slice is an M/M/1-style queue. Allocating more PRBs to a
slice increases its service rate, which lowers expected queueing latency
(Little's law-style approximation) — simple enough for Phase 0, replaceable later.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

SLICE_NAMES = ("URLLC", "eMBB", "mMTC")
N_SLICES = 3

TOTAL_PRBS = 50
SLA_LATENCY_MS = {"URLLC": 30.0, "eMBB": 50.0, "mMTC": None}  # mMTC: no latency SLA

# Phase 0 baseline's converged operating margin per SLA slice (SLA_i - latency_i,
# measured empirically this session: URLLC ~25.34ms latency -> 4.66ms margin,
# eMBB ~40.07ms latency -> 9.93ms margin). Used ONLY to normalize
# margin_penalty_coef (see step()) so each slice gives up a *proportional*
# share of its own starting slack -- not to weight by SLA tightness, which
# would just compound the asymmetry a flat (unnormalized) coefficient already
# showed (2026-09-20 probe: URLLC margin dropped 4.66->1.97ms, but eMBB
# actually got WORSE, 9.93->13.95ms, because a flat coefficient let the
# optimizer solve the aggregate by squeezing only the cheaper slice).
BASELINE_MARGIN_MS = {"URLLC": 4.66, "eMBB": 9.93}

# Poisson arrival rates (packets/step) per slice, and per-PRB service capacity
# (packets/step/PRB). Chosen so that a reasonable PRB split can meet both SLAs
# but a naive/uniform split cannot — gives the agent something to learn.
ARRIVAL_RATE = {"URLLC": 3.0, "eMBB": 8.0, "mMTC": 6.0}
# Chosen so both SLA floors are jointly satisfiable with margin: at backlog=0,
# URLLC needs >= 1000/(1.5*30) ~ 23 PRBs, eMBB needs >= 1000/(1.1*50) ~ 19 PRBs
# (sum 42, leaving 8 of 50 for mMTC + backlog slack) — the previous rates
# (1.2, 0.9) required 51 PRBs minimum, which was infeasible regardless of policy.
SERVICE_RATE_PER_PRB = {"URLLC": 1.5, "eMBB": 1.1, "mMTC": 0.5}

MIN_PRBS_PER_SLICE = 1  # avoid divide-by-zero / starved slices
EPISODE_LEN = 200

# Finite buffer per slice (packets); excess arrivals are dropped rather than
# queued forever. Without this, a structurally undersupplied slice's backlog
# (mMTC: no SLA => economically abandoned by the reward => always undersupplied)
# grows unboundedly within an episode (observed: 900+ packets by step 200).
# That raw, ever-growing number sits directly in the observation, and the
# trained policy learned to react to it by reallocating PRBs away from the
# SLA-bound slices as it grows — confirmed by ablation: holding mMTC backlog
# at a small bounded value keeps the policy on a stable, SLA-safe split;
# feeding it the real runaway value reproduces the observed violations.
# A finite buffer (packets dropped when full) is also the physically
# realistic model for finite hardware queues.
MAX_BACKLOG = 50


class SlicingEnv(gym.Env):
    """3-slice PRB allocation env with latency SLAs.

    Observation: per-slice [queue_backlog, last_latency_ms, arrival_rate] (9 floats).
    Action: Box(3,) in [0,1], softmax-normalized then converted to an integer
        PRB split summing to TOTAL_PRBS (each slice gets >= MIN_PRBS_PER_SLICE).
    Reward: -(SLA violation penalty) - (PRB-overuse penalty), matching the
        source paper's dual objective of "meet SLA while minimizing PRBs used".
    """

    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = None, overuse_penalty: float = 0.01, margin_penalty_coef: float = 0.0,
                 demand_multiplier: float = 1.0):
        super().__init__()
        self.overuse_penalty = overuse_penalty
        # margin_penalty_coef (added 2026-09-20, tighter-operating-margin
        # probe): overuse_penalty turned out to be a no-op for this purpose --
        # continuous_prbs always sums to exactly TOTAL_PRBS (the _prb_split
        # redistribution logic guarantees it), so penalizing sum(prbs) just
        # penalizes a fixed constant every step, regardless of how PRBs are
        # split between slices -- it cannot push the policy toward operating
        # closer to the SLA boundary. margin_penalty_coef instead penalizes
        # max(0, SLA_i - latency_i) directly (how far UNDER the SLA each
        # slice sits), alongside the existing violation penalty (which only
        # fires once a slice goes OVER). Default 0.0 leaves every existing
        # caller (Phase 0 baseline, all downstream attack/verifier work)
        # exactly unchanged.
        self.margin_penalty_coef = margin_penalty_coef
        # demand_multiplier (added 2026-09-20, environment-stress probe):
        # scales ARRIVAL_RATE at eval time, with NO retraining -- tests
        # whether natural traffic stress alone (not reward-shaping) pushes an
        # already-trained, unmodified policy's operating margin toward the
        # SLA boundary. Default 1.0 leaves every existing caller unchanged.
        self.demand_multiplier = demand_multiplier
        self.observation_space = spaces.Box(
            low=0.0, high=np.inf, shape=(N_SLICES * 3,), dtype=np.float32
        )
        # SB3's predict() clips actions to the action_space bounds, and with
        # high=1.0 the policy's raw output magnitudes (which grow during
        # training) saturated to [1,1,1] almost every step, forcing a uniform
        # PRB split regardless of what the policy learned. Only relative
        # weights matter (see _prb_split), so use a generously large finite
        # bound instead (SB3 requires finite bounds for continuous actions).
        self.action_space = spaces.Box(low=0.0, high=20.0, shape=(N_SLICES,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self.backlog = np.zeros(N_SLICES, dtype=np.float64)
        self.last_latency_ms = np.zeros(N_SLICES, dtype=np.float64)
        self.step_count = 0

    def _arrivals(self) -> np.ndarray:
        return np.array(
            [self._rng.poisson(ARRIVAL_RATE[s] * self.demand_multiplier) for s in SLICE_NAMES], dtype=np.float64
        )

    def _prb_split(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (integer_prbs, continuous_prbs).

        integer_prbs is the physical, deployable PRB count (floor + remainder
        fixup, summing exactly to TOTAL_PRBS) — used for reporting/info.
        continuous_prbs is the unrounded weights*TOTAL_PRBS — used internally
        for the latency/reward calculation so PPO sees a smooth gradient
        instead of the floor()'s flat/staircase regions, which was starving
        training of signal near the SLA boundary (confirmed empirically:
        policy got stuck 2-3 PRBs short of the feasible split across 1.5M+
        timesteps with explained_variance >0.97, i.e. a policy-gradient
        problem, not a value-estimation one).
        """
        action = np.clip(action, 0.0, None)
        if action.sum() <= 0:
            weights = np.ones(N_SLICES) / N_SLICES
        else:
            weights = action / action.sum()
        raw = weights * TOTAL_PRBS
        continuous_prbs = np.maximum(raw, MIN_PRBS_PER_SLICE)
        # Flooring a below-minimum slice up to MIN_PRBS_PER_SLICE can push the
        # total above TOTAL_PRBS (physical capacity is hard, can't allocate
        # more than C PRBs) -- absorb the excess by proportionally shrinking
        # only the slices that are still above the floor, so the floored
        # slice keeps its minimum and the total exactly matches capacity.
        excess = continuous_prbs.sum() - TOTAL_PRBS
        if excess > 0:
            above_floor = continuous_prbs > MIN_PRBS_PER_SLICE
            slack = continuous_prbs[above_floor] - MIN_PRBS_PER_SLICE
            if slack.sum() > 0:
                continuous_prbs[above_floor] -= excess * (slack / slack.sum())

        prbs = np.maximum(np.floor(raw), MIN_PRBS_PER_SLICE)
        # fix rounding so the split sums exactly to TOTAL_PRBS
        diff = TOTAL_PRBS - int(prbs.sum())
        if diff != 0:
            order = np.argsort(-raw) if diff > 0 else np.argsort(raw)
            i = 0
            while diff != 0:
                idx = order[i % N_SLICES]
                if diff > 0:
                    prbs[idx] += 1
                    diff -= 1
                elif prbs[idx] > MIN_PRBS_PER_SLICE:
                    prbs[idx] -= 1
                    diff += 1
                i += 1
        return prbs, continuous_prbs

    def _obs(self) -> np.ndarray:
        arrival_rates = np.array([ARRIVAL_RATE[s] for s in SLICE_NAMES])
        return np.concatenate([self.backlog, self.last_latency_ms, arrival_rates]).astype(
            np.float32
        )

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.backlog = np.zeros(N_SLICES, dtype=np.float64)
        self.last_latency_ms = np.zeros(N_SLICES, dtype=np.float64)
        self.step_count = 0
        return self._obs(), {}

    def step(self, action: np.ndarray):
        prbs, continuous_prbs = self._prb_split(np.asarray(action, dtype=np.float64))
        arrivals = self._arrivals()
        self.backlog += arrivals
        self.backlog = np.minimum(self.backlog, MAX_BACKLOG)  # finite buffer: drop overflow

        latencies_ms = np.zeros(N_SLICES)
        reward = 0.0
        total_violation_penalty = 0.0
        total_margin_penalty = 0.0
        per_slice_margin_penalty = {}
        info = {"prbs": prbs.copy(), "sla_violations": {}}

        for i, name in enumerate(SLICE_NAMES):
            # Reward/latency use the continuous (unrounded) PRB weight so the
            # gradient w.r.t. the action is smooth; backlog is served using
            # this same continuous capacity for consistency (the integer
            # `prbs` remains the reported/deployable allocation in info).
            service_capacity = continuous_prbs[i] * SERVICE_RATE_PER_PRB[name]
            served = min(self.backlog[i], service_capacity)
            self.backlog[i] -= served

            # queueing latency approx (M/M/1-style): backlog / service rate,
            # in ms (1 step == 1 ms decision epoch, matching near-RT RIC cadence).
            utilization = min(served / max(service_capacity, 1e-6), 0.999)
            latency_ms = 1000.0 * (self.backlog[i] + 1.0) / max(service_capacity, 1e-6)
            latency_ms = min(latency_ms, 1000.0)  # cap for numerical sanity
            latencies_ms[i] = latency_ms
            self.last_latency_ms[i] = latency_ms

            sla = SLA_LATENCY_MS[name]
            if sla is not None:
                violation = max(0.0, latency_ms - sla)
                info["sla_violations"][name] = violation > 0.0
                # Linear penalty, moderately scaled. A squared penalty was tried
                # and reverted: since latency is capped at 1000ms, violation can
                # spike to ~970, and squaring that creates enormous reward
                # outliers that blew up VecNormalize's running stats and made
                # training diverge (explained_variance went negative/unstable).
                violation_penalty = 5.0 * violation
                reward -= violation_penalty
                total_violation_penalty += violation_penalty

                # How far UNDER the SLA this slice sits -- penalizing this
                # (unlike overuse_penalty, see __init__) directly discourages
                # sitting deep in safe territory, pulling the policy toward
                # operating closer to (but still under) the boundary.
                # Normalized by this slice's OWN baseline margin (not by its
                # SLA threshold) so each slice gives up a proportional share
                # of its own starting slack -- an unnormalized flat
                # coefficient let the optimizer solve the aggregate by
                # squeezing only the cheaper slice (URLLC) while
                # leaving/loosening the other (eMBB); see BASELINE_MARGIN_MS.
                margin = max(0.0, sla - latency_ms)
                margin_penalty = self.margin_penalty_coef * (margin / BASELINE_MARGIN_MS[name])
                reward -= margin_penalty
                total_margin_penalty += margin_penalty
                per_slice_margin_penalty[name] = margin_penalty

            reward -= self.overuse_penalty * continuous_prbs[i]  # PRB-overuse penalty (kept for mMTC; a no-op constant for SLA slices, see __init__)

        self.step_count += 1
        terminated = False
        truncated = self.step_count >= EPISODE_LEN
        info["latencies_ms"] = latencies_ms
        info["reward_components"] = {
            "violation_penalty": total_violation_penalty,
            "margin_penalty": total_margin_penalty,
            "per_slice_margin_penalty": per_slice_margin_penalty,
        }
        return self._obs(), reward, terminated, truncated, info


def make_env(seed: int | None = None):
    return SlicingEnv(seed=seed)
