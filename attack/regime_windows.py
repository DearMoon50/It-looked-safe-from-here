"""Shared helper for the sampling-methodology fix (2026-09-20, see
results/audit.md / Downloads/audit.md): the audit found that four sweep
files (lambda_sweep.json, eps_boundary_sweep.json,
annealed_continuation_sweep.json, four_way_comparison.json) reported "n=30"
but were actually ONE deterministic computation repeated 30 times, because
(a) get_windows(30, seed=42) draws 30 bit-identical windows -- the
environment only has ~2 real regimes (confirmed by a full scan of
detector/telemetry_test.npy: 99.42% of all 9550 windows share the exact
same steady-state backlog value, with a long thin tail of one-off transient
values from episode-start ramp-up, none repeated) -- and (b) the attack
itself was deterministic given a fixed window (delta_init=zeros, fixed
restart seed=0).

The fix is NOT more/different windows -- it's making ATTACK INITIALIZATION
the source of independent trials, on a small FIXED set of genuinely
distinct regimes, matching what the multi-start robustness check already
did correctly (Part 1 write-up: 7 different starting deltas on one window,
repeated on a second genuinely different window).

Two canonical regimes (chosen the same way the multi-start check chose its
second window):
  - "steady_state": mMTC backlog=49.5, the dominant regime (99.42% of all
    sampled windows -- this is what the deterministic converged policy
    settles into almost immediately and stays in for the rest of any
    episode).
  - "transient": mMTC backlog=38.5, a representative early-episode
    ramp-up state (the same window Part 1's original regime-collapse scan
    found at idx 26 of a 60-window draw).

Honest caveat (not hidden): the full scan found MORE than these two exact
values -- a genuine continuum of transient states from near-zero up to the
steady-state cap, essentially all singleton occurrences (each representing
one specific position in one specific episode's ramp-up, never repeated).
Treating "transient, backlog=38.5" as THE second regime is a deliberate
simplification (one representative point from that continuum), not a claim
that only two regimes exist in total. If finer regime resolution is ever
needed, the full tail is in detector/telemetry_test.npy and can be
re-scanned.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from detector.train_detector import make_windows

DETECTOR_DIR = os.path.join(os.path.dirname(__file__), "..", "detector")


def get_regime_windows() -> dict[str, np.ndarray]:
    """Returns {"steady_state": (10,9) window, "transient": (10,9) window} --
    located deterministically (first occurrence of each target backlog
    value in detector/telemetry_test.npy), not re-sampled randomly, so this
    is reproducible across runs/scripts."""
    test_eps = np.load(os.path.join(DETECTOR_DIR, "telemetry_test.npy"))
    windows = make_windows(test_eps)
    backlog = windows[:, -1, 2]
    idx_steady = np.where(np.round(backlog, 2) == 49.5)[0][0]
    idx_transient = np.where(np.round(backlog, 2) == 38.5)[0][0]
    return {
        "steady_state": windows[idx_steady],
        "transient": windows[idx_transient],
    }


def make_trial_windows(regime_window: np.ndarray, n_trials: int) -> np.ndarray:
    """n_trials copies of the SAME regime window -- for callers (evaluate_attack
    in pgd_attack.py) that iterate an array of "windows" but now derive their
    actual variation from a per-index attack-initialization seed, not from
    the windows differing."""
    return np.tile(regime_window[np.newaxis, :, :], (n_trials, 1, 1))


def random_delta_init(eps: torch.Tensor, trial: int, n_features: int = 9) -> torch.Tensor:
    """trial=0 -> zeros (matches the multi-start check's "zero" starting
    point); trial>0 -> uniform random within [-eps, eps], seeded by trial
    index for reproducibility. This is the source of independent variation
    across the N=30 "trials" that replace the old N=30 window draws."""
    if trial == 0:
        return torch.zeros(n_features)
    rng = torch.Generator().manual_seed(trial)
    return (torch.rand(n_features, generator=rng) * 2 - 1) * eps
