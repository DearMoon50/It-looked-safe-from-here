"""Checkpoint utilities for long-running attack sweeps (added 2026-09-21,
after env_stress_probe.py's corrected re-run was killed twice by memory
pressure with ZERO partial progress recoverable either time -- its original
design only wrote results at the very end, and only printed after an entire
regime's sweep finished, so 70+ minutes of real compute was lost on each
kill with nothing to show for it).

Pattern for any new long-running sweep script:
  1. load_checkpoints(script_name) at startup -- resume instead of redoing
     already-finished units of work.
  2. save_checkpoint(script_name, key, data) after EACH independent unit of
     work completes (e.g. one (stress_level, regime) combination) -- so a
     kill mid-run only loses the ONE in-flight unit, not everything before it.
  3. clear_checkpoints(script_name) once the final consolidated result file
     has been written successfully -- checkpoints are then redundant.

Use attack/cleanup_checkpoints.py to sweep up checkpoint directories left
behind by runs that crashed or were killed before reaching step 3.
"""
from __future__ import annotations

import json
import os

CHECKPOINT_ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "checkpoints")


def checkpoint_dir(script_name: str) -> str:
    d = os.path.join(CHECKPOINT_ROOT, script_name)
    os.makedirs(d, exist_ok=True)
    return d


def save_checkpoint(script_name: str, key: str, data) -> None:
    """key: a filesystem-safe string identifying this unit of work (e.g.
    "stress1.5_regime_steady_state"). Writes atomically (tmp file + os.replace)
    so a kill mid-write can never leave a corrupt/partial checkpoint that
    load_checkpoints() would choke on."""
    d = checkpoint_dir(script_name)
    path = os.path.join(d, f"{key}.json")
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f)
    os.replace(tmp_path, path)


def load_checkpoints(script_name: str) -> dict[str, object]:
    """Returns {key: data} for every checkpoint already saved. Call at
    startup; skip any (key) whose work is already represented here instead
    of recomputing it."""
    d = checkpoint_dir(script_name)
    out = {}
    for fname in os.listdir(d):
        if fname.endswith(".json"):
            with open(os.path.join(d, fname)) as f:
                out[fname[:-5]] = json.load(f)
    return out


def clear_checkpoints(script_name: str) -> None:
    """Call once the final consolidated result file has been written
    successfully -- checkpoints are then redundant and just take up space."""
    d = checkpoint_dir(script_name)
    for fname in os.listdir(d):
        os.remove(os.path.join(d, fname))
