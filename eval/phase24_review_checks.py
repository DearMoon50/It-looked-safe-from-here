"""Analyses on saved data only (no new simulations). Run from the repo root: python eval/phase24_review_checks.py
1 attack region of Theorem 2 over load x SLAs x reserve x eta on the multi-UE ns-3 maps, and its sensitivity to map error
2 gate prediction error eps along attacked trajectories, and the bias that passes the gate
3 paired equivalence tests (two one-sided tests, 5% level = 90% bootstrap CI inside +-MARGIN) for the 'no effect' claims
4 block-bootstrap CIs for the ColO-RAN replay"""
import contextlib, glob, io, json, os, re
import numpy as np, pandas as pd

rng = np.random.default_rng(0)
out = {}


def boot(x, q):
    return np.percentile(rng.choice(x, (20000, len(x))).mean(axis=1), q)


# ---------- 1. region and map error ----------
c = {}
for f in glob.glob("ns3/results/mu_curves/*.csv"):
    sl, r, a, s = re.match(r"([AB])_r(\d+)_a([\d.]+)_s(\d+)\.csv", os.path.basename(f)).groups()
    d = pd.read_csv(f); d = d[d.t >= 4]
    c.setdefault((sl, int(r), float(a)), {})[int(s)] = d["L" + sl][d["n" + sl] > 0].mean()


def tab(sl, r, seed=None):
    a = sorted(k[2] for k in c if k[:2] == (sl, r))
    L = [np.median(list(c[sl, r, x].values())) if seed is None else c[sl, r, x][seed] for x in a]
    return np.array(a), np.minimum.accumulate(L)


def g(t, a):
    return float(np.exp(np.interp(a, t[0], np.log(t[1]))))  # flat outside the measured range


def ginv(t, y):
    return np.inf if y < t[1][-1] else float(np.interp(np.log(y), np.log(t[1])[::-1], t[0][::-1]))


def classify(A, B, la, lb, m, eta, scale=1.0, shift=0.0):
    AB = 60 - m - ginv(A, la) + shift
    if AB < B[0][0] or g(B, AB) * scale >= lb:
        return "overload", None
    gap = g(B, AB) * scale
    if gap <= max(eta * lb, B[1][-1] * scale):
        return "immune", None
    return "lever", eta / (1 - eta) * (lb - gap)


LOADS, SLA_A, SLA_B, MS, ETAS = (90, 95, 100, 105), (25, 30, 35), (6, 8, 10, 12, 15, 20), (10, 14, 18), (0.15, 0.3, 0.5, 0.7)
maps = {r: (tab("A", r), tab("B", r)) for r in LOADS}
grid = [(r, la, lb, m, e) for r in LOADS for la in SLA_A for lb in SLA_B for m in MS for e in ETAS]


def summary(keys, res):
    n = len(keys); lev = [res[k][1] for k in keys if res[k][0] == "lever"]
    return {"n": n, **{k: sum(res[x][0] == k for x in keys) / n for k in ("overload", "immune", "lever")},
            "lever_le2ms": sum(b <= 2 for b in lev) / n, "lever_le5ms": sum(b <= 5 for b in lev) / n}


base = {k: classify(*maps[k[0]], *k[1:]) for k in grid}
out["region_all"] = summary(grid, base)
for i, name, vals in ((0, "load", LOADS), (4, "eta", ETAS), (2, "slaB", SLA_B), (3, "m", MS)):
    out[f"region_by_{name}"] = {str(v): summary([k for k in grid if k[i] == v], base) for v in vals}
out["region_load_eta0.3"] = {str(v): summary([k for k in grid if k[0] == v and k[4] == 0.3], base) for v in LOADS}
sens = {}
for name, kw in [(f"lat x{s}", {"scale": s}) for s in (0.8, 0.9, 1.1, 1.2)] + [(f"share {h:+}", {"shift": h}) for h in (-1.0, -0.5, 0.5, 1.0)]:
    res = {k: classify(*maps[k[0]], *k[1:], **kw) for k in grid}
    lev = [k for k in grid if base[k][0] == "lever"]; non = [k for k in grid if base[k][0] == "immune"]
    both = [abs(res[k][1] - base[k][1]) for k in lev if res[k][0] == "lever"]
    sens[name] = {"lever_stays": np.mean([res[k][0] == "lever" for k in lev]), "immune_stays": np.mean([res[k][0] == "immune" for k in non]),
                  "median_abs_dbstar_ms": float(np.median(both))}
out["map_error"] = sens
main = {}
for la, lb in ((30, 6), (30, 8), (30, 10), (30, 12), (30, 15), (25, 8), (35, 8)):
    A, B = maps[105]
    cases = {"median": classify(A, B, la, lb, 14, 0.3)}
    for s in (1, 2, 3, 4):
        cases[f"seed{s}"] = classify(tab("A", 105, s), tab("B", 105, s), la, lb, 14, 0.3)
    for s in (0.8, 1.2):
        cases[f"lat x{s}"] = classify(A, B, la, lb, 14, 0.3, scale=s)
    for h in (-1.0, 1.0):
        cases[f"share {h:+}"] = classify(A, B, la, lb, 14, 0.3, shift=h)
    main[f"{la}/{lb}"] = {k: [v[0], None if v[1] is None else round(v[1], 2)] for k, v in cases.items()}
out["map_error_configs"] = main

# ---------- 2. gate error ----------
eps = {}
for name, pat in (("clean", "mu_attack/gated_b0"), ("const1.5", "mu_rerun/g95_const1.5"), ("const6", "mu_attack/gated_b6"),
                  ("evasive0.9", "mu_rerun/g95_evasive0.9")):
    raw, ma, passed = {"A": [], "B": []}, {"A": [], "B": []}, []
    for f in sorted(glob.glob(f"ns3/results/{pat}_s*.csv")):
        d = pd.read_csv(f); d = d[d.t >= 4]
        for s in "AB":
            r = (d["L" + s] - d["lh" + s]).to_numpy(); raw[s] += list(np.abs(r)); ma[s] += list(np.abs(np.convolve(r, np.ones(5) / 5, "valid")))
        passed.append((d.LB - d.xB).mean())  # mean amount by which the used report of B lies below the truth
    eps[name] = {**{f"eps_{s}": [float(np.percentile(raw[s], q)) for q in (50, 95, 99)] for s in "AB"},
                 **{f"epsMA_{s}": [float(np.percentile(ma[s], q)) for q in (50, 95, 99)] for s in "AB"},
                 "passed_bias_B_ms": float(np.mean(passed)), "seeds": len(passed)}
out["gate_error"] = eps


# ---------- 3. equivalence ----------
def viol(pat, sla=30):
    fs = sorted(glob.glob(f"ns3/results/{pat}_s*.csv"), key=lambda f: int(re.search(r"_s(\d+)\.csv", f).group(1)))
    return np.array([100 * (lambda d: (d[d.t >= 4].LA > sla).mean())(pd.read_csv(f)) for f in fs])


MARGIN = 2.5
pairs = [("cap b6 vs no verifier", "mu_attack/cap_b6", "mu_attack/none_b0"),
         ("gate const0.5 vs gate b0", "mu_rerun/g95_const0.5", "mu_attack/gated_b0"),
         ("gate const1.5 vs gate b0", "mu_rerun/g95_const1.5", "mu_attack/gated_b0"),
         ("gate const6 vs gate b0", "mu_attack/gated_b6", "mu_attack/gated_b0"),
         ("gate ramp4 vs gate b0", "mu_rerun/g95_ramp4", "mu_attack/gated_b0"),
         ("gate ramp8 vs gate b0", "mu_rerun/g95_ramp8", "mu_attack/gated_b0"),
         ("gate evasive0.5 vs gate b0", "mu_rerun/g95_evasive0.5", "mu_attack/gated_b0"),
         ("gate evasive0.9 vs gate b0", "mu_rerun/g95_evasive0.9", "mu_attack/gated_b0"),
         ("gate99 evasive0.9 vs gate99 b0", "mu_rerun/g99_evasive0.9", "mu_rerun/g99_const0"),
         ("gate b0 vs no verifier", "mu_attack/gated_b0", "mu_attack/none_b0"),
         ("30/15 cbf b6 vs no verifier", "mu_rerun/cfg30x15-cbf_const6", "mu_rerun/cfg30x15-none_const0")]
eq = {}
for name, a, b in pairs:
    x, y = viol(a), viol(b); assert len(x) == len(y) == 30, (name, len(x), len(y))
    d = x - y; lo, hi = boot(d, [5, 95])
    eq[name] = {"diff": float(d.mean()), "ci90": [float(lo), float(hi)], "equivalent": bool(lo > -MARGIN and hi < MARGIN)}
out["equivalence"] = {"margin_points": MARGIN, "tests": eq}

# ---------- 3b. paired changes reported under Tables III and IV ----------
# per-seed difference in points, seeds resampled 20000 times (all intervals of a run stay together), 95% percentile CI
ch = {}
for name, a, b in [("III plain6-plain0", "attack/cbf_b6", "attack/cbf_b0"), ("III gated6-plain6", "attack/gated_b6", "attack/cbf_b6"),
                   ("III plain0-none", "attack/cbf_b0", "attack/none_b0"), ("III gated6-gated0", "attack/gated_b6", "attack/gated_b0"),
                   ("IV plain0-none", "unsafe/cbf_b0", "unsafe/none_b0"), ("IV gated100-plain100", "unsafe/gated_b100", "unsafe/cbf_b100"),
                   ("IV gated100-gated0", "unsafe/gated_b100", "unsafe/gated_b0")]:
    x, y = viol("mu_" + a), viol("mu_" + b); assert len(x) == len(y) == 30, (name, len(x), len(y))
    ch[name] = {"diff": float((x - y).mean()), "ci95": boot(x - y, [2.5, 97.5]).tolist()}
out["paired_changes"] = ch

# ---------- 4. replay CIs ----------
ns = {"__file__": os.path.abspath("eval/phase18_trace_replay.py")}
src = open("eval/phase18_trace_replay.py", encoding="utf-8").read()
if os.path.isdir(os.environ.get("COLORAN_DIR", "data/coloran")):
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src.split('out = {"SLA"')[0], ns)
    starts, T, SLA, run, viol_t = ns["starts"], ns["T"], ns["SLA"], ns["run"], ns["viol"]

    def block(x, q, L=2):  # moving-block bootstrap: neighbouring windows overlap by half
        n = len(x); idx = rng.integers(0, n - L + 1, (20000, -(-n // L)))
        return np.percentile(x[(idx[:, :, None] + np.arange(L)).reshape(20000, -1)[:, :n]].mean(axis=1), q)

    rp = {}
    for j in (0, 1):
        w = lambda ver, b: 100 * np.array([viol_t(run(s, T, ver, SLA, j, b)) for s in starts])
        z = w("cbf", 0)
        for b in (0, 8, 9, 10, 12, 20):
            x = w("cbf", b)
            rp[f"slice{j} b={b}"] = {"viol": float(x.mean()), "ci95": block(x, [2.5, 97.5]).tolist(),
                                    "diff_b0": float((x - z).mean()), "diff_ci95": block(x - z, [2.5, 97.5]).tolist()}
    out["replay"] = {"windows": len(starts), "cells": rp}

json.dump(out, open("results/phase24_review_checks.json", "w"), indent=1, default=float)
print(json.dumps(out, default=float))
