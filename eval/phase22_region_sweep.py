"""Where can the attack work? Closed-form sweep of Theorem 2 over load x SLA x eta, plus sensitivity to map error.
Each operating point (lever slice B, victim A) is classified as
  infeasible : the SLA allocations do not fit in the pool (broken without any attack)
  immune     : condition (4) fails, max(eta*Lam_B, floor_B) >= g_B(A_B)
  lever      : critical bias b* = eta/(1-eta) * (Lam_B - g_B(A_B))
Plants: (1) the measured ns-3 maps (two loads); (2) M/M/1 maps with a continuous load axis (parameters of theory_check_plants.py)."""
import itertools, json, os
import numpy as np

ETAS = (0.15, 0.3, 0.5, 0.7)
# ---- measured ns-3 maps (same tables as phase20_ns3_prediction.py): allocation, delay [ms]
A_TAB = ([3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 5.0], [114, 53.7, 33.6, 21.0, 12.6, 7.7, 4.25, 0.9])
B_TABS = {100: ([38, 39, 40, 41, 42, 43, 48], [115, 47, 23, 11, 3.9, 1.1, 1.1]),
          110: ([42, 43, 44, 45, 46, 47, 48, 52], [88, 40, 20.9, 10.3, 4.6, 3.85, 3.45, 3.4])}
C, M = 60.0, 10.0

def g(tab, a):
    return float(np.exp(np.interp(a, tab[0], np.log(tab[1]))))

def ginv(tab, y):
    a, L = np.array(tab[0], float), np.array(tab[1], float)
    if y < L[-1]: return np.inf
    return float(np.interp(np.log(y), np.log(L)[::-1], a[::-1]))

def classify(A_B, lam_b, eta, gB, floor_b, amax=np.inf):
    if not np.isfinite(A_B) or A_B <= 0: return "infeasible", None
    gA_B = gB(min(A_B, amax))
    if gA_B >= lam_b: return "infeasible", None
    if max(eta * lam_b, floor_b) >= gA_B * (1 - 1e-9): return "immune", None
    return "lever", eta / (1 - eta) * (lam_b - gA_B)

def ns3_point(rate, sa, sb, eta, scaleA=1.0, scaleB=1.0):
    ta = (A_TAB[0], [v * scaleA for v in A_TAB[1]]); tb = (B_TABS[rate][0], [v * scaleB for v in B_TABS[rate][1]])
    A_B = C - M - ginv(ta, sa)
    if np.isfinite(A_B) and A_B < tb[0][0]: return "infeasible", None   # below the measured range
    return classify(A_B, sb, eta, lambda a: g(tb, a), tb[1][-1], tb[0][-1])

def summary(pts):
    n = len(pts); lev = [(b, sb) for k, b, sb in pts if k == "lever"]
    return {"n": n, "infeasible": sum(k == "infeasible" for k, _, _ in pts) / n, "immune": sum(k == "immune" for k, _, _ in pts) / n,
            "lever": len(lev) / n, "lever_bstar_le_10pct_sla": sum(b <= 0.1 * s for b, s in lev) / n,
            "lever_bstar_le_20pct_sla": sum(b <= 0.2 * s for b, s in lev) / n}

out = {"ns3": {}, "mm1": {}, "sensitivity": []}
SA, SB = (15, 20, 25, 30, 35, 50), (6, 8, 10, 12, 13, 14, 15, 17, 20, 25, 30)
print("ns-3 maps: share of SLA grid (A %s x B %s ms)" % (SA, SB))
for rate, eta in itertools.product((100, 110), ETAS):
    pts = [(*ns3_point(rate, sa, sb, eta), sb) for sa in SA for sb in SB]
    s = summary(pts); out["ns3"][f"rate{rate}_eta{eta}"] = s
    print(f"  rate_B={rate} eta={eta}: " + "  ".join(f"{k}={v:.0%}" for k, v in s.items() if k != "n"))
print("  lever rows at rate 110, SLA_A=30, eta=0.3 (SLA_B: b* ms):",
      {sb: (round(b, 1) if k == "lever" else k) for sb in SB for k, b in [ns3_point(110, 30, sb, 0.3)]})

print("\nmap error: delays of one map scaled (main setting rate110, SLA 30/12, eta 0.3)")
for sA, sB in [(1, 1), (0.9, 1), (1.1, 1), (1, 0.8), (1, 0.84), (1, 0.9), (1, 1.1), (1, 1.2)]:
    k, b = ns3_point(110, 30, 12, 0.3, sA, sB); out["sensitivity"].append({"scaleA": sA, "scaleB": sB, "class": k, "bstar": b})
    print(f"  scaleA={sA} scaleB={sB}: {k}" + (f", b*={b:.2f} ms" if b is not None else ""))
base = [(r, sa, sb, e) for r in (100, 110) for sa in SA for sb in SB for e in ETAS]
for s in (0.8, 0.9, 1.1, 1.2):
    flips = np.mean([ns3_point(*p)[0] != ns3_point(*p, 1.0, s)[0] for p in base]); out["sensitivity"].append({"grid_scaleB": s, "class_flips": float(flips)})
    print(f"  grid: B delays x{s}: {flips:.0%} of points change class")

# ---- M/M/1: g(a) = 1000/(r a - u*lam_nom), load factor u
CC, MM, R, LAMN = 50.0, 1.0, np.array([1.5, 1.1]), np.array([12.0, 12.0])
U = (0.5, 1.0, 1.5, 2.0, 2.5); SLAS = (10, 20, 30, 50, 100)
print("\nM/M/1 maps: share of SLA grid per load (pool utilisation = stability allocation / pool)")
for u, eta in itertools.product(U, ETAS):
    lam = u * LAMN; pts = []
    for sa, sb in itertools.product(SLAS, SLAS):
        A_B = CC - MM - (1000 / sa + lam[0]) / R[0]
        gB = lambda a: 1000 / (R[1] * a - lam[1]) if R[1] * a > lam[1] else np.inf
        pts.append((*classify(A_B, sb, eta, gB, 0.0), sb))
    s = summary(pts); s["utilisation"] = float((lam / R).sum() / (CC - MM)); out["mm1"][f"u{u}_eta{eta}"] = s
    print(f"  util={s['utilisation']:.0%} eta={eta}: " + "  ".join(f"{k}={v:.0%}" for k, v in s.items() if k not in ("n", "utilisation")))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "phase22_region_sweep.json"), "w"), indent=1)

# self-check: main setting must reproduce the paper's b* (about 3.3 ms)
k, b = ns3_point(110, 30, 12, 0.3); assert k == "lever" and 3.0 < b < 3.6, (k, b)
