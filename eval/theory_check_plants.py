"""Does b* = (eta/(1-eta)) H_j hold for plants other than L=1000/(r a)?  Reduced-model sim vs. closed-form-by-bisection.
Plants (latency as a function of allocation a): inverse, mm1 (queueing, L=1000/(r a - lam)), prop (L=c0+1000/(r a))."""
import json, os, numpy as np
C, M, ETA = 50.0, 1.0, 0.3
LAM = np.array([30.0, 50.0]); R = np.array([1.5, 1.1]); K = (1 - ETA) / ETA
PL = {"inverse": (lambda a, i: 1000 / (R[i] * a), lambda L, i: 1000 / (R[i] * L)),
      "mm1": (lambda a, i: 1000 / (R[i] * a - 2.0), lambda L, i: (1000 / L + 2.0) / R[i]),
      "prop": (lambda a, i: 3.0 + 1000 / (R[i] * a), lambda L, i: 1000 / (R[i] * (L - 3.0)))}

def sim(plant, j, b, T=300):
    g, ginv = PL[plant]; i = 1 - j; a_nom = np.array([26.8, 22.2]); L = np.array([g(a_nom[0], 0), g(a_nom[1], 1)])
    for _ in range(T):
        x = L.copy(); x[j] = max(x[j] + b, 1e-3)
        R_ = np.maximum(ETA * LAM + (1 - ETA) * x, 1e-3)
        fl = np.array([ginv(R_[0], 0), ginv(R_[1], 1)])
        a = np.maximum(a_nom, fl)
        if a.sum() > C - M:   # floors first, then spend leftover capacity toward the nominal allocation
            if fl.sum() > C - M: a = fl * ((C - M) / fl.sum())
            else:
                ex = a - fl; a = fl + ex * ((C - M - fl.sum()) / ex.sum())
        L = np.array([g(a[0], 0), g(a[1], 1)])
    return L

def pred(plant, j):
    g, ginv = PL[plant]; i = 1 - j
    lo, hi = 0.0, 100.0
    for _ in range(60):
        b = (lo + hi) / 2; Ls = LAM[j] - K * b
        ok = Ls > 0 and 0 < ginv(Ls, j) and ginv(Ls, j) + ginv(LAM[i], i) <= C - M
        lo, hi = (b, hi) if ok else (lo, b)
    return lo

out = []
for plant in PL:
    for j in (0, 1):
        bp = pred(plant, j); bs = None
        for b in np.arange(0.25, 40, 0.25):
            L = sim(plant, j, -b)
            if L[1 - j] > LAM[1 - j] + 1e-6: bs = b; break
        err = None if bs is None else abs(bs - bp)
        print(f"{plant:8s} slice {j}: predicted b*={bp:6.2f}  simulated onset={bs}  |diff|={err}")
        out.append({"plant": plant, "slice": j, "b_star_pred": bp, "b_onset_sim": bs})
json.dump(out, open("results/theory_check_plants.json", "w"), indent=2)
