"""Trace-driven replay ($COLORAN_DIR, default data/coloran, per-slice ColO-RAN traces, one UE per slice, 250 ms samples, 454 s).
REAL: per-step arrivals (bytes served + buffer growth) and per-step spectral efficiency (bytes per granted PRB-unit) for slice 0 (eMBB-like, file ...003) and slice 2
(URLLC-like, file ...002). MODELLED: the queue/latency law (lat = 1000*(backlog+1)/(a*eff_rel)), the SLAs, the pool size. The traces have constant slice_prb=6, so the
allocation-response is NOT observed; only the traffic and channel processes are real.
Units: backlog/arrivals in units kappa_i = 1.6*median(arrival_i)/30, so 30 PRBs serve 1.6x median load at median efficiency. SLA_i = 50 ms for both (1.5x the 1000/30 ms latency floor at 30 PRBs); clean violation of the real bursts is reported, not tuned away.
Verifier assumes nominal eff_rel = 1 (model mismatch = measured channel variation)."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
D = os.environ.get("COLORAN_DIR", "data/coloran"); DT = 0.25; C, M, ETA = 60.0, 1.0, 0.3; A_NOM = np.array([30.0, 29.0])
def load(fn):
    r = list(csv.DictReader(open(os.path.join(D, fn))))
    g = lambda k: np.array([float(x[k]) if x[k] not in ("", None) else 0.0 for x in r])
    buf, rate, grant = g("dl_buffer [bytes]"), g("tx_brate downlink [Mbps]"), g("sum_granted_prbs")
    tx = rate * 1e6 * DT / 8.0; arr = np.maximum(tx + np.diff(buf, prepend=buf[0]), 0.0)
    eff = np.where(grant > 0, tx / np.maximum(grant, 1.0), np.nan); eff = np.where(np.isnan(eff), np.nanmedian(eff), eff)
    eff = np.convolve(eff, np.ones(8) / 8, mode='same')   # bytes-per-granted-PRB is noisy at 250 ms; smooth over 2 s
    eff = np.clip(eff / np.median(eff), 0.4, 1.6)
    return arr, eff
n0 = min(len(load("1010123456003_metrics.csv")[0]), len(load("1010123456002_metrics.csv")[0]))
(a0, e0), (a1, e1) = load("1010123456003_metrics.csv"), load("1010123456002_metrics.csv")   # slice 0 -> "S0" (eMBB-like), slice 2 -> "S1" (URLLC-like)
n = min(len(a0), len(a1)); arr = np.stack([a0[:n], a1[:n]]); eff = np.stack([e0[:n], e1[:n]])
kappa = 1.6 * np.median(np.where(arr > 0, arr, np.nan), axis=1) if False else 1.6 * np.array([np.median(arr[i][arr[i] > 0]) for i in (0, 1)]) / 30.0
arr_u = arr / kappa[:, None]
print("arrival (units/step) mean/median/p95:", [(round(x.mean(), 1), round(np.median(x), 1), round(np.percentile(x, 95), 1)) for x in arr_u], " eff_rel p5/p95:", [(round(np.percentile(x, 5), 2), round(np.percentile(x, 95), 2)) for x in eff])

def project(a_nom, l):
    lo, hi = -1e4, 1e4
    for _ in range(80):
        lam = (lo + hi) / 2
        if np.maximum(a_nom - lam, l).sum() > C - M: lo = lam
        else: hi = lam
    return np.maximum(a_nom - hi, l)
def cbf(a_nom, x, SLA, mu=None):
    l = np.array([1000.0 / max(ETA * SLA[i] + (1 - ETA) * x[i], 1e-6) for i in (0, 1)])
    if mu is not None: l = np.minimum(l, 1000.0 / (SLA - mu))   # SLA-capped floor
    if l.sum() > C - M: l = l * ((C - M) / l.sum())
    return project(a_nom, l)
def run(start, T, ver, SLA, j=None, b=0.0):
    B = np.zeros(2); L = np.zeros(2); lat_log = []; sl = slice(start, start + T)
    for t in range(T):
        x = L.copy()
        if j is not None: x[j] = max(x[j] - b, 0.0)
        a = A_NOM.copy() if ver == "none" else cbf(A_NOM, x, SLA, None if ver == "cbf" else float(ver[3:]))
        B = B + arr_u[:, start + t]; cap = np.maximum(a * eff[:, start + t], 1e-6); B = B - np.minimum(B, cap)
        L = np.minimum(1000.0 * (B + 1.0) / cap, 1000.0); lat_log.append(L.copy())
    return np.array(lat_log)
T = 200; starts = list(range(0, n - T, 100))
clean = np.concatenate([run(s, T, "none", None) for s in starts])
SLA = np.array([50.0, 50.0]); print("clean latency p50/p95/p99 (ms):", [np.percentile(clean, q, axis=0).round(1).tolist() for q in (50, 95, 99)], " SLA (fixed, 1.5x the 1000/30 ms floor):", SLA.tolist())
viol = lambda lat: float((lat > SLA).any(axis=1).mean())
def bstar(j):
    i = 1 - j; K = (1 - ETA) / ETA; lo, hi = 0.0, 500.0
    for _ in range(60):
        b = (lo + hi) / 2; Ls = SLA[j] - K * b
        ok = Ls > 1000.0 / 1e9 and Ls > 0 and 1000.0 / Ls + 1000.0 / SLA[i] <= C - M
        lo, hi = (b, hi) if ok else (lo, b)
    return lo
out = {"SLA": SLA.tolist(), "rows": []}
for j, nm in ((0, "S0 (eMBB-like)"), (1, "S1 (URLLC-like)")):
    print(f"\nunder-report on {nm}: theory b* = {bstar(j):.1f} ms")
    for b in (0, 4, 6, 7, 8, 9, 10, 11, 12, 14, 20, 40):
        r = {v: float(np.mean([viol(run(s, T, v, SLA, j, b)) for s in starts])) for v in ("none", "cbf", "cap1", "cap5")}
        print(f"  b={b:>3} ms: none={r['none']:.1%}  cbf={r['cbf']:.1%}  cap1={r['cap1']:.1%}  cap5={r['cap5']:.1%}", flush=True); out["rows"].append({"slice": j, "b": b, **r})
    out[f"bstar_{j}"] = bstar(j)
json.dump(out, open("results/phase18_trace_replay.json", "w"), indent=2)
