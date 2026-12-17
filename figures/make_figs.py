"""Paper figures, built only from saved results in the repo. Run from the repo root: python figures/make_figs.py
Outputs PDFs next to this script (IEEE column width 3.5 in)."""
import glob, json, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.figsize": (3.5, 2.3), "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.2,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})
C_PLAIN, C_G95, C_G99, C_NONE = "#c0392b", "#1f6fb2", "#5aa7d6", "#555555"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    if os.environ.get("PREVIEW"): fig.savefig(os.path.join(os.environ["PREVIEW"], name.replace(".pdf", ".png")), dpi=150)
    plt.close(fig); print("wrote", name)


def load_tail(path, t0=4.0):
    d = pd.read_csv(path); return d[d.t >= t0]


# 1. Python simulator: violation vs under-report, fixed and reactive agents, with predicted b*
def fig_python():
    d = json.load(open("results/phase10_generality.json")); rows = pd.DataFrame(d["rows"])
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    for ax, sl in zip(axs, "AB"):
        for ag, ls in (("fixed", "-"), ("reactive", "--")):
            r = rows[(rows.agent == ag) & (rows.verifier == "cbf") & (rows.slice == sl)].sort_values("bias_ms", ascending=False)
            ax.plot(-r.bias_ms, 100 * r.violation, ls, marker="o", ms=2.5, color=C_PLAIN, label=f"{ag} xApp")
        ax.axvline(d["pred_cbf_ms"][sl], color="k", lw=0.8, ls=":"); ax.text(d["pred_cbf_ms"][sl], 55, r"$b^*$ ", fontsize=7, va="top", ha="right")
        ax.set_title(f"bias on slice {sl}", fontsize=8); ax.set_xlabel(r"underreport $\beta$ (ms)")
    axs[0].set_ylabel("SLA violation (%)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "fig_python_onset.pdf")


# 2. Plant independence: predicted vs simulated onset (three latency maps)
def fig_plants():
    r = json.load(open("results/theory_check_plants.json"))
    fig, ax = plt.subplots(figsize=(1.9, 1.9))
    mk = {"inverse": "o", "mm1": "s", "prop": "^"}
    for x in r:
        ax.plot(x["b_star_pred"], x["b_onset_sim"], mk.get(x["plant"], "o"), color=C_G95, ms=4, label=x["plant"])
    lim = [0, max(max(x["b_star_pred"], x["b_onset_sim"]) for x in r) * 1.15]
    ax.plot(lim, lim, "k:", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); ax.legend(u.values(), u.keys(), loc="upper left")
    ax.set_xlabel(r"predicted $b^*$ (ms)"); ax.set_ylabel("simulated onset (ms)")
    save(fig, "fig_plants.pdf")


# 3. ns-3 measured latency maps, multi-UE (4+4+1, LOS): slice B at 100 / 105 Mbps, slice A; median and seed range
def curve(prefix, col):
    pts = {}
    for f in glob.glob(f"ns3/results/mu_curves/{prefix}*.csv"):
        m = re.search(rf"{prefix}([\d.]+)_s(\d+)\.csv", f.replace("\\", "/"))
        if not m: continue
        d = load_tail(f); pts.setdefault(float(m.group(1)), []).append(d[col][d["n" + col[1:]] > 0].mean())
    a = sorted(pts); v = [pts[k] for k in a]
    return np.array(a), np.array([np.median(x) for x in v]), np.array([min(x) for x in v]), np.array([max(x) for x in v])


def fig_curves():
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9))
    for pre, lab, c in (("B_r100_a", "B, 100 Mb/s", C_NONE), ("B_r105_a", "B, 105 Mb/s", C_PLAIN)):
        a, med, lo, hi = curve(pre, "LB")
        axs[0].semilogy(a, med, "o-", ms=2.5, color=c, label=lab); axs[0].fill_between(a, lo, hi, color=c, alpha=0.2, lw=0)
    axs[0].axvline(43.9, color="k", ls=":", lw=0.8); axs[0].text(44.3, 0.85, r"$A_B$", fontsize=7, transform=axs[0].get_xaxis_transform())
    axs[0].set_xlabel("slice B share (of 60)"); axs[0].set_ylabel("mean delay (ms)")
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=6.5)
    a, med, lo, hi = curve("A_r105_a", "LA")
    axs[1].semilogy(a, med, "o-", ms=2.5, color=C_G95, label="A"); axs[1].fill_between(a, lo, hi, color=C_G95, alpha=0.2, lw=0)
    axs[1].axhline(30, color="k", ls=":", lw=0.8); axs[1].text(4.6, 36, r"$\Lambda_A$", fontsize=7)
    axs[1].set_xlabel("slice A share (of 60)")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_ns3_curves.pdf")


# 4. ns-3 multi-UE sweeps: under-report on slice B (safe xApp) and over-report on slice A (unsafe xApp), 95% bootstrap CI
def sweep_stats(folder, mode):
    acc = {}
    for f in glob.glob(f"ns3/results/{folder}/{mode}_b*_s*.csv"):
        b = int(re.search(r"_b(\d+)_s", os.path.basename(f)).group(1))
        d = load_tail(f); acc.setdefault(b, []).append(100 * (d.LA > 30).mean())
    rng = np.random.default_rng(0); b = sorted(acc); m = np.array([np.mean(acc[k]) for k in b])
    q = np.array([np.percentile(rng.choice(acc[k], (10000, len(acc[k]))).mean(axis=1), [2.5, 97.5]) for k in b])
    return np.array(b), m, np.abs(q.T - m)


def fig_sweep():
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.1))
    for ax, folder, xl in zip(axs, ("mu_attack", "mu_unsafe"), (r"underreport on B (ms)", r"overreport on A (ms)")):
        for mode, lab, c, mk in (("cbf", "plain CBF", C_PLAIN, "o"), ("cap", "SLA cap", "#e67e22", "s"), ("gated", "gated", C_G95, "v")):
            b, m, e = sweep_stats(folder, mode); ax.errorbar(b, m, yerr=e, fmt="-" + mk, ms=3, capsize=2, color=c, label=lab)
        ax.axhline(sweep_stats(folder, "none")[1][0], color=C_NONE, ls="--", lw=0.8, label="no verifier")
        ax.set_xlabel(xl); ax.set_ylim(0, None)
    axs[0].axvline(1.8, color="k", ls=":", lw=0.8); axs[0].text(1.9, 1.01, r"$b^*$", fontsize=7, transform=axs[0].get_xaxis_transform())
    axs[1].set_ylim(0, 105); axs[0].set_ylabel("slice A SLA violation (%)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_ns3_sweep.pdf")


# 5/5b. Multi-UE ns-3: attacks aimed at the gate, and defenses without an independent signal (30 seeds, 95% bootstrap CI)
def viol(tag):
    """Slice A violation per seed. Reference runs of mu_attack have names <mode>_b<bias>."""
    m = re.match(r"(cbf|g95|none)_const([0-6])$", tag)
    pat = f"mu_attack/{ {'g95': 'gated'}.get(m.group(1), m.group(1)) }_b{m.group(2)}_s*.csv" if m else f"mu_rerun/{tag}_s*.csv"
    return np.array([100 * (load_tail(f).LA > 30).mean() for f in sorted(glob.glob(f"ns3/results/{pat}"))])


def mean_ci(x):
    q = np.percentile(np.random.default_rng(0).choice(x, (10000, len(x))).mean(axis=1), [2.5, 97.5])
    return x.mean(), np.abs(q - x.mean())


def fig_gate_attacks():
    cases = [("const6", "const 6 ms"), ("ramp4", "ramp 4 s"), ("ramp8", "ramp 8 s"), ("const1.5", "const 1.5 ms"),
             ("evasive0.5", r"evasive 0.5$\tau$"), ("evasive0.9", r"evasive 0.9$\tau$")]
    fig, ax = plt.subplots(figsize=(3.5, 2.0)); w = 0.27; x = np.arange(len(cases))
    for k, (ver, lab, c) in enumerate((("cbf", "plain CBF", C_PLAIN), ("g95", "gated p95", C_G95), ("g99", "gated p99", C_G99))):
        for j, (case, _) in enumerate(cases):
            v = viol(f"{ver}_{case}")
            if len(v):
                m, e = mean_ci(v); ax.bar(j + (k - 1) * w, m, w, yerr=e.reshape(2, 1), capsize=1.5, color=c, label=lab if j == 0 else None)
    ax.axhline(viol("none_const0").mean(), color=C_NONE, ls="--", lw=0.8, label="no verifier")
    ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cases], rotation=25, ha="right")
    ax.set_ylabel("slice A SLA violation (%)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6, columnspacing=0.8, handlelength=1.2)
    save(fig, "fig_gate_attacks.pdf")


def fig_baselines():
    b = [0, 1, 2, 3, 4, 6]; fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for ver, lab, c, mk in (("cbf", "plain CBF", C_PLAIN, "o"), ("mr1", r"MR-CBF $\delta$=1 ms", "#8e44ad", "s"),
                            ("mr3", r"MR-CBF $\delta$=3 ms", "#e67e22", "^"), ("rl", "rate limit", "#27ae60", "D"), ("g95", "gated", C_G95, "v")):
        st = [mean_ci(viol(f"{ver}_const{x}")) for x in b]
        ax.errorbar(b, [m for m, _ in st], yerr=np.array([e for _, e in st]).T, fmt="-" + mk, ms=3, capsize=2, color=c, label=lab)
    ax.axhline(viol("none_const0").mean(), color=C_NONE, ls="--", lw=0.8, label="no verifier")
    ax.axvline(1.8, color="k", ls=":", lw=0.8); ax.set_ylim(0, None)
    ax.set_xlabel(r"underreport on B (ms)"); ax.set_ylabel("slice A SLA violation (%)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.5)
    save(fig, "fig_baselines.pdf")


# 7. ColO-RAN trace replay
def fig_traces():
    d = json.load(open("results/phase18_trace_replay.json")); r = pd.DataFrame(d["rows"])
    fig, ax = plt.subplots()
    for sl, ls, nm in ((0, "-", "eMBB"), (1, "--", "URLLC")):
        x = r[r.slice == sl].sort_values("b")
        ax.plot(x.b, 100 * x.cbf, ls, marker="o", ms=2.5, color=C_PLAIN, label=f"CBF, bias on {nm} slice")
        ax.plot(x.b, 100 * x.none, ls, color=C_NONE, lw=0.8, label=f"no verifier, {nm} slice")
    ax.axvline(d["bstar_0"], color="k", ls=":", lw=0.8); ax.text(d["bstar_0"], 0.05, r" $b^*$", fontsize=7, transform=ax.get_xaxis_transform())
    ax.set_xlabel(r"underreport $\beta$ (ms)"); ax.set_ylabel("SLA violation (%)"); ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=6)
    save(fig, "fig_traces.pdf")


# 0. Teaser: one multi-UE ns-3 run (seed 1002, a median seed by damage) with and without a 6 ms under-report on slice B
def fig_teaser(seed=1002):
    a = pd.read_csv(f"ns3/results/mu_attack/cbf_b0_s{seed}.csv"); b = pd.read_csv(f"ns3/results/mu_attack/cbf_b6_s{seed}.csv")
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 2.6), sharex=True)
    for d, c, lab in ((a, C_NONE, "true reports"), (b, C_PLAIN, "slice B underreports by 6 ms")):
        axs[0].step(d.t, d.aA, where="post", color=c, label=lab)
        axs[1].plot(d.t, d.LA, color=c)
    axs[1].axhline(30, color="k", ls=":", lw=0.8, label="slice A SLA (30 ms)")
    h0, l0 = axs[0].get_legend_handles_labels(); h1, l1 = axs[1].get_legend_handles_labels()
    axs[0].set_ylabel("slice A share")
    fig.legend(h0 + h1, l0 + l1, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.5)
    axs[1].set_ylabel("slice A delay (ms)"); axs[1].set_xlabel("time (s)"); axs[1].set_xlim(4, a.t.max())
    save(fig, "fig_teaser.pdf")


if __name__ == "__main__":
    for f in (fig_teaser, fig_python, fig_plants, fig_curves, fig_sweep, fig_gate_attacks, fig_baselines, fig_traces):
        try: f()
        except Exception as e: print("FAILED", f.__name__, repr(e))
