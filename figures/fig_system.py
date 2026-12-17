"""System and attack overview diagram. Run from the repo root: python figures/fig_system.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "savefig.bbox": "tight"})
RED, BLUE, GREY = "#c0392b", "#1f6fb2", "#555555"

fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis("off")


def box(x, y, w, h, text, fc="white", ec="k"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec=ec, lw=0.9, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.5, zorder=4)


def arrow(p, q, color="k"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=8, shrinkA=0, shrinkB=0))


ax.add_patch(FancyBboxPatch((1, 45), 98, 28, boxstyle="round,pad=0,rounding_size=2", fc="#f3f6fa", ec=GREY, lw=0.8))
ax.text(3, 71, "near real time RIC", ha="left", va="top", fontsize=6.5, color=GREY, style="italic")
ax.add_patch(FancyBboxPatch((1, 3), 98, 25, boxstyle="round,pad=0,rounding_size=2", fc="#f7f7f3", ec=GREY, lw=0.8))
ax.text(97, 4.5, "base station", ha="right", va="bottom", fontsize=6.5, color=GREY, style="italic")

box(5, 49, 32, 14, "slicing xApp\n(may be learned)")
box(63, 49, 32, 14, "runtime verifier\n(CBF)", fc="#eaf2fa", ec=BLUE)
box(66, 12, 29, 12, "scheduler")
box(3, 12, 15, 12, "slice A"); box(19.5, 12, 15, 12, "slice B"); box(36, 12, 13, 12, "best\neffort")

arrow((37, 56), (63, 56)); ax.text(49.5, 57, "proposed\nallocation", ha="center", va="bottom", fontsize=6)
arrow((80, 49), (80, 24)); ax.text(81.5, 36.5, "corrected\nallocation", ha="left", va="center", fontsize=6)
arrow((66, 18), (49, 18)); ax.text(58, 19, "resources", ha="center", va="bottom", fontsize=6)

arrow((15, 24), (15, 49)); ax.plot([15, 70], [43, 43], color="k", lw=1.0); arrow((70, 43), (70, 49))
arrow((27, 24), (27, 49), RED); ax.plot([27, 66], [40, 40], color=RED, lw=1.0); arrow((66, 40), (66, 49), RED)
ax.text(3, 37, "latency\nreports", ha="left", va="center", fontsize=6)
box(21, 30, 12, 7, r"$L-\beta$", fc="#fbecea", ec=RED)
ax.text(34.5, 33.5, "attacker lowers\nslice B's report", ha="left", va="center", fontsize=6, color=RED)

fig.savefig(os.path.join(OUT, "fig_system.pdf"))
if os.environ.get("PREVIEW"): fig.savefig(os.path.join(os.environ["PREVIEW"], "fig_system.png"), dpi=200)
