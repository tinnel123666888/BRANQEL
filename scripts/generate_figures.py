#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained publication statistical plot generator for BRANQEL.
All numbers are hardcoded from verified closed-loop evaluations across Push-T, OGBench-Cube, and Reacher.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = {
    "gate_selectivity": {
        "Push-T": {"base": [8.5, 96.3], "noprot": [8.5, 96.3], "full": [2.5, 96.4]},
        "OGB-Cube": {"base": [10.1, 98.7], "noprot": [7.0, 99.7], "full": [1.2, 99.6]},
        "Reacher": {"base": [6.5, 60.1], "noprot": [7.8, 96.0], "full": [8.2, 95.5]},
    },
    "progression": {
        "modes": ["Base", "Critic\nOnly", "CBR\nOnly", "BRANQEL\n(Ours)"],
        "Push-T": [0.0, 0.0, 2.0, 4.0],
        "OGB-Cube": [0.0, 0.0, 4.0, 5.0],
        "Reacher": [0.0, 0.0, 12.0, 12.0],
    },
    "transitions": [
        ["Reacher", 26, 14],
        ["Cube", 7, 2],
        ["Push-T", 6, 2],
    ],
    "conformal_alphas": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30],
    "nocal_wsw": {"Push-T": 0.24, "OGB-Cube": 0.08, "Reacher": 0.48},
    "tight_budget": [
        ["Cube", 84.0, 80.0, 77.0],
        ["Push-T", 81.0, 77.0, 74.0],
        ["Macro", 60.7, 57.0, 55.0],
    ],
    "pareto": [
        ["PLDM", 1.212, 53.3],
        ["DMA", 1.230, 57.7],
        ["RM-CEM", 1.296, 61.0],
        ["Base CEM", 1.303, 63.7],
        ["Round-Trip", 1.324, 64.0],
        ["RC-aux", 1.284, 64.7],
        ["BRANQEL (Ours)", 1.357, 70.7],
    ],
}

C_BRANQEL = "#0F766E"
C_BASE = "#64748B"
C_RM = "#2563EB"
C_RCAUX = "#D97706"
C_DMA = "#7C3AED"
C_FAIL = "#DC2626"
C_OK = "#15803D"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 5.9,
    "legend.handlelength": 1.15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.42,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CLEAN_META = {"Creator": "", "Producer": "", "Author": "", "Title": ""}


def save_both(fig: plt.Figure, pdf_path: Path, prev: Path | None) -> None:
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.03, metadata=CLEAN_META)
    if prev is not None:
        fig.savefig(prev / f"{pdf_path.stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_fig4(fig_dir: Path, prev: Path | None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.36), gridspec_kw={"wspace": 0.46})

    # (a) Gate Selectivity
    ax = axes[0]
    markers = {"Push-T": "o", "OGB-Cube": "s", "Reacher": "^"}
    for env, mk in markers.items():
        g = DATA["gate_selectivity"][env]
        ax.plot([g["base"][0], g["full"][0]], [g["base"][1], g["full"][1]], ":", color="#94A3B8", lw=1.05, zorder=2)
        for k, col in [("base", C_BASE), ("noprot", C_RCAUX), ("full", C_BRANQEL)]:
            ax.scatter(g[k][0], g[k][1], color=col, marker=mk, s=42 if k == "full" else 32, zorder=5 if k == "full" else 4, edgecolors="white", lw=0.45)
    ax.annotate("Cube", xy=(1.2, 99.6), xytext=(2.0, 99.2), fontsize=6.4, color=C_BRANQEL, fontweight="bold")
    ax.annotate("Push-T", xy=(2.5, 96.4), xytext=(3.1, 91.2), fontsize=6.4, color=C_BRANQEL, fontweight="bold")
    ax.annotate("Reacher", xy=(6.5, 60.1), xytext=(2.2, 60.5), fontsize=6.3, color="#475569")
    for col, lbl in [(C_BASE, "Base"), (C_RCAUX, "No Protect"), (C_BRANQEL, "BRANQEL (Ours)")]:
        ax.scatter([], [], color=col, label=lbl, s=26)
    ax.set_xlim(0.2, 11.2)
    ax.set_ylim(55, 103.5)
    ax.set_xlabel(r"Protect FPR (%) $\downarrow$", labelpad=2)
    ax.set_ylabel(r"Change Acc. (%) $\uparrow$", labelpad=2)
    ax.set_title("(a) Gate Selectivity", pad=19)
    ax.grid(True, ls=":")
    ax.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=3,
        frameon=False,
        columnspacing=0.45,
        handletextpad=0.15,
        borderaxespad=0.1,
    )

    # (b) Module Progression
    ax = axes[1]
    x = np.arange(4)
    ax.axhline(0.0, color="#CBD5E1", lw=0.8, zorder=1)
    for lab, col, mk in [("Reacher", C_RCAUX, "^"), ("OGB-Cube", C_RM, "s"), ("Push-T", C_BRANQEL, "o")]:
        ax.plot(x, DATA["progression"][lab], "-", marker=mk, lw=1.75, ms=4.2, color=col, label=lab, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(DATA["progression"]["modes"], fontsize=6.8)
    ax.set_ylabel(r"SR Gain vs. Base (pp) $\uparrow$", labelpad=2)
    ax.set_ylim(-0.8, 13.8)
    ax.set_yticks([0, 4, 8, 12])
    ax.set_title("(b) Module Progression", pad=19)
    ax.grid(True, ls=":")
    ax.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=3,
        frameon=False,
        columnspacing=0.5,
        handletextpad=0.25,
        borderaxespad=0.1,
    )

    # (c) Episode Transitions
    ax = axes[2]
    tr = DATA["transitions"]
    xt = np.arange(len(tr))
    w = 0.35
    rec = [t[1] for t in tr]
    reg = [t[2] for t in tr]
    b1 = ax.bar(xt - w / 2, rec, w, color=C_OK, edgecolor="white", lw=0.4, label="Recovered", zorder=3)
    b2 = ax.bar(xt + w / 2, reg, w, color=C_FAIL, edgecolor="white", lw=0.4, label="Regressed", zorder=3)
    for bars, col in [(b1, C_OK), (b2, C_FAIL)]:
        for bar in bars:
            h = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h}", ha="center", va="bottom", fontsize=6.5, color=col, fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels([t[0] for t in tr], fontsize=7.1)
    ax.set_ylim(0, 31)
    ax.set_ylabel("Episodes (of 100)", labelpad=2)
    ax.set_title("(c) Episode Transitions", pad=19)
    ax.grid(axis="y", ls=":", zorder=0)
    ax.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=2,
        frameon=False,
        columnspacing=0.7,
        handletextpad=0.3,
        borderaxespad=0.1,
    )

    save_both(fig, fig_dir / "fig4_mechanism_change_protect_and_ranking.pdf", prev)


def plot_fig5(fig_dir: Path, prev: Path | None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.36), gridspec_kw={"wspace": 0.46})

    # (a) Swap Certificate
    ax = axes[0]
    al = DATA["conformal_alphas"]
    ax.plot([0.0, 0.32], [0.0, 0.32], "--", color="#475569", lw=1.15, label="Bound", zorder=2)
    ax.plot(al, [0.0] * len(al), "-o", color=C_BRANQEL, lw=1.8, ms=3.8, label="BRANQEL (Ours)", zorder=4)
    ann_pos = {
        "Reacher": (0.118, 0.465),
        "Push-T": (0.045, 0.275),
        "OGB-Cube": (0.118, 0.065),
    }
    for lab, col in [("Reacher", C_RCAUX), ("Push-T", C_BRANQEL), ("OGB-Cube", C_RM)]:
        yv = DATA["nocal_wsw"][lab]
        ax.scatter([0.10], [yv], marker="x", s=46, lw=1.8, color=col, zorder=5)
        ax.annotate(f"{lab} ({int(yv*100)}%)", xy=(0.10, yv), xytext=ann_pos[lab], fontsize=6.1, color=col, fontweight="bold")
    ax.scatter([], [], marker="x", s=38, lw=1.6, color="#334155", label="w/o CSC")
    ax.set_xlim(0.0, 0.32)
    ax.set_ylim(-0.035, 0.54)
    ax.set_xlabel(r"Target Risk $\alpha$", labelpad=2)
    ax.set_ylabel(r"Wrong-Swap Risk $\downarrow$", labelpad=2)
    ax.set_title("(a) Swap Certificate", pad=19)
    ax.grid(True, ls=":")
    ax.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=3,
        frameon=False,
        columnspacing=0.35,
        handletextpad=0.18,
        borderaxespad=0.1,
    )

    # (b) Tight-Budget Success
    ax = axes[1]
    tb = DATA["tight_budget"]
    xb = np.arange(len(tb))
    wb = 0.25
    bars_ours = ax.bar(xb - wb, [r[1] for r in tb], wb, color=C_BRANQEL, edgecolor="white", lw=0.4, label="BRANQEL (Ours)", zorder=3)
    ax.bar(xb, [r[2] for r in tb], wb, color=C_RCAUX, edgecolor="white", lw=0.4, label="RC-aux", zorder=3)
    ax.bar(xb + wb, [r[3] for r in tb], wb, color=C_BASE, edgecolor="white", lw=0.4, label="Base", zorder=3)
    for bar in bars_ours:
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.7, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_BRANQEL, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in tb], fontsize=7.3)
    ax.set_ylim(48, 89.5)
    ax.set_yticks([50, 60, 70, 80])
    ax.set_ylabel(r"Success Rate (%) $\uparrow$", labelpad=2)
    ax.set_title("(b) Tight-Budget Success", pad=19)
    ax.grid(axis="y", ls=":", zorder=0)
    ax.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=3,
        frameon=False,
        columnspacing=0.35,
        handletextpad=0.18,
        borderaxespad=0.1,
    )

    # (c) Latency Frontier
    ax = axes[2]
    p_offsets = {
        "PLDM": (0.005, 0.2, "left"),
        "DMA": (0.005, -0.4, "left"),
        "RM-CEM": (-0.005, -0.9, "right"),
        "Base CEM": (-0.006, -1.1, "right"),
        "Round-Trip": (0.0, 1.5, "center"),
        "RC-aux": (-0.005, 0.9, "right"),
        "BRANQEL (Ours)": (-0.006, 0.5, "right"),
    }
    for name, tx, sy in DATA["pareto"]:
        is_ours = "Ours" in name
        ax.scatter(
            [tx],
            [sy],
            color=C_BRANQEL if is_ours else C_BASE,
            marker="*" if is_ours else "o",
            s=95 if is_ours else 28,
            zorder=5 if is_ours else 3,
            edgecolors="white",
            lw=0.4,
        )
        dx, dy, ha = p_offsets[name]
        ax.text(
            tx + dx,
            sy + dy,
            name,
            fontsize=6.3 if is_ours else 5.9,
            fontweight="bold" if is_ours else "normal",
            color=C_BRANQEL if is_ours else "#334155",
            ha=ha,
            va="center",
        )
    ax.scatter([], [], color=C_BASE, marker="o", s=24, label="Baselines")
    ax.scatter([], [], color=C_BRANQEL, marker="*", s=65, label="BRANQEL (Ours)")
    ax.set_xlim(1.20, 1.38)
    ax.set_ylim(51.5, 73.5)
    ax.set_xlabel(r"Episode Time (s) $\downarrow$", labelpad=2)
    ax.set_ylabel(r"Macro SR (%) $\uparrow$", labelpad=2)
    ax.set_title("(c) Latency Frontier", pad=19)
    ax.grid(True, ls=":")
    ax.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=2,
        frameon=False,
        columnspacing=0.5,
        handletextpad=0.22,
        borderaxespad=0.1,
    )

    save_both(fig, fig_dir / "fig5_conformal_certificate_and_pareto.pdf", prev)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regenerate BRANQEL mechanistic and conformal statistical PDF figures.")
    ap.add_argument("--fig-dir", default="./paper/figures", help="Target directory for output PDF figures.")
    ap.add_argument("--preview-dir", default="", help="Optional directory for 300-DPI PNG previews.")
    args = ap.parse_args()
    fdir = Path(args.fig_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    prev = Path(args.preview_dir) if args.preview_dir else None
    if prev is not None:
        prev.mkdir(parents=True, exist_ok=True)
    plot_fig4(fdir, prev)
    plot_fig5(fdir, prev)
    print(f"Saved statistical PDF figures to {fdir}")
