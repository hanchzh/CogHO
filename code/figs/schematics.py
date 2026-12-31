#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Schematic figures (Fig. 2, 3, 4, 7).  These carry no data -- they are diagrams
-- generated programmatically so they stay editable and their labels stay
consistent with the text.  Vector PDF out, 300 dpi PNG preview.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "e0", "out")

plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
BLUE = "#4a6fa5"
RED = "#c1594b"
GREY = "#7a7a7a"
GREEN = "#5b8c5a"
LIGHT = "#dce6f2"


def box(ax, x, y, w, h, text, fc="white", ec=GREY, fs=6.5, bold=False, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", zorder=3)
    return (x + w / 2, y + h / 2)


def arrow(ax, p, q, color=GREY, lw=1.0, ls="-", rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def finish(fig, name, ylim=(0, 6)):
    ax = fig.axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(*ylim)
    ax.axis("off")
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout(pad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Fig. 2 (4C)
def fig2():
    """Agent state controls the three conventional resource pools."""
    fig, ax = plt.subplots(figsize=(6.4, 3.05))
    xs = [0.35, 3.65, 6.95]
    w, h, y = 2.7, 1.30, 0.55
    labels = ["$C_1$ communication\n(bandwidth)",
              "$C_2$ computation\n(cycles)",
              "$C_3$ caching\n(bytes)"]
    for x, lab in zip(xs, labels):
        box(ax, x, y, w, h, lab, fc="#f2f2f2", ec="#666666",
            fs=12.8, lw=1.2)

    cx, cy, cw, ch = 1.85, 3.50, 6.3, 1.25
    box(ax, cx, cy, cw, ch,
        "$C_4$ cognition (state)\ncontrol, not a fourth pool",
        fc="#e8f0fa", ec="#2f5597", fs=13.0, lw=1.5)

    bus_y = 2.95
    left = xs[0] + w / 2
    right = xs[-1] + w / 2
    ax.plot([left, right], [bus_y, bus_y], color="#2f5597", lw=1.3, zorder=2)
    arrow(ax, (5.0, cy), (5.0, bus_y), color="#2f5597", lw=1.3)
    for x in xs:
        xc = x + w / 2
        arrow(ax, (xc, bus_y), (xc, y + h + 0.02), color="#2f5597", lw=1.1)
    ax.text(5.85, 3.18, "decides allocation", ha="left", va="bottom",
            fontsize=9.4, color="#2f5597", style="italic")

    px, py, pw, ph = 8.32, 4.00, 1.55, 0.62
    ax.add_patch(FancyBboxPatch((px, py), pw, ph,
                                boxstyle="round,pad=0.015,rounding_size=0.12",
                                lw=0.9, ec=RED, fc="white",
                                linestyle=(0, (2, 1.5)), zorder=3))
    ax.text(px + pw / 2, py + ph / 2, "may be\nirreplaceable",
            ha="center", va="center", fontsize=8.3, color=RED,
            style="italic", zorder=4)
    ax.plot([cx + cw, px], [py + ph / 2, py + ph / 2],
            color=RED, lw=0.8, ls=(0, (2, 2)), zorder=2)

    ax.text(5.0, 0.20, "three conventional resource pools",
            ha="center", va="bottom", fontsize=9.2, color="#555555")
    finish(fig, "fig2_4c", ylim=(0, 5))


# ------------------------------------------------------- Fig. 3 (system model)
def fig3():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))

    box(ax, 0.05, 2.15, 1.95, 1.7, "state units\n$\\mathcal{K}$ ($R$/$T$/$D$)", fs=6.0)

    box(ax, 3.2, 3.55, 3.9, 1.15,
        "carry  $t^{tx}=s(\\mathcal{S})/R$\n"
        "bounded by dwell $\\tau^{ho}$", fs=5.7, ec=BLUE, fc="#eaf0f8")
    box(ax, 3.2, 1.25, 3.9, 1.15,
        "rebuild  $t^{re}=c^{re}(\\bar{\\mathcal{S}})/f_a$\n"
        "bounded by $T^{\\mathrm{dl}}-t^{inf}$", fs=5.7, ec=RED, fc="#fbeceb")

    arrow(ax, (2.0, 3.25), (3.2, 4.12), color=BLUE, lw=1.1)
    arrow(ax, (2.0, 2.75), (3.2, 1.82), color=RED, lw=1.1)

    box(ax, 7.6, 2.35, 2.3, 1.3, "usable\n$\\mathcal{U}(\\mathcal{S})$", fs=6.0,
        bold=True)
    arrow(ax, (7.1, 4.12), (7.6, 3.3), color=GREY, lw=1.0)
    arrow(ax, (7.1, 1.82), (7.6, 2.7), color=GREY, lw=1.0)

    ax.text(5.0, 0.55,
            "they run concurrently: ready at $\\max\\{t^{tx},t^{re}\\}+t^{inf}$, not at their sum",
            ha="center", fontsize=5.5)

    arrow(ax, (3.6, 5.5), (6.6, 5.5), color=GREY, lw=1.0)
    ax.text(5.1, 5.05, "handover: node $n\\to n'$, dwell $\\tau^{ho}$",
            ha="center", fontsize=5.4, color=GREY)

    finish(fig, "fig3_system")


# --------------------------------------------------------- Fig. 4 (taxonomy)
def fig4():
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    c = box(ax, 0.2, 2.3, 2.1, 1.4, "state artefact\n$\\kappa$, size $s_\\kappa$", fs=6.2)

    rows = [
        (4.35, BLUE, "re-computable ($R$)",
         "raw data still on board\nrebuild cost $c^{re}_\\kappa$"),
        (2.55, GREEN, "transfer-only ($T$)",
         "raw observations gone\ncannot be rebuilt at any cost"),
        (0.75, GREY, "dual ($D$)",
         "both routes available\nrebuild is lossy"),
    ]
    for y, col, title, sub in rows:
        box(ax, 4.6, y, 2.95, 1.35, title, ec=col, fc="white", fs=5.6, bold=True)
        ax.text(7.72, y + 0.67, sub, fontsize=5.4, va="center", color="#333333")
        arrow(ax, (2.3, 3.0), (4.6, y + 0.67), color=col, lw=1.0)

    ax.text(5.0, 0.25,
            "only $T$ is lost when not carried; $R$ and $D$ are rebuilt",
            ha="center", fontsize=5.6, color="#333333")
    finish(fig, "fig4_taxonomy")


# ------------------------------------------------------- Fig. 7 (decision flow)
def fig7():
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    box(ax, 2.45, 5.05, 5.1, 0.8, "policy: capability floor $(1-\\varepsilon)\\bar V$",
        fs=6.0)
    box(ax, 2.45, 3.85, 5.1, 0.8,
        "minimal set $\\mathcal{S}^\\star_\\varepsilon$ (min bytes meeting floor)",
        fs=5.8)
    box(ax, 2.45, 2.65, 5.1, 0.8,
        "does $\\mathcal{S}^\\star_\\varepsilon$ contain transfer-only state?",
        fs=5.8, ec=RED, lw=1.2)

    arrow(ax, (5.0, 5.05), (5.0, 4.65))
    arrow(ax, (5.0, 3.85), (5.0, 3.45))

    box(ax, 0.25, 1.45, 3.5, 0.9, "YES: local plan does not exist\n"
        "only $R\\geq R^{ho}$ remains", fs=5.6, ec=RED, fc="#fbeceb")
    box(ax, 6.25, 1.45, 3.5, 0.9, "NO: local plan exists\n"
        "$R\\geq R^{ho}$ and $f_a\\geq F^{lo}$", fs=5.6, ec=BLUE, fc="#eaf0f8")

    arrow(ax, (3.9, 2.65), (2.0, 2.35), color=RED, lw=1.1)
    arrow(ax, (6.1, 2.65), (8.0, 2.35), color=BLUE, lw=1.1)

    box(ax, 3.1, 0.15, 3.8, 0.8, "carry $\\mathcal{S}^\\star_\\varepsilon$ within "
        "the dwell", fs=5.8)
    arrow(ax, (2.0, 1.45), (4.2, 0.95), color=RED, lw=1.0)
    arrow(ax, (8.0, 1.45), (5.8, 0.95), color=BLUE, lw=1.0)
    finish(fig, "fig7_flow")


if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
    fig7()
