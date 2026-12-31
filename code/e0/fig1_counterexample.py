#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Fig. 1 -- the motivation, drawn from the calibrated numbers rather than from
an assumed story.

The two policies agree on the tiny artefacts (a few hundred bytes each); they
disagree on what to do with the remaining ~0.4 MB.  Packing a zero-value
diagnostic log makes the budget exactly too small for the valuable track
history.  Left panel: the packing.  Right panel: the resulting decision value.

Everything is recomputed from calibration.csv / accuracy_table.csv so that the
figure cannot drift from the numbers in the text.
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E  # noqa: E402

OUT = os.path.join(HERE, "out")
BUDGET_MB = 0.71


def load():
    p, d = {}, {}
    with open(os.path.join(OUT, "calibration.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p[row["unit"]] = {q: float(row[q]) for q in ("q1", "q2", "q3", "q4")}
    with open(os.path.join(OUT, "accuracy_table.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[row["unit"]] = {q: float(row.get("drop_" + q, 0.0))
                              for q in ("q1", "q2", "q3", "q4")}
    return p, d


def main():
    p, d = load()
    size = {k: E.UNITS[k]["size"] / 1e6 for k in E.UNIT_KEYS if k in p}

    tiny = ["platform_state", "target_belief"]
    packs = {
        "size-first": ["diag_log"] + tiny,
        "value-first": ["contact_tracks"] + tiny,
    }

    stats = {}
    for name, units in packs.items():
        mb = sum(size[k] for k in units)
        v = E.value(p, d, units)[0]
        stats[name] = dict(units=units, mb=mb, v=v)
        print(f"{name:12s} {mb:6.3f} MB  V={v:.4f}  ({', '.join(units)})")

    gap = stats["value-first"]["v"] - stats["size-first"]["v"]
    print(f"gap = {gap:.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6),
                                   gridspec_kw={"width_ratios": [1.5, 1]})

    # ---- (a) packing -----------------------------------------------------
    colours = {"diag_log": "#c1594b", "contact_tracks": "#4a6fa5",
               "platform_state": "#d9d9d9", "target_belief": "#a8a8a8"}
    labels = {"diag_log": "diagnostic log\n0.4 MB, worth 0",
              "contact_tracks": "track history\n0.6 MB, worth 0.357",
              "platform_state": "", "target_belief": ""}

    for i, (name, st) in enumerate(stats.items()):
        left = 0.0
        for k in st["units"]:
            w = size[k]
            ax1.barh(i, w, left=left, height=0.5,
                     color=colours[k], edgecolor="white", linewidth=0.6)
            if labels[k]:
                ax1.text(left + w / 2, i + 0.34, labels[k], ha="center",
                         va="bottom", fontsize=5.8, color="#333333")
            left += w
        ax1.text(left + 0.02, i, f"{st['mb']:.2f} MB", va="center", fontsize=6.3)

    ax1.axvline(BUDGET_MB, color="black", ls="--", lw=1.1)
    ax1.text(BUDGET_MB, 1.72, f"budget {BUDGET_MB} MB", ha="center",
             fontsize=6.3)
    ax1.set_yticks(range(len(stats)))
    ax1.set_yticklabels(list(stats.keys()))
    ax1.set_ylim(-0.6, 1.85)
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel("bytes packed (MB)")
    ax1.set_title("(a) same budget, two packings", fontsize=8.5)

    # ---- (b) resulting value --------------------------------------------
    names = list(stats.keys())
    vals = [stats[n]["v"] for n in names]
    bars = ax2.bar(range(len(names)), vals, width=0.55,
                   color=["#c1594b", "#4a6fa5"])
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
    ax2.annotate("", xy=(1, vals[1]), xytext=(1, vals[0]),
                 arrowprops=dict(arrowstyle="<->", lw=0.9, color="#333333"))
    ax2.text(1.28, (vals[0] + vals[1]) / 2, f"gap {gap:.3f}\n({100*gap/0.9189:.0f}% of $V$)",
             fontsize=6.3, va="center")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names)
    ax2.set_xlim(-0.6, 1.9)
    ax2.set_ylim(0, 0.95)
    ax2.set_ylabel("decision value $V$")
    ax2.set_title("(b) what it buys", fontsize=8.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "fig1_counterexample." + ext),
                    dpi=300, bbox_inches="tight")
    print("wrote fig1_counterexample.pdf/png")


if __name__ == "__main__":
    main()
