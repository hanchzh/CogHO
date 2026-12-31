#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot R* against context length, one series per (model, device)."""
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def load_all():
    series = {}
    for f in glob.glob(os.path.join(OUT, "**", "kv_*.csv"), recursive=True):
        base = os.path.basename(f)
        m = re.search(r"Qwen2\.5-([0-9.]+B)", base)
        model = m.group(1) if m else base
        dev = "GPU" if (os.sep + "cuda" + os.sep) in f else "CPU"
        key = (model, dev)
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                series.setdefault(key, []).append(
                    (int(r["tokens"]), float(r["R_star_mbps"])))
    for k in series:
        series[k] = sorted(set(series[k]))
    return series


def main():
    s = load_all()
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    colours = {"0.5B": "#c1594b", "1.5B": "#4a6fa5"}
    for (model, dev), pts in sorted(s.items()):
        ls = "-" if dev == "GPU" else "--"
        mk = "o" if dev == "GPU" else "s"
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                mk + ls, color=colours.get(model, "#666"), lw=1.5, ms=4,
                label=f"{model} {dev}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel(r"$R^\star=s_\kappa/t^{re}$ (Mbps)")
    ax.set_title("GPU raises the threshold by 10-30x; both devices\n"
                 "then flatten (and fall above 3k)", fontsize=7.4)
    ax.legend(frameon=False, fontsize=5.6, loc="lower left", ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "fig_kv_rstar." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_kv_rstar.pdf/png")
    for k in sorted(s):
        print(" ", k, " ".join(f"{p[0]}:{p[1]:.0f}" for p in s[k]))


if __name__ == "__main__":
    main()
