# -*- coding: utf-8 -*-
"""Plot the weight-sensitivity curve from the sweep CSV."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = r"D:\新建文件夹\e1\out\weight_sweep.csv"
OUT = r"D:\新建文件夹\e0\out\fig_weight_sweep"

rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
eps = [float(r["eps"]) for r in rows]
fr = [100 * float(r["fraction_collapse_holds"]) for r in rows]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.plot(eps, fr, "o-", color="#4a6fa5", lw=1.6, ms=3.5)
ax.axvspan(0, 0.20, color="#4a6fa5", alpha=0.07)
ax.text(0.10, 45, "realistic\nsafety levels", ha="center", fontsize=6.0,
        color="#4a6fa5")
ax.set_xlabel(r"tolerated loss $\varepsilon$")
ax.set_ylabel("weightings where the\nlocal plan is absent (%)")
ax.set_ylim(0, 105)
ax.set_title("500 random query weightings: the collapse is\n"
             "not an artefact of our design choice", fontsize=7.2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT + "." + ext, dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", OUT + ".pdf")
