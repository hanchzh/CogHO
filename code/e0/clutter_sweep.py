#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Validity domain of value-based selection.

WHY THIS EXPERIMENT EXISTS
--------------------------
On the measured Puget Sound state there is no clutter: 7 artefacts, two of them
worthless.  Under a tight budget the two heuristics therefore coincide, and the
honest reading is "value-first is not universally better".

But a real edge agent does not carry 7 artefacts.  It accumulates auxiliary
state -- logs, telemetry, caches, checkpoints -- that costs bytes and buys
nothing.  That is the regime where ranking by size actually fails, because
size-first packs the small worthless things first and the budget is gone before
it reaches the one artefact that matters.

This script does NOT touch the measured p matrix.  It adds CONTROLLED clutter
(zero value by construction: recomputable, cheap to rebuild) and sweeps its
amount and size, to answer one question quantitatively:

    How much auxiliary state must an agent carry before selecting by value
    beats selecting by size, and by how much?

That is a sensitivity study of the mechanism, and it is reported as such --
never as a measurement of the real system.

Usage:
    python clutter_sweep.py
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E  # noqa: E402

KB = 1024.0


def load_matrices():
    p, d = {}, {}
    with open(os.path.join(HERE, "out", "calibration.csv"), encoding="utf-8") as f:
        rd = csv.DictReader(f)
        qkeys = [c for c in rd.fieldnames if c.startswith("q")]
        for row in rd:
            p[row["unit"]] = {q: float(row[q]) for q in qkeys}
    with open(os.path.join(HERE, "out", "accuracy_table.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[row["unit"]] = {q: float(row.get("drop_" + q, 0.0)) for q in qkeys}
    return p, d, qkeys


def V(p, d, active):
    return E.value(p, d, active)[0]


def greedy(keys, score, budget, size_of):
    used, chosen = 0.0, []
    for k in sorted(keys, key=score):
        s = size_of(k)
        if used + s <= budget + 1e-12:
            chosen.append(k)
            used += s
    return chosen


def bytes_for_target(keys, order, p, d, target, size_of, cap=1e9):
    """Smallest budget at which `order`-greedy reaches `target` V."""
    used, acc = 0.0, []
    if V(p, d, []) >= target:
        return 0.0
    for k in order:
        acc.append(k)
        used += size_of(k)
        if V(p, d, acc) >= target:
            return used
    return float("nan")


def main():
    p, d, qkeys = load_matrices()
    real = [k for k in E.UNIT_KEYS if k in p]
    size_real = {k: E.UNITS[k]["size"] / 1e6 for k in real}
    v_full = V(p, d, real)

    def run(n_extra, clutter_mb):
        keys = list(real)
        size_of = dict(size_real)
        pp = {k: dict(v) for k, v in p.items()}
        dd = {k: dict(v) for k, v in d.items()}
        for i in range(n_extra):
            name = f"aux{i}"
            keys.append(name)
            size_of[name] = clutter_mb
            # zero value by construction: recomputable, cheap, covers no query
            pp[name] = {q: 0.0 for q in qkeys}
            dd[name] = {q: 0.0 for q in qkeys}
        dens = {k: V(pp, dd, keys) - V(pp, dd, [x for x in keys if x != k])
                for k in keys}
        dens = {k: dens[k] / max(size_of[k], 1e-12) for k in keys}

        # The operating regime that matters: budgets at which the state does
        # NOT all fit.  Full state here includes the clutter.
        total = sum(size_of.values())
        budgets = np.linspace(0.02 * total, 0.95 * total, 40)

        gaps = []
        for B in budgets:
            kv = greedy(keys, lambda k: -dens[k], B, size_of.__getitem__)
            ks = greedy(keys, lambda k: size_of[k], B, size_of.__getitem__)
            gaps.append(V(pp, dd, kv) - V(pp, dd, ks))
        gaps = np.array(gaps)

        # deployment metric: bytes needed to hold 90% of full capability
        tgt = 0.90 * v_full
        order_v = sorted(keys, key=lambda k: -dens[k])
        order_s = sorted(keys, key=lambda k: size_of[k])
        b_v = bytes_for_target(keys, order_v, pp, dd, tgt, size_of.__getitem__)
        b_s = bytes_for_target(keys, order_s, pp, dd, tgt, size_of.__getitem__)
        return dict(n=n_extra, c=clutter_mb, mean_gap=float(gaps.mean()),
                    max_gap=float(gaps.max()),
                    b_v=b_v, b_s=b_s, ratio=(b_s / b_v if b_v > 0 else np.nan))

    rows = []
    for c in (0.05, 0.2, 1.0):
        for n in (0, 5, 10, 20, 40, 80):
            r = run(n, c)
            rows.append(r)
            print(f"clutter {c:4.2f} MB x {n:3d}   "
                  f"mean gap {r['mean_gap']:6.3f}  max {r['max_gap']:6.3f}   "
                  f"bytes@90%: value {r['b_v']:6.3f}  size {r['b_s']:6.3f} MB "
                  f"({r['ratio']:4.2f}x)")

    # ---- where does it become material? ---------------------------------
    print("\n[deployment reading] bytes needed to hold 90% of full capability")
    print(f"{'clutter':>10s}{'n':>5s}{'value-first':>14s}{'size-first':>13s}"
          f"{'penalty':>10s}")
    for r in rows:
        print(f"{r['c']:10.2f}{r['n']:5d}{r['b_v']:14.3f}{r['b_s']:13.3f}"
              f"{r['ratio']:9.2f}x")

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    cols = {0.05: "#4a6fa5", 0.2: "#c1594b", 1.0: "#5b8c5a"}
    for c in (0.05, 0.2, 1.0):
        sub = [r for r in rows if r["c"] == c]
        ax1.plot([r["n"] for r in sub], [r["max_gap"] for r in sub],
                 "o-", color=cols[c], lw=1.5, ms=3.5,
                 label=f"aux unit {c*1000:.0f} KB")
        ax2.plot([r["n"] for r in sub], [r["ratio"] for r in sub],
                 "o-", color=cols[c], lw=1.5, ms=3.5,
                 label=f"aux unit {c*1000:.0f} KB")
    ax1.axhline(0, color="#cccccc", lw=0.7)
    ax1.set_xlabel("number of auxiliary artefacts")
    ax1.set_ylabel("worst-case value gap\n(value-first $-$ size-first)")
    ax1.set_title("(a) the gap opens as clutter accumulates", fontsize=9)
    ax1.legend(frameon=False, fontsize=6.5)

    ax2.axhline(1.0, color="#cccccc", lw=0.7, ls="--")
    ax2.set_xlabel("number of auxiliary artefacts")
    ax2.set_ylabel("bytes needed to hold 90% capability\n(size-first / value-first)")
    ax2.set_title("(b) deployment reading", fontsize=9)
    ax2.legend(frameon=False, fontsize=6.5)

    fig.tight_layout()
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "fig_clutter_sweep." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {out}\\fig_clutter_sweep.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
