#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E4 -- what sharing does to the feasibility criterion.

WHY THIS EXISTS
---------------
Sec. V is a single-agent result.  A paper that claims to be about "IoT systems"
has to say what happens when N agents share one rate budget, and the answer is
not obvious:

  * Feasibility is a THRESHOLD, not a rate.  Beyond R^ho, extra bandwidth buys
    exactly nothing; below it, the agent is infeasible -- there is no partial
    credit.  (This is the same observation as the k=1 saturation, one level up.)

  * Therefore an equal split is structurally poor: it gives bandwidth to agents
    that cannot use it and starves agents that need it.  A need-aware greedy
    allocation serves strictly more agents from the same total.

  * This inefficiency exists BECAUSE the local fallback is often absent.  If
    every agent could rebuild, a starved agent would degrade gracefully instead
    of failing; the harshness is a consequence of the collapse.

The script measures the gap between equal-split and need-aware allocation over
agent populations that differ in their safety class (and hence in how many
bytes they must carry).

Evidence grade: computation over the measured coverage matrix.  Not a network
simulation -- no MAC layer, no interference, no mobility between agents.
"""

import argparse
import csv
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e0"))
import e0_calib as E  # noqa: E402

A_TX = 0.94
TAU_HO = 2.0
GCYCLE_PER_MB = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epsilons", default="0.05,0.15,0.30")
    ap.add_argument("--n-agents", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    base = os.path.join(HERE, "..", "e0", "out")
    p, d = {}, {}
    with open(os.path.join(base, "calibration.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p[row["unit"]] = {q: float(row[q]) for q in ("q1", "q2", "q3", "q4")}
    with open(os.path.join(base, "accuracy_table.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[row["unit"]] = {q: float(row.get("drop_" + q, 0.0))
                              for q in ("q1", "q2", "q3", "q4")}

    units = [k for k in E.UNIT_KEYS if k in p]
    size = {k: E.UNITS[k]["size"] for k in units}
    v_full = E.value(p, d, units)[0]

    # ---- per-class requirement -----------------------------------------
    need = {}
    for eps in [float(x) for x in args.epsilons.split(",")]:
        floor = (1 - eps) * v_full
        best = float("inf")
        for r in range(len(units) + 1):
            for combo in itertools.combinations(units, r):
                b = sum(size[k] for k in combo)
                if b >= best:
                    continue
                if E.value(p, d, list(combo))[0] >= floor - 1e-12:
                    best = b
        r_ho = A_TX * best * 8.0 / (TAU_HO * 1e6)      # Mbps
        need[eps] = r_ho
        print(f"eps={eps:4.2f}  required {best/1e6:6.3f} MB  "
              f"-> R_ho = {r_ho:6.2f} Mbps")

    classes = list(need)
    rng = np.random.default_rng(args.seed)
    pop = rng.choice(classes, size=args.n_agents)
    req = np.array([need[c] for c in pop])
    print(f"\npopulation of {args.n_agents}: "
          + ", ".join(f"{sum(pop==c)} at eps={c}" for c in classes))

    # ---- sweep the total budget ----------------------------------------
    # Equal split needs N * max(req) before the weakest agent clears its
    # threshold, so the sweep must reach that or the comparison is truncated.
    totals = np.linspace(0, args.n_agents * req.max() * 1.15, 240)
    eq_served, gr_served = [], []
    for Rtot in totals:
        # equal split: every agent gets the same share
        share = Rtot / len(req)
        eq_served.append(int((share >= req - 1e-12).sum()))
        # need-aware: fund the cheapest requirements first (knapsack by size)
        budget, served = Rtot, 0
        for r_ in np.sort(req):
            if r_ <= budget + 1e-12:
                budget -= r_
                served += 1
            else:
                break
        gr_served.append(served)

    eq = np.array(eq_served) / len(req)
    gr = np.array(gr_served) / len(req)

    # how much more budget does equal split need to serve everyone?
    full = len(req)
    def budget_for(curve):
        i = int(np.argmax(curve >= 0.999))
        return totals[i] if curve.max() >= 0.999 else float("nan")
    b_eq, b_gr = budget_for(eq), budget_for(gr)
    print(f"\nbudget to serve all {full} agents")
    print(f"  equal split : {b_eq:7.2f} Mbps")
    print(f"  need-aware  : {b_gr:7.2f} Mbps")
    if np.isfinite(b_eq) and np.isfinite(b_gr) and b_gr > 0:
        print(f"  equal split wastes {100*(b_eq/b_gr - 1):.0f}% more bandwidth")

    # heterogeneity is what drives the gap: report the spread
    print(f"\nR_ho spread across the population: "
          f"{req.min():.2f} - {req.max():.2f} Mbps "
          f"({req.max()/max(req.min(),1e-9):.1f}x)")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "multiagent.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["R_total_mbps", "equal_share_served", "need_aware_served"])
        for t, a, b in zip(totals, eq, gr):
            w.writerow([f"{t:.3f}", f"{a:.4f}", f"{b:.4f}"])

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(totals, eq, color="#c1594b", lw=1.6, label="equal split")
    ax.plot(totals, gr, color="#4a6fa5", lw=1.6, label="need-aware")
    ax.set_xlabel("total rate budget (Mbps)")
    ax.set_ylabel("fraction of agents feasible")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")
    ax.text(0.03, 0.93,
            f"{args.n_agents} agents, $\\varepsilon\\in\\{{{args.epsilons}\\}}$",
            transform=ax.transAxes, fontsize=5.8, color="#333333")
    ax.set_title("feasibility is a threshold, so fair sharing is not efficient",
                 fontsize=7.8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_e4_multiagent." + ext),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}\\multiagent.csv, fig_e4_multiagent.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
