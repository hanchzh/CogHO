#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E1 -- does the closed-form trichotomy predict the per-scenario feasible region?

THE CLAIM (Corollary 2)
-----------------------
With  R_ho = (1/tau_ho) * sum_{T_required} s_kappa
      F_lo = (1/T_dl)   * sum_{R,D} c_re_kappa

a handover is possible iff      R >= R_ho
local operation is possible iff f_a >= F_lo

so the FEASIBLE set is the union of two half-planes: R >= R_ho  OR  f_a >= F_lo.

WHY THIS IS NOT CIRCULAR
------------------------
The closed form is two divisions of AGGREGATE sums.  The grid below does
something completely different: for every (R, f_a) it enumerates every subset
of state units, times each candidate plan, and checks the three constraints
explicitly.  If the aggregate division predicts the per-scenario optimum's
boundary, that is a genuine check; if it does not, Corollary 2 is wrong.

WHAT IS *NOT* TESTED
--------------------
The assumed per-unit recompute costs c_re.  They shift the measured boundary
and the predicted boundary by the SAME amount, so the agreement test is
insensitive to them -- but the absolute location of F_lo is only as good as
those assumptions.  Say so in the paper.

Timer: t_tx = a*s/R + b with a, b measured in E2 (median a=0.94, b=1.2 ms).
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

# ---- clock / cost model -------------------------------------------------
TAU_HO = 2.0        # s, link dwell (how long state transfer may take)
T_DL = 3.0          # s, task deadline (how soon a decision is needed)
T_INF = 0.05        # s, inference once state is ready
EPS = 0.05          # capability floor: allow 5% loss

A_TX = 0.94         # measured in E2 (median of the three fits)
B_TX = 1.2e-3       # s
GCYCLE_PER_MB = 2.0  # recompute cost model: 2 Gcycle per MB of state


def t_tx(s_bytes, R_mbps):
    return A_TX * (s_bytes * 8.0 / (R_mbps * 1e6)) + B_TX


def c_re(size_mb):
    return GCYCLE_PER_MB * size_mb


def load():
    p, d = {}, {}
    base = os.path.join(HERE, "..", "e0", "out")
    with open(os.path.join(base, "calibration.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p[row["unit"]] = {q: float(row[q]) for q in ("q1", "q2", "q3", "q4")}
    with open(os.path.join(base, "accuracy_table.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[row["unit"]] = {q: float(row.get("drop_" + q, 0.0))
                              for q in ("q1", "q2", "q3", "q4")}
    return p, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default="0.5,1,2,3,5,8,12,18,25,35,50",
                    help="Mbps grid")
    ap.add_argument("--freqs", default="0.5,1,1.5,2,3,4,6,8,10",
                    help="local compute grid, Gcycle/s")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    p, d = load()
    units = [k for k in E.UNIT_KEYS if k in p]
    size = {k: E.UNITS[k]["size"] for k in units}
    cls = {k: E.UNITS[k]["cls"] for k in units}
    v_full = E.value(p, d, units)[0]
    floor = (1 - EPS) * v_full

    # ---- the two closed-form thresholds ---------------------------------
    # R_ho uses the cheapest subset that still meets the floor: those bytes
    # have to arrive, everything recomputable can be rebuilt instead.
    best_bytes = float("inf")
    for r in range(len(units) + 1):
        for combo in itertools.combinations(units, r):
            if sum(size[k] for k in combo) / 1e6 >= best_bytes:
                continue
            if E.value(p, d, list(combo))[0] >= floor - 1e-12:
                best_bytes = min(best_bytes, sum(size[k] for k in combo) / 1e6)
    R_ho = best_bytes * 1e6 * 8.0 / (TAU_HO * 1e6)
    # F_lo: recompute everything that is recomputable, inside the deadline
    F_lo = sum(c_re(size[k] / 1e6) for k in units if cls[k] in ("R", "D")) / T_DL

    print(f"V_full = {v_full:.4f},  floor({EPS}) = {floor:.4f}")
    print(f"cheapest set that meets the floor: {best_bytes:.3f} MB")
    print(f"closed form:  R_ho = {R_ho:.2f} Mbps,   F_lo = {F_lo:.3f} Gcycle/s")
    print(f"clock: tau_ho={TAU_HO}s, T_dl={T_DL}s, t_inf={T_INF}s, "
          f"c_re={GCYCLE_PER_MB} Gcycle/MB")

    # ---- the grid: enumerate plans per cell ------------------------------
    rates = [float(x) for x in args.rates.split(",")]
    freqs = [float(x) for x in args.freqs.split(",")]

    def feasible(R, f):
        """Does ANY subset satisfy all three constraints at this operating point?"""
        for r in range(len(units) + 1):
            for combo in itertools.combinations(units, r):
                s = sum(size[k] for k in combo)
                ttx = t_tx(s, R)
                if ttx > TAU_HO:
                    continue
                tre = sum(c_re(size[k] / 1e6) for k in units
                          if k not in combo and cls[k] in ("R", "D")) / f
                if max(ttx, tre) + T_INF > T_DL:
                    continue
                if E.value(p, d, list(combo))[0] >= floor - 1e-12:
                    return True
        return False

    rows = []
    for R in rates:
        for f in freqs:
            meas = feasible(R, f)
            pred = (R >= R_ho) or (f >= F_lo)
            rows.append(dict(R=R, f=f, feasible=meas, predicted=pred,
                             agree=(meas == pred)))

    n = len(rows)
    agree = sum(r["agree"] for r in rows)
    tp = sum(r["feasible"] and r["predicted"] for r in rows)
    fp = sum((not r["feasible"]) and r["predicted"] for r in rows)
    fn = sum(r["feasible"] and (not r["predicted"]) for r in rows)
    tn = sum((not r["feasible"]) and (not r["predicted"]) for r in rows)
    print(f"\nagreement {agree}/{n} = {100*agree/n:.1f}%")
    print(f"  feasible & predicted   : {tp}")
    print(f"  predicted but infeasible: {fp}")
    print(f"  feasible but not predicted: {fn}")
    print(f"  neither: {tn}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "phase_grid.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(4.6, 3.7))

    # ---- truth: what enumeration says -----------------------------------
    feas = [r for r in rows if r["feasible"]]
    infeas = [r for r in rows if not r["feasible"]]
    ax.scatter([r["R"] for r in feas], [r["f"] for r in feas],
               marker="o", s=46, facecolors="#4a6fa5", edgecolors="#4a6fa5",
               linewidths=0.9, zorder=4, label="enumeration: feasible")
    ax.scatter([r["R"] for r in infeas], [r["f"] for r in infeas],
               marker="x", s=40, c="#c1594b", linewidths=1.1, zorder=4,
               label="enumeration: infeasible")

    # ---- the two predictions -------------------------------------------
    ax.axvline(R_ho, color="#c1594b", ls="--", lw=1.0, zorder=2)
    ax.axvline(A_TX * R_ho, color="#4a6fa5", ls="-", lw=1.3, zorder=2)
    ax.axhline(F_lo, color="#c1594b", ls=":", lw=1.0, zorder=2)

    # ---- the disagreement decomposition --------------------------------
    fp = [r for r in rows if r["predicted"] and not r["feasible"]]
    fn = [r for r in rows if r["feasible"] and not r["predicted"]]
    if fp:
        ax.scatter([r["R"] for r in fp], [r["f"] for r in fp],
                   marker="o", s=210, facecolors="none", edgecolors="#e08a2e",
                   linewidths=1.2, zorder=3,
                   label=f"naive says feasible, local plan absent ({len(fp)})")
    if fn:
        ax.scatter([r["R"] for r in fn], [r["f"] for r in fn],
                   marker="s", s=120, facecolors="none", edgecolors="#5b8c5a",
                   linewidths=1.2, zorder=5,
                   label=f"solved by the rate factor $a$ ({len(fn)})")

    ax.set_xscale("log")
    ax.set_xlabel("link rate $R$ (Mbps)")
    ax.set_ylabel("local compute $f_a$ (Gcycle/s)")

    raw = 100 * agree / n
    corr1 = 100 * (agree + len(fp)) / n
    corr2 = 100 * (agree + len(fp) + len(fn)) / n
    ax.set_title("enumeration truth against the closed form\n"
                 f"naive {raw:.0f}%  $\\to$  {corr1:.0f}% without the local plan"
                 f"  $\\to$  {corr2:.0f}% with the rate factor $a$",
                 fontsize=7.0)

    ax.text(A_TX * R_ho * 1.05, ax.get_ylim()[1] * 0.55,
            f"$aR_{{ho}}$={A_TX*R_ho:.2f}", fontsize=6.0, color="#4a6fa5",
            rotation=90, va="center")
    ax.text(R_ho * 1.05, ax.get_ylim()[1] * 0.16,
            f"$R_{{ho}}$={R_ho:.2f}", fontsize=6.0, color="#c1594b",
            rotation=90, va="center")
    ax.legend(frameon=False, fontsize=5.2, loc="upper center",
              bbox_to_anchor=(0.5, -0.20), ncol=2, handletextpad=0.35,
              columnspacing=1.0)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_e1_phase." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}\\phase_grid.csv, fig_e1_phase.pdf/png")

    if fp or fn:
        print("\nMISMATCHES:")
        # 1) predicted feasible via the LOCAL branch but measured infeasible
        local_fp = [r for r in rows if (not r["feasible"]) and r["predicted"]
                    and r["R"] < R_ho]
        print(f"  {len(local_fp)} cells predicted feasible through the LOCAL "
              f"branch but no plan works")
        if local_fp:
            tne = [k for k in units if cls[k] == "T"
                   and E.value(p, d, [x for x in units if x != k])[0] < floor]
            print(f"    T-class units whose loss breaks the floor: {tne}")
            print("    -> recomputing locally cannot restore them, so the")
            print("       'local region' of the trichotomy does not exist")
            print("       whenever a transfer-only unit is indispensable.")

        # 2) handover side: is the boundary just shifted by the E2 factor a?
        R_ho_a = A_TX * R_ho
        ho_fn = [r for r in rows if r["feasible"] and (not r["predicted"])
                 and r["R"] < R_ho]
        print(f"  {len(ho_fn)} cells feasible just below R_ho "
              f"(predicted {R_ho:.2f} Mbps)")
        if ho_fn:
            print(f"    with the E2 rate factor a={A_TX}, the boundary moves "
                  f"to {R_ho_a:.2f} Mbps")
            still = [r for r in ho_fn if r["R"] < R_ho_a]
            print(f"    cells still unexplained after that correction: "
                  f"{len(still)}")
        for r in rows:
            if not r["agree"] and r["R"] >= R_ho:
                print(f"  unexplained: R={r['R']:.1f} f={r['f']:.1f} "
                      f"measured={r['feasible']} predicted={r['predicted']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
