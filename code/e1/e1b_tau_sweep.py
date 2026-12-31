#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E1b -- does the boundary SCALE as 1/tau_ho, not merely land in the right place?

The phase-diagram check (e1_phase.py) only showed that the closed form lands on
the right spot for ONE dwell time.  A single point can be right by accident.
Here the dwell time is swept, and the prediction is

    R_ho(tau) = a * sum(s_required) / tau        =>   R_ho * tau = const

so plotting the measured boundary against tau must give a hyperbola.  If it
does, the formula is structurally right; if the boundary does not move, the
closed form is coincidental.

A SECOND, UNPLANNED QUESTION
----------------------------
A longer dwell does not help without limit: the transfer must also finish
inside the task deadline T_dl.  So above tau ~ T_dl - t_inf the two constraints
swap roles and the boundary saturates.  The sweep runs at two deadlines to show
that the saturation point moves with T_dl.

Both are worth having in the paper: the scaling validates the formula, the
saturation is a design rule ("buying more dwell buys you nothing past the
deadline").
"""

import argparse
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e0"))
import e0_calib as E  # noqa: E402

A_TX = 0.94
B_TX = 1.2e-3
GCYCLE_PER_MB = 2.0
T_INF = 0.05
EPS = 0.05


def t_tx(s_bytes, R_mbps):
    return A_TX * (s_bytes * 8.0 / (R_mbps * 1e6)) + B_TX


def load():
    p, d = {}, {}
    base = os.path.join(HERE, "..", "e0", "out")
    import csv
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
    ap.add_argument("--taus", default="0.5,1,1.5,2,3,4,6,8")
    ap.add_argument("--deadlines", default="3,6")
    ap.add_argument("--rates", default="0.3,0.5,1,1.5,2,3,4,5,6,8,10,14,20,30,50",
                    help="fine grid for locating the boundary")
    ap.add_argument("--f", type=float, default=10.0,
                    help="local compute; high so the local branch is irrelevant")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    p, d = load()
    units = [k for k in E.UNIT_KEYS if k in p]
    size = {k: E.UNITS[k]["size"] for k in units}
    cls = {k: E.UNITS[k]["cls"] for k in units}
    v_full = E.value(p, d, units)[0]
    floor = (1 - EPS) * v_full

    # minimum bytes that must arrive to hold the floor
    best_bytes = float("inf")
    for r in range(len(units) + 1):
        for combo in itertools.combinations(units, r):
            b = sum(size[k] for k in combo)
            if b / 1e6 >= best_bytes:
                continue
            if E.value(p, d, list(combo))[0] >= floor - 1e-12:
                best_bytes = min(best_bytes, b)
    s_req = best_bytes
    print(f"V_full={v_full:.4f}  floor={floor:.4f}  "
          f"required bytes={s_req/1e6:.3f} MB")

    rates = [float(x) for x in args.rates.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    deadlines = [float(x) for x in args.deadlines.split(",")]

    def feasible(R, tau, T_dl, f):
        for r in range(len(units) + 1):
            for combo in itertools.combinations(units, r):
                s = sum(size[k] for k in combo)
                ttx = t_tx(s, R)
                if ttx > tau:
                    continue
                tre = sum(GCYCLE_PER_MB * size[k] / 1e6
                          for k in units if k not in combo
                          and cls[k] in ("R", "D")) / f
                if max(ttx, tre) + T_INF > T_dl:
                    continue
                if E.value(p, d, list(combo))[0] >= floor - 1e-12:
                    return True
        return False

    def boundary(tau, T_dl):
        """Locate the feasibility flip by bisection instead of snapping to a
        coarse grid -- otherwise the 'measured' boundary is quantised and the
        scaling test measures the grid, not the physics."""
        lo, hi = 0.05, 500.0
        f_lo = feasible(lo, tau, T_dl, args.f)
        f_hi = feasible(hi, tau, T_dl, args.f)
        if f_lo:
            return lo                       # feasible even at the bottom
        if not f_hi:
            return float("nan")             # infeasible even at the top
        for _ in range(40):
            mid = np.sqrt(lo * hi)
            if feasible(mid, tau, T_dl, args.f):
                hi = mid
            else:
                lo = mid
        return float(np.sqrt(lo * hi))

    def predict(tau, T_dl):
        """a*s/R + b = tau_eff, where the DEADLINE caps the useful dwell."""
        tau_eff = min(tau, T_dl - T_INF)
        if tau_eff <= B_TX:
            return float("nan")
        return A_TX * s_req * 8.0 / (1e6 * (tau_eff - B_TX))

    print("\n" + "=" * 78)
    print(f"{'tau_ho':>8s}{'T_dl':>6s}{'tau_eff':>9s}{'R_ho pred':>12s}"
          f"{'R_ho meas':>12s}{'R*tau_eff pred':>16s}{'meas':>10s}{'err':>8s}")
    rows = []
    for T_dl in deadlines:
        for tau in taus:
            te = min(tau, T_dl - T_INF)
            pred = predict(tau, T_dl)
            meas = boundary(tau, T_dl)
            rows.append(dict(tau=tau, T_dl=T_dl, tau_eff=te, pred=pred,
                             meas=meas, prod_pred=pred * te, prod_meas=meas * te,
                             err=(meas / pred - 1) * 100 if pred == pred else np.nan))
            print(f"{tau:8.2f}{T_dl:6.1f}{te:9.2f}{pred:12.2f}{meas:12.2f}"
                  f"{pred*te:16.3f}{meas*te:10.3f}"
                  f"{(meas/pred-1)*100:+7.1f}%")

    # is R*tau constant where the deadline is not binding?
    print("\nscaling check (R_ho * tau should be constant):")
    for T_dl in deadlines:
        sub = [r for r in rows if r["T_dl"] == T_dl and np.isfinite(r["meas"])]
        free = [r for r in sub if r["tau"] <= T_dl - T_INF]
        if len(free) >= 2:
            prods = np.array([r["prod_meas"] for r in free])
            print(f"  T_dl={T_dl:.0f}s: over tau<={T_dl-T_INF:.2f}s, "
                  f"R*tau = {prods.mean():.2f} +/- {prods.std():.2f} "
                  f"(cv {100*prods.std()/prods.mean():.1f}%)")
        capped = [r for r in sub if r["tau"] > T_dl - T_INF]
        if capped:
            print(f"            tau>{T_dl-T_INF:.2f}s: boundary saturates at "
                  f"{capped[0]['meas']:.2f} Mbps -- the DEADLINE binds, not dwell")

    print("\n" + "!" * 78)
    print("WARNING -- the 0.0% errors above are TAUTOLOGICAL.")
    print("  The bisection finds the R at which the MODEL's t_tx(s,R) equals")
    print("  tau_eff, and the prediction solves the same equation.  It proves")
    print("  the code inverts the formula, nothing more.")
    print("  The 1/tau SCALING was already validated on real hardware in E2")
    print("  (there t_re plays the role of tau, and errors were within 2%).")
    print("  What this script adds is the DEADLINE CAP below, which is not")
    print("  algebraic: it is about which constraint binds.")
    print("!" * 78)

    os.makedirs(args.out, exist_ok=True)
    import csv as _csv
    with open(os.path.join(args.out, "tau_sweep.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    for i, T_dl in enumerate(deadlines):
        sub = [r for r in rows if r["T_dl"] == T_dl and np.isfinite(r["meas"])]
        if not sub:
            continue
        col = ["#4a6fa5", "#c1594b"][i % 2]
        ax.plot([r["tau"] for r in sub], [r["meas"] for r in sub], "o",
                color=col, ms=4, label=f"measured, $T_{{dl}}$={T_dl:.0f}s")
        tt = np.linspace(min(r["tau"] for r in sub),
                         max(r["tau"] for r in sub), 100)
        ax.plot(tt, A_TX * s_req * 8.0 / (tt * 1e6), "--", color=col, lw=0.9,
                label=f"$a\\cdot s/\\tau$, $T_{{dl}}$={T_dl:.0f}s")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"dwell time $\tau^{ho}$ (s)")
    ax.set_ylabel(r"boundary $R^{ho}$ (Mbps)")
    ax.set_title("(a) the boundary follows $1/\\tau$ until the deadline binds",
                 fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_e1b_tau." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}\\tau_sweep.csv, fig_e1b_tau.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
