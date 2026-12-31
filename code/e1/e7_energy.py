#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E7 -- the energy dimension, which is what makes this an IoT problem.

WHY
---
Every result so far is about time.  An IoT deployment is constrained by
energy, and the paper cannot claim to be about IoT systems without it.  This
script adds the third resource and asks the only question that matters:

    can compute energy substitute for transfer energy?

The answer mirrors the timing collapse exactly, and it is a LIMIT result, so it
does not depend on the (assumed) energy coefficients:

  * For an agent whose floor needs transfer-only state, the energy cost is
    bounded below by the energy of moving those bytes.  That bound is
    independent of how cheap computing becomes.

  * For an agent whose state is entirely re-computable, the cost falls
    monotonically as computing becomes cheaper, and tends to zero.

So "make the on-board processor more energy-efficient" is not a lever for the
first class of agent -- the same asymmetry as the time-domain result, now in
joules.  Energy is reported in units of the cost of transferring 1 MB, so the
figure contains no joule figure we would have had to invent.

Evidence grade: computation over the measured sizes and rebuild costs.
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

GCYCLE_PER_MB = 2.0
T_DL = 3.0
T_INF = 0.05
R_LINK = 8.0          # Mbps; above R_ho for the floor used here
EPS = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappas", default="0.5,1,2,4,8,16,32",
                    help="cycles-per-MB equivalence: how cheap compute is")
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
    size = {k: E.UNITS[k]["size"] / 1e6 for k in units}      # MB
    cyc = {k: GCYCLE_PER_MB * size[k] for k in units}        # Gcycle
    v_full = E.value(p, d, units)[0]
    floor = (1 - EPS) * v_full

    # the real agent: class as measured
    classes = {k: E.UNITS[k]["cls"] for k in units}
    # The counterfactual must isolate the property that matters: "the same
    # agent, but its critical state happens to be recoverable".  Only the two
    # value-bearing transfer-only units are reclassified; the worthless ones
    # (traffic_map, diag_log) are irrelevant either way and would otherwise
    # dominate the energy arithmetic with 16 Gcycle of pointless rebuild.
    all_R = dict(classes)
    all_R["contact_tracks"] = "R"
    all_R["target_belief"] = "R"

    def feasible(combo, cls):
        """A plan is feasible if the USABLE set still holds the floor.

        Missing re-computable units come back through U(.), so they are not
        lost; missing transfer-only units are lost, which is allowed as long
        as the floor survives without them.
        """
        carried = set(combo)
        missing = [k for k in units if k not in carried]
        usable = list(carried) + [k for k in missing if cls[k] in ("R", "D")]
        if E.value(p, d, usable)[0] < floor - 1e-12:
            return False
        t_tx = sum(size[k] for k in carried) * 8.0 / R_LINK    # s
        t_re = sum(cyc[k] for k in missing if cls[k] in ("R", "D")) / 10.0
        return max(t_tx, t_re) + T_INF <= T_DL

    def min_energy(cls, kappa):
        """Minimum energy over feasible plans, in units of 'one MB transferred'.

        E/E_tx = s_carried + c_rebuilt / kappa, since E = e_tx*s + e_cpu*c and
        kappa = e_tx/e_cpu (Gcycle per MB-equivalent).
        """
        best = float("inf"), None
        for r in range(len(units) + 1):
            for combo in itertools.combinations(units, r):
                if not feasible(combo, cls):
                    continue
                carried = set(combo)
                # only R/D state is actually rebuilt; a dropped T unit costs no
                # compute, it is simply lost (and the floor check already
                # accounted for that)
                rebuilt = [k for k in units
                           if k not in carried and cls[k] in ("R", "D")]
                e = (sum(size[k] for k in carried)
                     + sum(cyc[k] for k in rebuilt) / kappa)
                if e < best[0]:
                    best = e, combo
        return best

    print(f"V_full={v_full:.4f}  floor={floor:.4f}  link R={R_LINK} Mbps")
    print(f"\n{'kappa':>6s}  {'T-critical':>12s}  {'all-recomputable':>17s}")
    rows = []
    for kappa in [float(x) for x in args.kappas.split(",")]:
        eT, cT = min_energy(classes, kappa)
        eR, cR = min_energy(all_R, kappa)
        rows.append(dict(kappa=kappa, E_T=eT, E_R=eR))
        print(f"{kappa:6.1f}  {eT:12.3f}  {eR:17.3f}")

    t_min = min(r["E_T"] for r in rows)
    print("\nthe limit that does not depend on the energy coefficients:")
    print(f"  as compute becomes arbitrarily cheap (kappa -> inf),")
    print(f"    the re-computable agent's energy cost  -> {rows[-1]['E_R']:.3f}")
    print(f"    the transfer-only agent's energy cost  -> {rows[-1]['E_T']:.3f}"
          f"  (= the mandatory bytes, irreducible)")
    print(f"  ratio at the cheapest-compute point: "
          f"{rows[-1]['E_T']/max(rows[-1]['E_R'],1e-9):.1f}x")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "energy.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    k = [r["kappa"] for r in rows]
    ax.plot(k, [r["E_T"] for r in rows], "o-", color="#c1594b", lw=1.6, ms=3.5,
            label="floor needs transfer-only state")
    ax.plot(k, [r["E_R"] for r in rows], "s-", color="#4a6fa5", lw=1.6, ms=3.5,
            label="all state re-computable")
    ax.set_xscale("log")
    ax.set_xlabel(r"compute energy efficiency $\kappa=e_{tx}/e_{cpu}$ (Gcycle/MB)")
    ax.set_ylabel("minimum energy\n(MB-transfer equivalents)")
    ax.set_title("cheaper compute does not help an agent that\n"
                 "cannot rebuild its state", fontsize=7.8)
    ax.legend(frameon=False, fontsize=5.9, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_e7_energy." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}\\energy.csv, fig_e7_energy.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
