#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E14 -- is the collapse an artefact of our query weights?

THE OBJECTION
-------------
The collapse holds for every realistic epsilon, but collision risk carries
weight 0.40 and its dominant artefact is transfer-only. So the "normal case"
could be designed into the weights. The remedy is the obvious one: sample the
weights and see how often the conclusion survives.

We draw 500 weight vectors from a Dirichlet(1,1,1,1) -- uniform over the simplex,
i.e. no preference among the four queries -- and for each one recompute the
minimum-byte floor set across a sweep of epsilon. Reported:

  * the fraction of weight vectors for which the floor set still contains a
    transfer-only unit, at each epsilon;
  * the distribution of the regime-switch epsilon.

If the collapse holds for the great majority of weightings, it is a property of
the state rather than of our design choice, and the paper can say so with a
number.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="Dirichlet concentration; 1 = uniform on the simplex")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    base = os.path.join(HERE, "..", "e0", "out")
    p, d = {}, {}
    with open(os.path.join(base, "calibration.csv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p[row["unit"]] = {q: float(row[q]) for q in ("q1", "q2", "q3", "q4")}
    with open(os.path.join(base, "accuracy_table.csv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            d[row["unit"]] = {q: float(row.get("drop_" + q, 0.0))
                              for q in ("q1", "q2", "q3", "q4")}

    units = list(E.UNIT_KEYS)
    size = {k: E.UNITS[k]["size"] for k in units}
    cls = {k: E.UNITS[k]["cls"] for k in units}
    subsets = [tuple(c) for r in range(len(units) + 1)
               for c in itertools.combinations(units, r)]

    rng = np.random.default_rng(args.seed)
    eps_grid = np.arange(0.0, 0.91, 0.05)
    saved_W = dict(E.W)

    hold = {e: 0 for e in eps_grid}
    switches = []
    try:
        for _ in range(args.draws):
            w = rng.dirichlet([args.alpha] * 4)
            E.W = dict(zip(("q1", "q2", "q3", "q4"), w))
            vfull = E.value(p, d, units)[0]
            first_local = None
            for eps in eps_grid:
                floor = (1 - eps) * vfull
                best, best_b = None, float("inf")
                for S in subsets:
                    b = sum(size[k] for k in S)
                    if b >= best_b:
                        continue
                    if E.value(p, d, list(S))[0] >= floor - 1e-12:
                        best, best_b = S, b
                has_T = any(cls[k] == "T" for k in best)
                if has_T:
                    hold[eps] += 1
                elif first_local is None:
                    first_local = eps
            switches.append(first_local if first_local is not None else 1.0)
    finally:
        E.W = saved_W

    print(f"weight draws: {args.draws}  (Dirichlet alpha={args.alpha})")
    print(f"\n{'eps':>5s}{'collapse holds':>18s}")
    for eps in eps_grid:
        pct = 100.0 * hold[eps] / args.draws
        bar = "#" * int(pct / 4)
        print(f"{eps:5.2f}{pct:17.1f}%  {bar}")

    sw = np.array(switches)
    print(f"\nregime switch across weightings: median eps={np.median(sw):.2f}, "
          f"5th pct={np.percentile(sw,5):.2f}, 95th={np.percentile(sw,95):.2f}")
    for eps in (0.05, 0.10, 0.20):
        print(f"  collapse holds at eps={eps:.2f} for "
              f"{100*hold[eps]/args.draws:.1f}% of weightings")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "weight_sweep.csv"), "w", newline="",
              encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["eps", "fraction_collapse_holds"])
        for eps in eps_grid:
            wr.writerow([f"{eps:.2f}", f"{hold[eps]/args.draws:.4f}"])
    print(f"\nwrote {args.out}\\weight_sweep.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
