#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E11 -- does the collapse survive an ABSOLUTE metric?

THE OBJECTION
-------------
The calibrated coverage p is *chance-normalised*: p = (q - q_none)/(1 - q_none).
That is defensible when a query has a lot of headroom, but the collision query
does not: the stateless baseline already scores AUC 0.983, so the headroom is
1.7 points and the track history's absolute gain of 0.015 appears as p = 0.89.

The whole "the collapse holds at every realistic epsilon" claim rests on that
0.357 contribution. A reviewer is entitled to ask what happens if the metric is
absolute quality instead.

WHAT THIS SCRIPT DOES
---------------------
Recompute, from the same scene records, both value functions:

    V_norm(S) = sum_j w_j * p_j(S),   p normalised against the no-state result
    V_abs(S)  = sum_j w_j * q_j(S),   q the raw quality

For each, sweep epsilon, find the minimum-byte set that meets the floor, and
ask the two questions that decide the paper's claim:

  (a) does that set contain a transfer-only unit?   (i.e. is the local plan gone)
  (b) where is the regime switch, and what is R_ho?

If the answers agree, the claim is robust and we can say so with a number. If
they disagree, the claim is metric-dependent and must be reported as such.

Evidence grade: computation over the measured scene records; no new data.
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
W = dict(zip(("q1", "q2", "q3", "q4"), (0.40, 0.15, 0.10, 0.35)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ais", required=True)
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    data = E.load_ais(args.ais)
    frames, tgrid, _ = E.build_frames(data)
    scenes = E.make_scenes(frames, tgrid, args.scenes, args.seed)
    units = list(E.UNIT_KEYS)
    size = {k: E.UNITS[k]["size"] for k in units}
    cls = {k: E.UNITS[k]["cls"] for k in units}
    print(f"[scenes] {len(scenes)}")

    # ---- raw quality for every subset, memoised on the presence pattern ---
    cache = {}
    raw = {}
    for r in range(len(units) + 1):
        for combo in itertools.combinations(units, r):
            present = frozenset(combo)
            flags = tuple(k in present for k in units)
            if flags not in cache:
                cache[flags] = E.scene_records(scenes, present)
            raw[present] = E.aggregate(cache[flags])
    print(f"[subsets] {len(raw)} evaluated over {len(cache)} distinct patterns")

    none = raw[frozenset()]
    full = raw[frozenset(units)]

    def V_norm(S):
        tot = 0.0
        for q, w in W.items():
            room = max(1.0 - none[q], 1e-9)
            p = min(max((raw[S][q] - none[q]) / room, 0.0), 1.0)
            tot += w * p
        return tot

    def V_abs(S):
        return sum(w * raw[S][q] for q, w in W.items())

    for name, fn in (("normalised", V_norm), ("absolute", V_abs)):
        print(f"  V_{name}: empty={fn(frozenset()):.4f}  full={fn(frozenset(units)):.4f}")

    # ---- epsilon sweep under both metrics ------------------------------
    rows = []
    for metric, fn in (("normalised", V_norm), ("absolute", V_abs)):
        vfull = fn(frozenset(units))
        for eps in np.arange(0.0, 0.91, 0.05):
            floor = (1 - eps) * vfull
            best, best_b = None, float("inf")
            for S in raw:
                b = sum(size[k] for k in S)
                if b >= best_b:
                    continue
                if fn(S) >= floor - 1e-12:
                    best, best_b = S, b
            has_T = any(cls[k] == "T" for k in best)
            r_ho = A_TX * best_b * 8.0 / (TAU_HO * 1e6)
            rows.append(dict(metric=metric, eps=float(eps), bytes=best_b,
                             R_ho=r_ho, has_T=has_T,
                             set="+".join(sorted(best)) or "{}"))

    print("\n" + "=" * 78)
    print(f"{'eps':>5s} | {'norm MB':>9s}{'R_ho':>7s}{'T?':>4s} "
          f"| {'abs MB':>9s}{'R_ho':>7s}{'T?':>4s}")
    for eps in sorted({r["eps"] for r in rows}):
        n = next(r for r in rows if r["metric"] == "normalised" and r["eps"] == eps)
        a = next(r for r in rows if r["metric"] == "absolute" and r["eps"] == eps)
        print(f"{eps:5.2f} | {n['bytes']/1e6:9.3f}{n['R_ho']:7.2f}"
              f"{'yes' if n['has_T'] else 'no':>4s} "
              f"| {a['bytes']/1e6:9.3f}{a['R_ho']:7.2f}"
              f"{'yes' if a['has_T'] else 'no':>4s}")

    def switch(metric):
        sub = [r for r in rows if r["metric"] == metric]
        no_t = [r["eps"] for r in sub if not r["has_T"]]
        return min(no_t) if no_t else float("nan")

    print("\nregime switch (first epsilon at which the local plan exists again):")
    print(f"  normalised metric : eps ~ {switch('normalised'):.2f}")
    print(f"  absolute metric   : eps ~ {switch('absolute'):.2f}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "absolute_metric.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}\\absolute_metric.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
