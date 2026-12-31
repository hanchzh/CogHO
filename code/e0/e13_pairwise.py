#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E13 -- does the independence assumption survive a PAIRWISE ablation?

THE OBJECTION
-------------
The value model composes per-unit coverage with a redundant rule,
1 - prod(1 - p_kappa), anchored to leave-one-out measurements. Leave-one-out
identifies only the MARGINAL contribution of each unit; it says nothing about
what happens when two are removed together. If the units interact -- two
artefacts useless alone but useful together -- the independence rule is wrong
and "selection is degenerate" could reverse.

There are only C(7,2) = 21 pairs, so the check is cheap. For each pair we
measure the quality with both removed and compare it with the value the
independence rule predicts from the same marginals:

    predicted = 1 - prod_{kappa not removed} (1 - p_kappa)
    measured  = normalised quality with that pair absent

A systematic bias means complementarity (or redundancy beyond what the rule
captures); agreement supports Assumption 1 and is a point in the paper's
favour.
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

QK = ("q1", "q2", "q3", "q4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ais", required=True)
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    data = E.load_ais(args.ais)
    frames, tgrid, _ = E.build_frames(data)
    scenes = E.make_scenes(frames, tgrid, args.scenes, args.seed)
    units = [k for k in E.UNIT_KEYS]
    print(f"[scenes] {len(scenes)}")

    def agg(present):
        return E.aggregate(E.scene_records(scenes, frozenset(present)))

    q_none = agg([])
    q_full = agg(units)
    p_solo = {}
    for k in units:
        qk = agg([k])
        p_solo[k] = {q: (qk[q] - q_none[q]) / max(1 - q_none[q], 1e-9)
                     for q in QK}

    rows = []
    for a, b in itertools.combinations(units, 2):
        present = [k for k in units if k not in (a, b)]
        qm = agg(present)
        for q in QK:
            pred = 1.0 - np.prod([1 - p_solo[k][q] for k in present])
            meas = (qm[q] - q_none[q]) / max(1 - q_none[q], 1e-9)
            rows.append(dict(pair=f"{a}+{b}", query=q, predicted=pred,
                             measured=meas, resid=meas - pred))

    print("\n" + "=" * 70)
    print("pairwise ablation: independence-rule prediction vs measurement")
    print(f"{'query':>6s}{'n':>5s}{'median resid':>15s}{'mean |resid|':>14s}"
          f"{'max |resid|':>13s}")
    for q in QK:
        r = np.array([x["resid"] for x in rows if x["query"] == q])
        print(f"{q:>6s}{len(r):5d}{np.median(r):15.3f}{np.mean(np.abs(r)):14.3f}"
              f"{np.max(np.abs(r)):13.3f}")

    print("\nper-pair detail (worst 5 by |resid|):")
    for x in sorted(rows, key=lambda z: -abs(z["resid"]))[:5]:
        print(f"  {x['pair']:<34s} {x['query']}  pred={x['predicted']:.3f} "
              f"meas={x['measured']:.3f}  resid={x['resid']:+.3f}")

    # what the paper already does for q2: a conjunctive rule
    print("\nnote: the paper composes routing (q2) by conjunction, not by the "
          "redundant rule;")
    print("      a large q2 residual is therefore expected and already handled,"
          " not a surprise.")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "pairwise.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}\\pairwise.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
