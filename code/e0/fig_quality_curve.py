#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Fig. 5b -- decision quality as state units are accumulated.

The heatmap (Fig. 5) shows WHO covers WHICH query. This figure shows the
PROCESS: if you can only carry k units, how good is the decision, and where
does it saturate?

Two things this makes visible that the heatmap cannot:
  1. diminishing returns -- the second unit helps less than the first, which is
     exactly the submodularity that Lemma 1 assumes;
  2. the ordering is query-specific -- there is no single "most important
     unit", which is why the taxonomy has to be per-query.

Usage:
    python fig_quality_curve.py --ais D:\ais\ais_puget_30s.csv --scenes 400
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E  # noqa: E402

QNAME = {"q1": "Collision risk", "q2": "Next-leg routing",
         "q3": "Assistance request", "q4": "Target search"}


def build_scenes(args):
    print("[data] loading ...")
    data = E.load_ais(args.ais, args.rows)
    frames, tgrid, _ = E.build_frames(data)
    scenes = E.make_scenes(frames, tgrid, args.scenes, args.seed)
    print(f"[scenes] {len(scenes)}")
    if len(scenes) < 30:
        raise SystemExit("too few scenes")
    return scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ais", required=True)
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=2_000_000)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    scenes = build_scenes(args)
    keys = list(E.UNIT_KEYS)

    cache = {}

    def q_of(subset):
        k = tuple(sorted(subset))
        if k not in cache:
            # NB: e0_calib was refactored and quality() no longer exists.  The
            # pipeline is scene_records -> aggregate, which is what calibrate()
            # itself uses, so this reproduces the calibration numbers exactly.
            cache[k] = E.aggregate(E.scene_records(scenes, list(k)))
        return cache[k]

    raw_none = q_of([])
    raw_full = q_of(keys)

    def norm(raw):
        out = {}
        for q in raw:
            denom = max(1.0 - raw_none[q], 1e-9)
            out[q] = float(np.clip((raw[q] - raw_none[q]) / denom, 0.0, 1.0))
        return out

    full_n = norm(raw_full)

    # per-query ordering by the unit's own contribution to THAT query
    curves, orders = {}, {}
    for q in raw_full:
        singles = {k: norm(q_of([k]))[q] for k in keys}
        order = sorted(keys, key=lambda k: -singles[k])
        orders[q] = order
        ys, xs, labels = [0.0], [0.0], ["-"]
        acc = []
        for k in order:
            acc.append(k)
            ys.append(norm(q_of(acc))[q])
            xs.append(sum(E.UNITS[u]["size"] for u in acc) / 1e6)
            labels.append(k)
        curves[q] = dict(y=ys, x=xs, labels=labels,
                         sat=next((i for i, v in enumerate(ys)
                                   if v >= 0.95 * max(ys)), len(ys) - 1))

    # ---- report ---------------------------------------------------------
    print("\norder in which units pay off, per query")
    for q in ("q1", "q2", "q3", "q4"):
        print(f"  {q} ({QNAME[q]:18s}): " + " > ".join(orders[q]))
        c = curves[q]
        print(f"      quality 0..k: " + " ".join(f"{v:.2f}" for v in c["y"][:5]))

    print("\nsaturation (units needed to reach 95% of that query's own max):")
    for q in ("q1", "q2", "q3", "q4"):
        c = curves[q]
        print(f"  {q}: k={c['sat']}  "
              f"({c['x'][c['sat']]:.3f} MB)")

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    colors = {"q1": "#c1594b", "q2": "#4a6fa5",
              "q3": "#7a7a7a", "q4": "#5b8c5a"}
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4), sharey=True)
    for ax, q in zip(axes.ravel(), ("q1", "q2", "q3", "q4")):
        c = curves[q]
        ks = np.arange(len(c["y"]))
        ax.step(ks, c["y"], where="post", color=colors[q], lw=1.6)
        ax.plot(ks, c["y"], "o", color=colors[q], ms=3.2)
        ax.set_title(f"{QNAME[q]}", fontsize=8)
        ax.set_xlabel("units carried $k$")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(-0.2, len(ks) - 0.8)
        for i in range(1, len(ks)):
            # only label a step that actually ADDS quality; labelling the flat
            # tail just stacks names on top of each other
            if c["y"][i] - c["y"][i - 1] > 0.02:
                ax.annotate(c["labels"][i], (i, c["y"][i]), fontsize=5.4,
                            xytext=(3, -10), textcoords="offset points",
                            color="#333333")
        ax.axhline(1.0, color="#dddddd", lw=0.6, zorder=0)
    axes[0, 0].set_ylabel("normalised quality")
    axes[1, 0].set_ylabel("normalised quality")
    fig.tight_layout()

    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig5b_quality_curves." + ext),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    # csv
    import csv
    with open(os.path.join(args.out, "quality_curves.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query", "k", "cum_MB", "added_unit", "quality"])
        for q in ("q1", "q2", "q3", "q4"):
            c = curves[q]
            for k in range(len(c["y"])):
                w.writerow([q, k, f"{c['x'][k]:.6f}", c["labels"][k],
                            f"{c['y'][k]:.4f}"])

    print(f"\nwrote {args.out}\\fig5b_quality_curves.pdf/png, quality_curves.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
