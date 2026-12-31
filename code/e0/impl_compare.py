#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
How much of the value structure is an artefact of OUR decision functions?

WHY THIS IS THE RIGHT QUESTION
------------------------------
p[kappa][j] is measured under a decision function that we wrote.  So strictly
it is a property of the (state, decision-function) PAIR, not of the state.  If
the ordering of unit values flips when the decision function changes, then the
taxonomy describes our implementation rather than the agent's state.

Instead of hoping the ordering survives, this script MEASURES the dependence:

  implementation A : straight-line CPA from a least-squares velocity;
                     route cost = SUM of cell costs
  implementation B : circular-arc (constant turn rate) propagation sampled over
                     the horizon; route cost = MAX cell cost (bottleneck)

Ground truth is held fixed across both -- a robustness study must vary only the
decision-maker.

Output is a per-unit comparison, a rank correlation, and a split into:
  robust   -- value survives the implementation change
  relative -- value is an artefact of the implementation

The second group is not a failure of the paper; it is the finding.  What a
reader needs to know is WHICH state units are worth carrying no matter how the
agent thinks.

Usage:
    python impl_compare.py --ais D:\ais\ais_puget_30s.csv --scenes 300
"""

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E  # noqa: E402


def deltas(cal):
    """Marginal decision value of each unit under one implementation."""
    p = {r["unit"]: r["p"] for r in cal["rows"]}
    d = {r["unit"]: r["drop"] for r in cal["rows"]}
    v_full, marg = E.tail_marginals(p, d)
    return v_full, marg, p, d


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ais", required=True)
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=2_000_000)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    print("[data] loading ...")
    data = E.load_ais(args.ais, args.rows)
    frames, tgrid, _ = E.build_frames(data)
    scenes = E.make_scenes(frames, tgrid, args.scenes, args.seed)
    print(f"[scenes] {len(scenes)}")

    out = {}
    for tag in ("A", "B"):
        E.set_impl(tag)
        print(f"[impl {tag}] calibrating ...")
        cal = E.calibrate(scenes, n_boot=40, seed=args.seed)
        out[tag] = deltas(cal)

    (vA, dA, pA, _), (vB, dB, pB, _) = out["A"], out["B"]
    units = [k for k in E.UNIT_KEYS if k in dA]

    xs = np.array([dA[k] for k in units])
    ys = np.array([dB[k] for k in units])
    rho = spearman(xs, ys)

    # Units whose query uses a DIFFERENT rule in A and B.
    VARIED = {"contact_tracks", "radio_map", "traffic_map", "policy_hidden",
              "platform_state", "target_belief"}
    # platform_state answers a perfect-information query: with the unit the
    # prediction IS the truth, without it the agent always says "no".  So its
    # normalised value is 1.0 under ANY decision rule -- it cannot move, which
    # makes its agreement structural rather than measured.
    STRUCTURAL = {"platform_state"}
    tset = [k for k in units if k in VARIED and k not in STRUCTURAL]
    rho_t = spearman(np.array([dA[k] for k in tset]),
                     np.array([dB[k] for k in tset])) if len(tset) > 2 else np.nan

    # ranks (1 = most valuable)
    rA = {k: int(r) for r, k in enumerate(
        sorted(units, key=lambda z: -dA[z]), 1)}
    rB = {k: int(r) for r, k in enumerate(
        sorted(units, key=lambda z: -dB[z]), 1)}

    # q3 and q4 use the SAME rule in both implementations, so their units are
    # UNTESTED rather than robust -- calling them robust would be a false
    # positive, and including them inflates the rank correlation.
    print("\n" + "=" * 78)
    print(f"rank agreement over ALL units    : rho = {rho:+.2f}")
    print(f"rank agreement over TESTED units : rho = {rho_t:+.2f}"
          f"   <- the number that means something")
    print(f"V_full  A = {vA:.4f}   B = {vB:.4f}")
    print("=" * 78)
    print(f"{'unit':16s}{'cls':4s}{'dV_A':>9s}{'rank':>6s}"
          f"{'dV_B':>9s}{'rank':>6s}{'shift':>7s}   verdict")
    rows = []
    for k in sorted(units, key=lambda z: -(dA[z] + dB[z])):
        shift = rB[k] - rA[k]
        if k == "diag_log":
            v = "control"
        elif k in STRUCTURAL:
            v = "structural"
        elif k not in VARIED:
            v = "UNTESTED"
        elif abs(shift) <= 1:
            v = "robust"
        elif abs(shift) >= 3:
            v = "RELATIVE"
        else:
            v = "weak"
        print(f"{k:16s}{E.UNITS[k]['cls']:4s}{dA[k]:9.4f}{rA[k]:6d}"
              f"{dB[k]:9.4f}{rB[k]:6d}{shift:+7d}   {v}")
        rows.append(dict(unit=k, cls=E.UNITS[k]["cls"],
                         dV_A=dA[k], dV_B=dB[k], rank_A=rA[k], rank_B=rB[k],
                         shift=shift, verdict=v))

    tested = [r for r in rows
              if r["verdict"] not in ("UNTESTED", "control", "structural")]
    n_rel = sum(1 for r in tested if r["verdict"] == "RELATIVE")
    n_rob = sum(1 for r in tested if r["verdict"] == "robust")
    print(f"\nmeasured units: {len(tested)}/{len(rows)}   "
          f"robust: {n_rob}   implementation-relative: {n_rel}")
    print("  (control    = answers no query, so nothing to measure)")
    print("  (structural = value is 1.0 under any rule; agreement proves nothing)")
    print("  (UNTESTED   = its query uses the same rule in A and B)")

    with open(os.path.join(args.out, "impl_compare.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["unit", "cls", "dV_A", "dV_B",
                                          "rank_A", "rank_B", "shift",
                                          "verdict"])
        w.writeheader()
        w.writerows(rows)

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    lim = max(xs.max(), ys.max()) * 1.15
    ax1.plot([0, lim], [0, lim], color="#cccccc", lw=0.9, ls="--")
    for k in units:
        ax1.scatter(dA[k], dB[k], s=30, color="#c1594b", zorder=3)
        ax1.annotate(k, (dA[k], dB[k]), fontsize=5.5, xytext=(3, 2),
                     textcoords="offset points")
    ax1.set_xlabel("marginal value under implementation A")
    ax1.set_ylabel("under implementation B")
    ax1.set_title(f"(a) per-unit value, $\\rho$={rho:+.2f}", fontsize=9)
    ax1.set_xlim(-0.01, lim)
    ax1.set_ylim(-0.01, lim)

    order = sorted(units, key=lambda z: -(dA[z] + dB[z]))
    idx = np.arange(len(order))
    w = 0.38
    ax2.barh(idx - w / 2, [dA[k] for k in order], w, color="#4a6fa5",
             label="implementation A")
    ax2.barh(idx + w / 2, [dB[k] for k in order], w, color="#c1594b",
             label="implementation B")
    ax2.set_yticks(idx)
    ax2.set_yticklabels(order, fontsize=6.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("marginal value $\\Delta V$")
    ax2.set_title("(b) which units survive the change", fontsize=9)
    ax2.legend(frameon=False, fontsize=6.5)

    fig.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_impl_compare." + ext),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nwrote {args.out}\\impl_compare.csv, fig_impl_compare.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
