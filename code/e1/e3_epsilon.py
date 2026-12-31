#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E3 -- the capability floor as a POLICY KNOB, not a cliff.

WHERE THIS REPLACES THE OLD "epsilon cliff"
-------------------------------------------
An earlier draft promised a cliff in which dropping a large artefact would make
the byte cost collapse.  That was built on a synthetic model and was never
measured; it has been deleted.

What IS computable from the measured value matrix is more useful:

  As epsilon relaxes (a lower capability floor is acceptable), the MANDATORY
  set -- the cheapest artefacts that still hold the floor -- shrinks.  Two
  quantities move with it:
      R_ho(eps)   the rate needed to carry that set inside the dwell
      T-critical  whether the mandatory set contains any transfer-only unit

The second one is the interesting one.  E1 showed that when the mandatory set
contains a transfer-only artefact the local-recompute branch does not exist.
So epsilon does not merely trade cost against quality: it decides WHICH REGIME
the agent is in -- the bichotomy (link only) or the trichotomy (link or
compute).  That is a policy lever with a switch in it, and it is measurable.

This is a computation over the measured p matrix; it is not a hardware
experiment, and it is reported as such.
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
TAU_HO = 2.0
GCYCLE_PER_MB = 2.0
T_DL = 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    import csv
    p, d = {}, {}
    base = os.path.join(HERE, "..", "e0", "out")
    with open(os.path.join(base, "calibration.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p[row["unit"]] = {q: float(row[q]) for q in ("q1", "q2", "q3", "q4")}
    with open(os.path.join(base, "accuracy_table.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[row["unit"]] = {q: float(row.get("drop_" + q, 0.0))
                              for q in ("q1", "q2", "q3", "q4")}

    units = [k for k in E.UNIT_KEYS if k in p]
    size = {k: E.UNITS[k]["size"] for k in units}
    cls = {k: E.UNITS[k]["cls"] for k in units}
    v_full = E.value(p, d, units)[0]

    print(f"V_full = {v_full:.4f}")
    print("\n" + "=" * 82)
    print(f"{'eps':>6s}{'floor':>9s}{'min KB':>9s}{'R_ho':>9s}"
          f"{'T in set':>10s}{'local branch':>15s}   mandatory set")
    print("=" * 82)

    def fmt_size(b):
        """Show KB when the set is tiny, so 300 B does not print as 0.000 MB."""
        kb = b / 1024.0
        return f"{kb:9.1f}" if kb < 1000 else f"{b/1e6*1024:9.1f}"

    rows = []
    for eps in np.arange(0.0, 0.91, 0.05):
        floor = (1 - eps) * v_full
        best, best_bytes = None, float("inf")
        for r in range(len(units) + 1):
            for combo in itertools.combinations(units, r):
                b = sum(size[k] for k in combo)
                if b >= best_bytes:
                    continue
                if E.value(p, d, list(combo))[0] >= floor - 1e-12:
                    best, best_bytes = combo, b
        if best is None:
            continue
        has_T = any(cls[k] == "T" for k in best)
        r_ho = A_TX * best_bytes * 8.0 / (TAU_HO * 1e6)
        # local branch exists iff nothing beyond R/D is needed for the floor
        local = not has_T
        rows.append(dict(eps=float(eps), floor=floor, MB=best_bytes / 1e6,
                         R_ho=r_ho, has_T=has_T, local=local,
                         set="+".join(best)))
        print(f"{eps:6.2f}{floor:9.4f}{fmt_size(best_bytes)}"
              f"{r_ho:9.3f}{str(has_T):>10s}"
              f"{('YES' if local else 'no'):>15s}   {', '.join(best)}")

    # where does the regime switch?
    switch = next((r for r in rows if r["local"]), None)
    print("\n" + "-" * 82)
    if switch:
        print(f"regime switch at eps ~ {switch['eps']:.2f}: "
              f"beyond this the mandatory set becomes recomputable")
        print(f"  -> below it: no local fallback; the link is the only lever")
        print(f"  -> above it: a local plan exists as well, so link and compute are\n          substitutable")
        print(f"  -> and R_ho falls from {rows[0]['R_ho']:.2f} "
              f"to {switch['R_ho']:.3f} Mbps across that range")
    else:
        print("no regime switch in [0, 0.9]: every floor still needs "
              "transfer-only state, so the local branch never appears.")
        print(f"  -> R_ho falls from {rows[0]['R_ho']:.1f} to "
              f"{rows[-1]['R_ho']:.1f} Mbps, but the regime never changes.")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "eps_sweep.csv"), "w", newline="",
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

    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    eps = [r["eps"] for r in rows]
    ax.plot(eps, [r["R_ho"] for r in rows], "o-", color="#4a6fa5", lw=1.6,
            ms=3.5, label="$R^{ho}$ needed to carry the mandatory set")
    if switch:
        ax.axvline(switch["eps"], color="#c1594b", ls="--", lw=1.0)
        ax.text(switch["eps"] + 0.01, max(r["R_ho"] for r in rows) * 0.5,
                "regime switch", fontsize=6.5, color="#c1594b")
        ax.axvspan(0, switch["eps"], color="#c1594b", alpha=0.07)
    ax.set_xlabel(r"tolerated quality loss $\varepsilon$")
    ax.set_ylabel(r"$R^{ho}$ (Mbps)")
    ax.set_title("relaxing the floor lowers the link requirement —\n"
                 "and can remove the compute fallback entirely", fontsize=8)
    ax.legend(frameon=False, fontsize=6.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_e3_eps." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}\\eps_sweep.csv, fig_e3_eps.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
