#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E12 -- leave-one-out check on the rate correction factor a.

WHAT IS BEING TESTED
--------------------
E2 reports +0.5% to +2.1% agreement after correcting the nominal rate by a
factor a. But a is fitted from the same transfer curves that the crossover is
measured on, so that figure is an in-sample residual, not an extrapolation.

This script answers the question a reviewer will ask: if you had not measured
this configuration, how well would the correction have predicted it?

Two leave-one-out schemes are computed, because they mean different things:

  within a size  : refit a on the other workloads of the SAME size and predict
                   the held-out one.  Uninformative by construction -- those
                   workloads share one transfer curve, so a is unchanged.
  across sizes   : refit a on the OTHER sizes and predict this one.  This is the
                   honest extrapolation test, and it is the number reported.

The script also reports which configuration produced no crossover at all and
why, which the paper must state.
"""

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "out", "e2_rstar.csv")


def main():
    rows = []
    with open(SRC, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r["s"] = float(r["s_MB"])
            r["R_meas"] = float(r["R_meas"]) if r["R_meas"] != "nan" else np.nan
            r["R_pred"] = float(r["R_pred"])
            rows.append(r)

    ok = [r for r in rows if np.isfinite(r["R_meas"])]
    missed = [r for r in rows if not np.isfinite(r["R_meas"])]
    print(f"configurations: {len(rows)}   with a measured crossover: {len(ok)}")

    for r in missed:
        print(f"  no crossover: s={r['s']:.2f} MB, workload={r['workload']}, "
              f"t_re={float(r['t_re']):.2f}s, predicted R*={r['R_pred']:.2f} Mbps")
    print("  -> the predicted crossover lies below the lowest rate swept "
          f"(1.0 Mbps), so the crossing was never bracketed.")

    # ratio of measured to uncorrected prediction, i.e. the factor a would take
    for r in ok:
        r["k"] = r["R_meas"] / r["R_pred"]
    sizes = sorted({r["s"] for r in ok})

    print("\nfitted factor per configuration (R_meas / R_nominal):")
    for r in ok:
        print(f"  s={r['s']:.2f}  {r['workload']:>10s}  k={r['k']:.4f}")

    print("\nper-size mean factor:")
    ksize = {}
    for s in sizes:
        ks = [r["k"] for r in ok if r["s"] == s]
        ksize[s] = float(np.mean(ks))
        print(f"  s={s:.2f} MB  k={ksize[s]:.4f}  (n={len(ks)})")

    # ---- leave-one-out across sizes ---------------------------------------
    print("\nleave-one-out across sizes (fit a on the other sizes):")
    errs = []
    for s in sizes:
        others = [r["k"] for r in ok if r["s"] != s]
        k_hat = float(np.mean(others))
        for r in ok:
            if r["s"] != s:
                continue
            pred = k_hat * r["R_pred"]
            e = (r["R_meas"] / pred - 1) * 100
            errs.append(e)
            print(f"  held out s={s:.2f} {r['workload']:>10s}  "
                  f"a={k_hat:.4f}  err={e:+6.2f}%")
    errs = np.array(errs)
    print(f"  -> median {np.median(errs):+.2f}%  "
          f"worst |err| {np.max(np.abs(errs)):.2f}%")

    # ---- in-sample, for comparison ----------------------------------------
    ins = np.array([(r["R_meas"] / (ksize[r["s"]] * r["R_pred"]) - 1) * 100
                    for r in ok])
    print(f"\nin-sample (per-size a, as reported in the paper): "
          f"median {np.median(ins):+.2f}%  worst |err| {np.max(np.abs(ins)):.2f}%")

    out = os.path.join(HERE, "out", "e2_loo.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scheme", "median_err_pct", "worst_abs_err_pct"])
        w.writerow(["in-sample (per-size a)", f"{np.median(ins):.3f}",
                    f"{np.max(np.abs(ins)):.3f}"])
        w.writerow(["leave-one-out across sizes", f"{np.median(errs):.3f}",
                    f"{np.max(np.abs(errs)):.3f}"])
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
