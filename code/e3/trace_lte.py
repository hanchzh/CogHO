#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E9 -- the feasibility criterion against REAL cellular traces.

DATA
----
The Ghent 4G/LTE throughput traces (van der Hooft et al.), report logs for
train, bus and car sessions: 22 sessions, 9 855 one-second samples, each
carrying the bytes delivered in an interval together with the interval
duration.  These are measured throughputs on a moving vehicle, i.e. exactly the
regime the paper models, and they are public.

WHAT IS COMPUTED, AND WHY IT IS THE RIGHT STATISTIC
---------------------------------------------------
The criterion R >= R_ho is an instantaneous requirement, but a handover lasts
tau_ho seconds and a bulk transfer can use whatever bandwidth appears inside
that window.  So the quantity that decides feasibility is not the instantaneous
rate but the rate available OVER THE DWELL WINDOW.

That distinction matters on real traces, because they contain deep fades.  We
therefore report P(feasible) as a function of the dwell: with a short dwell the
transfer must survive a fade, with a long one the fade is averaged out.

This also closes a loop with the deadline result: a longer dwell is more
reliable, but it is bounded by T_dl, so the reliability gain saturates exactly
where Sec. VI says it should.

Evidence grade: measured cellular throughput, replayed through the paper's
criterion.  The links are real; the transfer itself is not re-run here.
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e0"))
import e0_calib as E  # noqa: E402

R_HO = {"eps=0.05": 7.90, "eps=0.15": 4.14, "eps=0.30": 2.26}


def load_traces(pattern):
    rates, names = [], []
    for f in sorted(glob.glob(pattern)):
        A = np.loadtxt(f)
        if A.ndim != 2 or A.shape[1] < 6:
            continue
        dur = A[:, 5] / 1000.0
        mbps = A[:, 4] * 8.0 / np.maximum(dur, 1e-9) / 1e6
        ok = np.isfinite(mbps) & (mbps > 0) & (dur > 0)
        if ok.sum() < 30:
            continue
        rates.append(mbps[ok])
        names.append(os.path.basename(f))
    return rates, names


def window_means(rate, tau):
    """Mean rate over every sliding window of tau seconds (1 s samples)."""
    k = max(1, int(round(tau)))
    if k == 1:
        return rate
    if len(rate) < k:
        return np.array([])
    c = np.concatenate([[0.0], np.cumsum(rate)])
    return (c[k:] - c[:-k]) / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=r"D:\ais\lte\report_*.log")
    ap.add_argument("--taus", default="1,2,3,4,6")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    rates, names = load_traces(args.pattern)
    if not rates:
        raise SystemExit(f"no traces found at {args.pattern}")
    allr = np.concatenate(rates)
    print(f"[data] {len(rates)} sessions, {len(allr)} one-second samples")
    print(f"[rate] median {np.median(allr):.2f} Mbps, "
          f"p5 {np.percentile(allr,5):.2f}, p95 {np.percentile(allr,95):.2f}")

    print("\nP(feasible) by dwell window, from the real traces")
    print(f"{'dwell':>7s}" + "".join(f"{k:>14s}" for k in R_HO))
    rows = []
    for tau in [float(x) for x in args.taus.split(",")]:
        w = [window_means(r, tau) for r in rates]
        w = np.concatenate([x for x in w if len(x)])
        probs = {k: float(np.mean(w >= v)) for k, v in R_HO.items()}
        rows.append(dict(tau=tau, **probs))
        print(f"{tau:7.1f}" + "".join(f"{100*probs[k]:13.1f}%" for k in R_HO))

    base = rows[0]
    top = rows[-1]
    print("\nthe dwell window rescues the fades:")
    for k in R_HO:
        print(f"  {k:<10} {100*base[k]:5.1f}% at dwell 1 s -> "
              f"{100*top[k]:5.1f}% at dwell {top['tau']:.0f} s")

    # the shortest dwell that reaches 99% feasibility
    print("\nshortest dwell reaching 99% feasibility:")
    for k, v in R_HO.items():
        hit = next((r for r in rows if r[k] >= 0.99), None)
        print(f"  {k:<10} " + (f"{hit['tau']:.0f} s" if hit else "not within sweep"))

    os.makedirs(args.out, exist_ok=True)
    import csv
    with open(os.path.join(args.out, "lte_traces.csv"), "w", newline="",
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
    taus = [r["tau"] for r in rows]
    for (k, v), col in zip(R_HO.items(), ["#c1594b", "#b58b3a", "#4a6fa5"]):
        ax.plot(taus, [100*r[k] for r in rows], "o-", color=col, lw=1.4, ms=3,
                label=f"$R^{{ho}}$ = {v:.2f} Mbps ({k.split('=')[1]})")
    ax.set_xlabel(r"dwell window $\tau^{ho}$ (s)")
    ax.set_ylabel("P(handover feasible) (%)")
    ax.set_ylim(93, 100.4)
    ax.legend(frameon=False, fontsize=5.6, loc="lower right")
    ax.set_title("real LTE traces: a longer dwell averages out the fades",
                 fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_e9_traces." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}\\lte_traces.csv, fig_e9_traces.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
