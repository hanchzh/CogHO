#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E2 -- does the time-balance threshold actually predict the crossover?

THE CLAIM (Proposition 1)
-------------------------
For a unit of size s_kappa bits that can either be transferred at rate R or
recomputed in t_re seconds, migrating is faster iff

    s_kappa / R  <  t_re        i.e.  R > R* = s_kappa / t_re

Equivalently: the crossover sits exactly where the link delivers one unit of
state per recomputation.

WHAT THIS SCRIPT DOES, AND WHAT IT DOES NOT
-------------------------------------------
It measures the two time curves on real hardware:

  * t_tx(R)  -- wall-clock time for a receiver to obtain s bytes from a paced
               TCP sender (token bucket).  Measured at the RECEIVER, so
               protocol overhead is included.
  * t_re     -- wall-clock time of an actual numeric workload standing in for
               "recompute this unit's state".

Then it finds the crossover R from the MEASURED t_tx curve and compares it to
the prediction s/t_re.

LIMITATION, STATED UP FRONT: the rate is produced by a token bucket on
localhost, not by a radio.  So this validates the TIME ALGEBRA and quantifies
the overhead the model omits -- it does not validate a 5G link.  The honest
claim is "at the realised throughput R, transfer takes a*s/R + b", and the
crossover must therefore be predicted with the corrected formula.

That correction is the interesting part: the model assumes R is achieved
instantly, so it puts the crossover at s/t_re.  Any fixed setup cost b shifts
the true crossover to s/(t_re - b), i.e. HIGHER than predicted, which is
exactly the direction an operator measuring it in the field would see.
"""

import argparse
import csv
import os
import socket
import statistics
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MB = 1024 * 1024
CHUNK = 32 * 1024


# ---------------------------------------------------------------------------
# Measured transfer time
# ---------------------------------------------------------------------------
def measure_transfer(nbytes, rate_mbps, repeats=5):
    """Median wall-clock time for a receiver to get nbytes from a paced sender.

    The sender paces itself with a token bucket so the offered rate is R; the
    clock is read at the RECEIVER, so whatever the stack adds is counted.
    """
    times = []
    for _ in range(repeats):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        done = {}

        def receiver():
            cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            cli.connect(("127.0.0.1", port))
            got = 0
            t0 = time.perf_counter()
            while got < nbytes:
                buf = cli.recv(1 << 20)
                if not buf:
                    break
                got += len(buf)
            done["t"] = time.perf_counter() - t0
            done["got"] = got
            cli.close()

        th = threading.Thread(target=receiver, daemon=True)
        th.start()
        conn, _ = srv.accept()
        # a little unthrottled head start hides the connect cost from the
        # measured window; the receiver's clock starts before it reads
        rate_Bps = max(rate_mbps * 1e6 / 8.0, 1.0)
        sent = 0
        t0 = time.perf_counter()
        payload = b"x" * CHUNK
        while sent < nbytes:
            n = min(CHUNK, nbytes - sent)
            conn.sendall(payload[:n])
            sent += n
            target = t0 + sent / rate_Bps
            dt = target - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
        th.join(timeout=120)
        conn.close()
        srv.close()
        if done.get("got") == nbytes and done.get("t"):
            times.append(done["t"])
    return statistics.median(times) if times else float("nan")


# ---------------------------------------------------------------------------
# Measured recompute time
# ---------------------------------------------------------------------------
def recompute_time(n, k=6, repeats=3):
    """Time to rebuild the unit's state: k matrix products of size n."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n))
    B = rng.standard_normal((n, n))
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(k):
            A @ B
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


# ---------------------------------------------------------------------------
# Fit t_tx = a * (s/R) + b   (a = rate shortfall, b = fixed overhead)
# ---------------------------------------------------------------------------
def fit_line(rs, s_bytes, tt):
    """Least squares on t = a*(s/R) + b, no intercept forcing."""
    x = np.array([s_bytes * 8.0 / (r * 1e6) for r in rs])   # ideal seconds
    y = np.array(tt)
    M = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(M, y, rcond=None)
    return float(a), float(b)


def crossing(rs, tt, t_re):
    """Rate at which the measured t_tx crosses t_re (log-space interpolation)."""
    rs = np.asarray(rs, dtype=float)
    tt = np.asarray(tt, dtype=float)
    order = np.argsort(rs)
    rs, tt = rs[order], tt[order]
    for i in range(len(rs) - 1):
        d0, d1 = tt[i] - t_re, tt[i + 1] - t_re
        if d0 == 0:
            return float(rs[i])
        if d0 * d1 < 0:
            # interpolate in log R
            lr0, lr1 = np.log(rs[i]), np.log(rs[i + 1])
            w = d0 / (d0 - d1)
            return float(np.exp(lr0 + w * (lr1 - lr0)))
    return float("nan")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="0.25,0.5,1.0", help="unit sizes, MB")
    ap.add_argument("--workloads", default="2000:6,2000:20,2000:58",
                    help="recompute workloads as n:k (matrix size : repeats)")
    ap.add_argument("--rates", default="1,1.5,2,3,4,6,8,12,16,24,32",
                    help="offered rates, Mbps")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    sizes = [float(x) * MB for x in args.sizes.split(",")]
    workloads = []
    for spec in args.workloads.split(","):
        n, k = spec.split(":")
        workloads.append((int(n), int(k)))
    rates = [float(x) for x in args.rates.split(",")]

    print("[1/3] measuring recompute times ...")
    re_times = {}
    for n, k in workloads:
        t = recompute_time(n, k)
        label = f"{n}x{k}"
        re_times[label] = t
        print(f"   workload {label:>10s}  t_re = {t:.3f} s")

    print("\n[2/3] measuring transfer times (this takes a few minutes) ...")
    table = []
    for s in sizes:
        curve = []
        for r in rates:
            t = measure_transfer(int(s), r, args.repeats)
            curve.append(t)
            print(f"   s={s/MB:4.2f} MB  R={r:5.1f} Mbps  "
                  f"t_tx={t:6.3f} s   ideal={s*8/(r*1e6):6.3f} s")
        table.append((s, curve))

    print("\n[3/3] locating the crossover ...")
    rows = []
    for s, curve in table:
        a, b = fit_line(rates, s, curve)
        for label, t_re in re_times.items():
            r_pred = (s * 8.0 / 1e6) / t_re
            r_pred_corr = (s * 8.0 / 1e6) / max(t_re - b, 1e-3)
            # a is how much of the nominal rate the pacer actually delivers
            r_pred_a = a * (s * 8.0 / 1e6) / t_re
            r_meas = crossing(rates, curve, t_re)
            rows.append(dict(s_MB=s / MB, workload=label, t_re=t_re,
                             R_pred=r_pred, R_pred_corr=r_pred_corr,
                             R_pred_pacer=r_pred_a, R_meas=r_meas,
                             err=(r_meas / r_pred - 1) * 100 if r_pred else np.nan,
                             err_corr=(r_meas / r_pred_corr - 1) * 100
                             if r_pred_corr else np.nan,
                             err_pacer=(r_meas / r_pred_a - 1) * 100
                             if r_pred_a else np.nan))
        print(f"   s={s/MB:.2f} MB: t_tx = {a:.3f}*(s/R) + {b*1000:.1f} ms")

    print("\n" + "=" * 86)
    print(f"{'s(MB)':>7s}{'workload':>11s}{'t_re(s)':>9s}"
          f"{'R* pred':>9s}{'R* meas':>9s}"
          f"{'err':>8s}{'err|a':>8s}{'err|b':>8s}")
    print("  err    = measured vs s/t_re (no correction)")
    print("  err|a  = corrected for the pacer's realised rate (a)")
    print("  err|b  = corrected for fixed setup cost (b) only")
    for r in rows:
        print(f"{r['s_MB']:7.2f}{r['workload']:>11s}{r['t_re']:9.3f}"
              f"{r['R_pred']:9.2f}{r['R_meas']:9.2f}"
              f"{r['err']:+7.1f}%{r['err_pacer']:+7.1f}%{r['err_corr']:+7.1f}%")
    ok = [r for r in rows if np.isfinite(r["R_meas"])]
    print(f"\ncrossover measured in {len(ok)}/{len(rows)} configurations")
    if ok:
        print(f"median error  naive s/t_re        : "
              f"{np.median([r['err'] for r in ok]):+.1f}%")
        print(f"median error  corrected for the   :")
        print(f"              pacer's rate a      : "
              f"{np.median([r['err_pacer'] for r in ok]):+.1f}%")
        print(f"median error  corrected for b only: "
              f"{np.median([r['err_corr'] for r in ok]):+.1f}%")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "e2_rstar.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    s0, curve0 = table[len(table) // 2]
    ax1.plot(rates, curve0, "o-", color="#4a6fa5", lw=1.5, ms=3.5,
             label=f"measured $t_{{tx}}$, s={s0/MB:.2f} MB")
    rr = np.linspace(min(rates), max(rates), 100)
    a0, b0 = fit_line(rates, s0, curve0)
    ax1.plot(rr, a0 * (s0 * 8 / (rr * 1e6)) + b0, "--", color="#4a6fa5",
             lw=0.9, label=f"fit  {a0:.2f}$\\cdot$s/R + {b0*1000:.0f} ms")
    for label, t_re in re_times.items():
        ax1.axhline(t_re, color="#c1594b", lw=0.9, ls=":")
        ax1.text(max(rates) * 0.98, t_re * 1.04, f"$t_{{re}}$ {label}",
                 fontsize=5.5, color="#c1594b", ha="right")
    ax1.set_xscale("log")
    ax1.set_xlabel("link rate $R$ (Mbps)")
    ax1.set_ylabel("time (s)")
    ax1.set_title("(a) where the two curves cross", fontsize=9)
    ax1.legend(frameon=False, fontsize=6.2, loc="upper right")

    if ok:
        x = [r["R_meas"] for r in ok]
        ax2.plot([min(x) * 0.8, max(x) * 1.25], [min(x) * 0.8, max(x) * 1.25],
                 "--", color="#cccccc", lw=0.9)
        ax2.scatter([r["R_pred"] for r in ok], x, s=26, color="#7a7a7a",
                    label="naive $s/t_{re}$", zorder=3)
        ax2.scatter([r["R_pred_pacer"] for r in ok], x, s=26, color="#c1594b",
                    marker="^", label="corrected for realised rate", zorder=3)
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlabel("predicted $R^\\star$ (Mbps)")
        ax2.set_ylabel("measured crossover (Mbps)")
        ax2.set_title("(b) prediction vs measurement", fontsize=9)
        ax2.legend(frameon=False, fontsize=6.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_e2_rstar." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}\\e2_rstar.csv, fig_e2_rstar.pdf/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
