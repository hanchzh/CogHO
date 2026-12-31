#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Go/No-Go gate 1 -- the ranking test, optionally end-to-end from AIS.

    # full pipeline: AIS -> calibration -> gate
    python rank_test.py --ais D:\data\AIS_Alaska.csv --scenes 800

    # reuse a previously written calibration matrix
    python rank_test.py

WHY THIS TEST, NOT THE DENSITY SPREAD
-------------------------------------
density = value / size, so a huge density spread can be manufactured purely by
choosing very different sizes, with no interesting value structure at all.
(Measured on the synthetic run: 42,616x with the chosen sizes, 14.7x with
uniform sizes -- the gate was passing on the size axis alone.)

The paper's actual claim is narrower and testable:

    Under the SAME byte budget, selecting state units by VALUE beats
    selecting them by SIZE.

So we sweep the budget and compare
    size-greedy    -- smallest units first (the latency/byte heuristic)
    value-greedy   -- highest value per byte first (the proposal)
    exact optimum  -- brute force ceiling

Three indicators are reported, and deliberately no single pass/fail word:
with few units the indicators can and do disagree, and pretending otherwise
is how you talk yourself into a result.
"""

import argparse
import csv
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E  # noqa: E402


# ---------------------------------------------------------------------------
# p matrix: measured in-process, or read from a previous run
# ---------------------------------------------------------------------------
DROPS = {}   # drop[kappa][j], filled by whichever loader runs


def p_from_csv(path):
    with open(path, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        qkeys = [c for c in rd.fieldnames if c.startswith("q")]
        p = {row["unit"]: {q: float(row[q]) for q in qkeys} for row in rd}
    # drops live in the companion table
    acc = os.path.join(os.path.dirname(path), "accuracy_table.csv")
    if os.path.exists(acc):
        with open(acc, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                DROPS[row["unit"]] = {
                    q: float(row.get("drop_" + q, 0.0)) for q in qkeys}
    else:
        raise SystemExit("accuracy_table.csv missing -- rerun e0_calib.py, "
                         "the value model now needs the leave-one-out drops")
    return p, "calibration.csv", False


def p_from_data(args):
    if args.ais:
        print("[data] reading AIS ...")
        data = E.load_ais(args.ais, args.rows)
        src = os.path.basename(args.ais)
        synthetic = False
    else:
        print("[data] SYNTHETIC tracks (pipeline test only)")
        data = E.synth_ais(seed=args.seed)
        src = "synthetic"
        synthetic = True

    frames, tgrid, _ = E.build_frames(data)
    print(f"[data] {len(data['mmsi'])} records, {len(tgrid)} timestamps, "
          f"{len(np.unique(data['mmsi']))} vessels")

    scenes = E.make_scenes(frames, tgrid, args.scenes, args.seed)
    print(f"[scenes] {len(scenes)}")
    if len(scenes) < 30:
        raise SystemExit("!! too few scenes -- widen the data span or density")

    print("[calibration] running leave-one-out (this takes a moment) ...")
    cal = E.calibrate(scenes)
    p = {r["unit"]: r["p"] for r in cal["rows"]}
    for r in cal["rows"]:
        DROPS[r["unit"]] = dict(r["drop"])
    return p, src, synthetic


# ---------------------------------------------------------------------------
# Value model and selectors
# ---------------------------------------------------------------------------
def V(p, active):
    """Decision value under each query's own composition rule.

    Delegated to e0_calib.value so the ranking test, the calibration and the
    paper all use ONE definition -- redundant queries union, conjunctive
    queries anchored to the measured drops.
    """
    return E.value(p, DROPS, active)[0]


def size_of(k):
    return E.UNITS[k]["size"] / 1e6


def take(order, budget):
    """Fill the budget following a fixed priority order."""
    chosen, used = [], 0.0
    for k in order:
        s = size_of(k)
        if used + s <= budget + 1e-12:
            chosen.append(k)
            used += s
    return tuple(sorted(chosen))


def greedy(keys, score, budget):
    return take(sorted(keys, key=score), budget)


def exact(keys, p, budget):
    best, bestV = (), -1.0
    for r in range(len(keys) + 1):
        for combo in itertools.combinations(keys, r):
            if sum(size_of(k) for k in combo) <= budget + 1e-12:
                v = V(p, combo)
                if v > bestV:
                    best, bestV = tuple(sorted(combo)), v
    return best, bestV


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den else 0.0


# ---------------------------------------------------------------------------
def analyse(p):
    keys = [k for k in E.UNIT_KEYS if k in p]
    sizes = np.array([size_of(k) for k in keys])
    vfull = V(p, keys)
    dvs = np.array([vfull - V(p, [x for x in keys if x != k]) for k in keys])
    dens = dvs / np.maximum(sizes, 1e-12)
    total = float(sizes.sum())

    # SALIENCY top-k: rank by the unit's PEAK response on any single query,
    # ignoring the query weights and the redundancy between units.  This is the
    # closest analogue of the attention/saliency top-k selector used in the
    # KV-cache line of work: it knows how strongly a unit fires, not how much
    # decision value it contributes after weighting.
    sal = {k: max(p[k].values()) for k in keys}

    # RANDOM: average over random priority orders.
    rng = np.random.default_rng(1)
    perms = [list(rng.permutation(keys)) for _ in range(80)]

    budgets = np.unique(np.concatenate([
        np.linspace(0, total, 60), np.cumsum(np.sort(sizes))]))
    rows = []
    for B in budgets:
        ks = greedy(keys, lambda k: size_of(k), B)
        kv = greedy(keys, lambda k: -dens[keys.index(k)], B)
        ka = greedy(keys, lambda k: -sal[k], B)
        ko, Vo = exact(keys, p, B)
        vr = float(np.mean([V(p, take(o, B)) for o in perms]))
        rows.append(dict(B=B, size=ks, value=kv, sal=ka, opt=ko,
                         V_size=V(p, ks), V_value=V(p, kv),
                         V_sal=V(p, ka), V_rand=vr, V_opt=Vo))

    gap = np.array([r["V_value"] - r["V_size"] for r in rows])
    maxgap = float(gap.max())

    # Only the CONSTRAINED regime counts: once the budget fits everything,
    # every selector is identical by construction.
    cond = [r for r in rows if r["V_opt"] < 0.99 * vfull] or rows

    overhead = []
    for r in cond:
        if r["V_value"] <= 1e-9:
            continue
        ok = [rr["B"] for rr in rows if rr["V_size"] >= r["V_value"] - 1e-12]
        if ok:
            overhead.append(min(ok) / max(r["B"], 1e-9))
    overhead = np.array(overhead) if overhead else np.array([np.nan])

    jac = []
    for r in cond:
        a, b = set(r["size"]), set(r["value"])
        if a or b:
            jac.append(1.0 - len(a & b) / len(a | b))
    jac = np.array(jac) if jac else np.array([0.0])

    rho = spearman(dvs, sizes)
    rng = np.random.default_rng(0)
    null = np.array([spearman(dvs, rng.permutation(sizes)) for _ in range(20000)])
    pval = float((np.abs(null) >= abs(rho)).mean())

    # selector-vs-selector comparison over the constrained regime
    def gap_vs(sel):
        return float(np.mean([r["V_value"] - r[sel] for r in cond]))

    comp = dict(
        mean_V_value=float(np.mean([r["V_value"] for r in cond])),
        mean_V_size=float(np.mean([r["V_size"] for r in cond])),
        mean_V_sal=float(np.mean([r["V_sal"] for r in cond])),
        mean_V_rand=float(np.mean([r["V_rand"] for r in cond])),
        gap_size=gap_vs("V_size"),
        gap_sal=gap_vs("V_sal"),
        gap_rand=gap_vs("V_rand"),
        sal_equals_value=float(np.mean(
            [tuple(r["sal"]) == tuple(r["value"]) for r in cond])),
    )

    return dict(keys=keys, sizes=sizes, dvs=dvs, dens=dens, rows=rows,
                vfull=vfull, maxgap=maxgap, overhead=overhead, jac=jac,
                rho=rho, pval=pval, comp=comp, sal=sal)


def report(res, src, synthetic):
    keys, sizes, dvs, dens = res["keys"], res["sizes"], res["dvs"], res["dens"]
    print("=" * 70)
    if synthetic:
        print("  DATA SOURCE: SYNTHETIC -- numbers are NOT evidence")
    else:
        print(f"  DATA SOURCE: {src}")
    print("=" * 70)

    print(f"\nunits with positive value   (V_full = {res['vfull']:.4f})")
    print(f"{'unit':16s}{'size(MB)':>10s}{'dV':>8s}{'dV/MB':>12s}")
    for k, s, d in sorted(zip(keys, sizes, dvs), key=lambda z: -z[2]):
        if d > 1e-6:
            print(f"{k:16s}{s:10.5f}{d:8.4f}{d / max(s, 1e-12):12.3f}")

    print(f"\nvalue is NOT monotonic in size (sorted largest first)")
    print(f"{'unit':16s}{'size(MB)':>11s}{'dV':>9s}   note")
    order = np.argsort(-sizes)
    for idx in order:
        k, s, d = keys[idx], sizes[idx], dvs[idx]
        notes = []
        if idx == order[0]:
            notes.append("largest artifact" + (" (NO value)" if d <= 1e-6 else ""))
        if d > 1e-6 and np.isclose(d, dvs.max()):
            notes.append("most valuable, %.0f%% of its size"
                         % (100.0 * s / sizes.max()))
        print(f"{k:16s}{s:11.5f}{d:9.4f}   " + " | ".join(notes))

    oh, jac = res["overhead"], res["jac"]
    maxgap = res["maxgap"]
    print("\n--- indicators ---")
    print(f"  [1] worst-band value gap   : {maxgap:.3f} "
          f"({maxgap / max(res['vfull'], 1e-9) * 100:.0f}% of achievable V)")
    print(f"  [2] median byte overhead   : x{np.nanmedian(oh):.2f}  "
          f"(worst x{np.nanmax(oh):.2f})")
    print(f"  [3] mean set disagreement  : {jac.mean():.2f}")
    print(f"  rank correlation value~size : rho={res['rho']:+.2f}, "
          f"perm p={res['pval']:.3f} (n={len(keys)}, low power)")

    med = float(np.nanmedian(oh))
    print()
    if med >= 1.5 and jac.mean() >= 0.25:
        lean = "LEANS SUPPORTED -- size-selection costs materially more bytes."
    elif maxgap >= 0.10 and jac.mean() >= 0.15:
        lean = ("NOT ESTABLISHED (mixed) -- a real band where size-selection "
                "loses a lot, but on average it catches up.")
    elif maxgap >= 0.10:
        lean = "NOT ESTABLISHED (band only) -- selectors mostly agree."
    else:
        lean = "LEANS COLLAPSE -- size-selection is about as good everywhere."
    print(f"  -> {lean}")

    # ---- selector comparison (the top-k / KV-cache objection) -----------
    c = res["comp"]
    print("\n--- selector comparison over the constrained regime ---")
    print(f"  mean V  value-first {c['mean_V_value']:.3f}   "
          f"saliency top-k {c['mean_V_sal']:.3f}   "
          f"size-first {c['mean_V_size']:.3f}   "
          f"random {c['mean_V_rand']:.3f}")
    print(f"  value-first lead over saliency top-k : "
          f"{c['gap_sal']:+.3f}")
    print(f"  value-first lead over size-first     : "
          f"{c['gap_size']:+.3f}")
    print(f"  value-first lead over random         : "
          f"{c['gap_rand']:+.3f}")
    print(f"  saliency picks the SAME set as value-first in "
          f"{100*c['sal_equals_value']:.0f}% of budgets")
    if c["gap_sal"] <= 0.005:
        print("  -> saliency top-k is essentially equivalent here: on this")
        print("     state, peak response already identifies the valuable unit,")
        print("     so the weighting/redundancy machinery buys nothing.")
    else:
        print("  -> value-first beats saliency top-k; the weighting and the")
        print("     redundancy structure are doing real work.")

    if maxgap > 1e-3:
        w = max(res["rows"], key=lambda r: r["V_value"] - r["V_size"])
        print(f"  worst band B={w['B']:.3f} MB: value picks "
              f"{sorted(set(w['value']) - set(w['size']))}, size picks "
              f"{sorted(set(w['size']) - set(w['value']))}")

    # Does the scenario contain the paper's central case at all?
    pos = dvs[dvs > 1e-6]
    if len(pos) >= 3:
        big = [k for k, s, d in zip(keys, sizes, dvs)
               if s >= np.median(sizes) and d >= np.median(pos)]
        print(f"\n  large-and-valuable units: {big if big else 'NONE'}")
        if not big:
            print("  -> no 'big but important' unit, so the premise "
                  "'latency-driven selection loses quality' is not tested.")
            print("     The paper's central example is the TRACK HISTORY, not the")
            print("     traffic map; if no large-and-valuable unit exists, the")
            print("     premise cannot be exercised on this state.")
    print("=" * 70)


def plot(res, outdir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False,
                         "axes.spines.right": False})
    keys, sizes, dvs = res["keys"], res["sizes"], res["dvs"]
    rows = res["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    Bs = [r["B"] for r in rows]
    ax1.plot(Bs, [r["V_opt"] for r in rows], color="#4a6fa5", lw=1.4,
             label="exact optimum")
    ax1.plot(Bs, [r["V_value"] for r in rows], color="#c1594b", lw=1.6,
             label="value-first")
    ax1.plot(Bs, [r["V_size"] for r in rows], color="#7a7a7a", lw=1.4,
             ls="--", label="size-first (smallest first)")
    ax1.plot(Bs, [r["V_sal"] for r in rows], color="#5b8c5a", lw=1.4,
             ls="-.", label="saliency top-$k$")
    ax1.plot(Bs, [r["V_rand"] for r in rows], color="#b9b9b9", lw=1.2,
             ls=":", label="random order")
    ax1.set_xlabel("byte budget (MB)")
    ax1.set_ylabel("decision value $V$")
    ax1.set_title(f"(a) same budget, different selector [{tag}]", fontsize=9)
    ax1.legend(frameon=False, fontsize=5.8, loc="lower right")

    # Plot EVERY unit, including the worthless ones: "the largest artifact is
    # worth nothing" is the strongest single piece of evidence, so it must not
    # be filtered out of the figure.
    for k, s, d in zip(keys, sizes, dvs):
        if d > 1e-6:
            ax2.scatter(s, d, s=30, color="#c1594b", zorder=3)
        else:
            ax2.scatter(s, d, s=30, facecolors="none", edgecolors="#7a7a7a",
                        zorder=3, linewidths=1.1)
        ax2.annotate(k, (s, d), fontsize=5.5, xytext=(3, 2),
                     textcoords="offset points")
    ax2.axhline(0, color="#cccccc", lw=0.7, zorder=1)
    ax2.set_xscale("log")
    ax2.set_xlabel("state unit size (MB)")
    ax2.set_ylabel("marginal value $\\Delta V$")
    ax2.set_title(f"(b) value vs size, $\\rho$={res['rho']:+.2f}, "
                  f"p={res['pval']:.2f}", fontsize=9)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "fig_gate1_ranking." + ext),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    return os.path.join(outdir, "fig_gate1_ranking.png")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Go/No-Go gate 1: ranking test")
    ap.add_argument("--ais", help="run the full pipeline from this AIS csv")
    ap.add_argument("--synthetic", action="store_true",
                    help="force a synthetic run through the full pipeline")
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--rows", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    if args.ais or args.synthetic:
        p, src, synthetic = p_from_data(args)
    else:
        path = os.path.join(HERE, "out", "calibration.csv")
        if not os.path.exists(path):
            raise SystemExit(
                "no calibration.csv -- run e0_calib.py first, "
                "or pass --ais / --synthetic")
        p, src, synthetic = p_from_csv(path)
        print(f"[data] reused {src}")

    res = analyse(p)
    report(res, src, synthetic)
    png = plot(res, args.out, "SYNTHETIC" if synthetic else src[:22])
    print(f"figure: {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
