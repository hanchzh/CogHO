#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Cross-day stability of everything E0 established.

The single-day result is the biggest external-validity threat in the paper.
This runs the SAME pipeline (same seed, same scene count, same queries) on
consecutive days and reports whether the conclusions move.

What would be alarming:
  * V_full shifting a lot            -> the value model is day-specific
  * the ranking of artefacts moving  -> the taxonomy is day-specific
  * the gate verdict flipping        -> the negative result is noise

Usage:
    python cross_day.py --files D:\ais\ais_puget_30s.csv,D:\ais\ais_puget_0616.csv,D:\ais\ais_puget_0617.csv
"""

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E          # noqa: E402
import rank_test as R         # noqa: E402


def one_day(path, scenes_n, seed, n_boot):
    data = E.load_ais(path)
    frames, tgrid, _ = E.build_frames(data)
    scenes = E.make_scenes(frames, tgrid, scenes_n, seed)
    n_ves = len(np.unique(data["mmsi"]))
    cal = E.calibrate(scenes, n_boot=n_boot, seed=seed)

    p = {r["unit"]: r["p"] for r in cal["rows"]}
    R.DROPS.clear()
    for r in cal["rows"]:
        R.DROPS[r["unit"]] = dict(r["drop"])

    res = R.analyse(p)
    dv = {k: res["vfull"] - R.V(p, [x for x in res["keys"] if x != k])
          for k in res["keys"]}
    return dict(path=os.path.basename(path), vessels=n_ves, scenes=len(scenes),
                vfull=res["vfull"], dv=dv, maxgap=res["maxgap"],
                overhead=float(np.nanmedian(res["overhead"])),
                jac=float(res["jac"].mean()), comp=res["comp"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    files = [f.strip() for f in args.files.split(",") if f.strip()]
    out = []
    for f in files:
        print(f"[{os.path.basename(f)}] running ...")
        out.append(one_day(f, args.scenes, args.seed, args.boot))

    units = [k for k in E.UNIT_KEYS if k in out[0]["dv"]]

    print("\n" + "=" * 78)
    print(f"{'day':<18s}{'vessels':>8s}{'V_full':>8s}"
          + "".join(f"{u[:9]:>11s}" for u in units))
    for r in out:
        print(f"{r['path']:<18s}{r['vessels']:8d}{r['vfull']:8.3f}"
              + "".join(f"{r['dv'][u]:11.3f}" for u in units))

    print("\n" + "=" * 78)
    print(f"{'day':<18s}{'max gap':>9s}{'overhead':>10s}{'jaccard':>9s}"
          f"{'vs size':>9s}{'vs sal':>9s}{'sal=val':>9s}")
    for r in out:
        c = r["comp"]
        print(f"{r['path']:<18s}{r['maxgap']:9.3f}{r['overhead']:10.2f}"
              f"{r['jac']:9.2f}{c['gap_size']:+9.3f}{c['gap_sal']:+9.3f}"
              f"{100*c['sal_equals_value']:8.0f}%")

    # stability summary
    print("\n" + "-" * 78)
    vf = [r["vfull"] for r in out]
    print(f"V_full across days: {min(vf):.3f} – {max(vf):.3f} "
          f"(spread {100*(max(vf)-min(vf))/np.mean(vf):.1f}%)")
    for u in units:
        vals = [r["dv"][u] for r in out]
        print(f"  {u:<16s} dV = " + " ".join(f"{v:.3f}" for v in vals)
              + f"   spread {max(vals)-min(vals):.3f}")
    gaps = [r["comp"]["gap_size"] for r in out]
    print(f"value-first lead over size-first: " + " ".join(f"{g:+.3f}" for g in gaps))
    sals = [r["comp"]["gap_sal"] for r in out]
    print(f"value-first lead over saliency   : " + " ".join(f"{g:+.3f}" for g in sals))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "cross_day.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "vessels", "scenes", "V_full", "maxgap",
                    "overhead", "jaccard", "gap_vs_size", "gap_vs_sal",
                    "sal_equals_value"] + [f"dV_{u}" for u in units])
        for r in out:
            c = r["comp"]
            w.writerow([r["path"], r["vessels"], r["scenes"],
                        f"{r['vfull']:.4f}", f"{r['maxgap']:.4f}",
                        f"{r['overhead']:.3f}", f"{r['jac']:.3f}",
                        f"{c['gap_size']:.4f}", f"{c['gap_sal']:.4f}",
                        f"{c['sal_equals_value']:.3f}"]
                       + [f"{r['dv'][u]:.4f}" for u in units])
    print(f"\nwrote {args.out}\\cross_day.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
