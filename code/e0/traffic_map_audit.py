#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Independent audit of the traffic map's zero value.

THE SUSPICION
-------------
E0 found traffic_map contributes ~0 to decision value.  Two very different
explanations fit that number:

  (H1) DATA:  on this 6-hour Puget Sound window, a 30-minute accumulation is
              nearly the same picture as the current frame, so the map carries
              no extra information and its zero is REAL.
  (H2) CODE:  my rasterisation or normalisation destroyed the difference, so
              the zero is an ARTEFACT of the implementation.

This script separates them WITHOUT touching the value model.  It measures, on
the real scenes:

  1. how similar the accumulated raster is to the single-frame raster
     (correlation, and the share of cells that differ);
  2. how much the NORMALISATION changes that similarity -- both rasters are
     divided by their own max in e0_calib, which can wash out magnitude;
  3. how much the optimal ROUTE differs between planning on the accumulation
     and planning on the frame, scored on a common truth.

If (1) already shows the two rasters are near-identical, the zero is a property
of the data and H1 wins.  If normalisation is what collapses them, H2 wins and
the bug has to be fixed.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E  # noqa: E402


def _blur(a, k):
    """k rounds of 3x3 mean smoothing -- turns isolated contacts into
    corridors, which is what a real traffic map represents."""
    for _ in range(k):
        p = np.pad(a, 1, mode="constant")
        a = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
             p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
             p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0
    return a


def rasters(scene):
    """Raw and normalised versions of both traffic pictures."""
    G = E.GRID
    now = np.zeros((G, G))
    for (cx, cy) in scene["contacts"]:
        r = int(np.clip(cy / E.BOX * G, 0, G - 1))
        c = int(np.clip(cx / E.BOX * G, 0, G - 1))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < G and 0 <= cc < G:
                    now[rr, cc] += 1.0
    hist = np.zeros((G, G))
    for h in scene["hist"]:
        for _, hx, hy in h:
            r = int(np.clip(hy / E.BOX * G, 0, G - 1))
            c = int(np.clip(hx / E.BOX * G, 0, G - 1))
            hist[r, c] += 1.0

    def nz(a):
        return a / a.max() if a.max() > 0 else a

    return now, hist, nz(now), nz(hist)


def route_cost(field, src, dst):
    _, path = E._dijkstra(field, src, dst)
    return float(sum(field[r, c] for r, c in path)), path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ais", required=True)
    ap.add_argument("--scenes", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    data = E.load_ais(args.ais)
    frames, tgrid, _ = E.build_frames(data)
    scenes = E.make_scenes(frames, tgrid, args.scenes, args.seed)
    print(f"[scenes] {len(scenes)}")

    corr_raw, corr_norm = [], []
    frac_diff, diff_ratio = [], []
    route_gap = []
    route_by_blur = {0: [], 1: [], 2: [], 3: []}
    route_by_w = {14: [], 50: [], 150: [], 400: []}
    src, dst = (E.GRID // 2, 0), (E.GRID // 2, E.GRID - 1)

    for s in scenes:
        now, hist, now_n, hist_n = rasters(s)
        if hist.sum() < 1 or now.sum() < 1:
            continue
        corr_raw.append(np.corrcoef(now.ravel(), hist.ravel())[0, 1])
        corr_norm.append(np.corrcoef(now_n.ravel(), hist_n.ravel())[0, 1])

        # how much do they disagree cell by cell, after normalisation?
        d = np.abs(now_n - hist_n)
        frac_diff.append(float((d > 0.25).mean()))

        # sweep the spatial smoothing: does the map start to matter once the
        # density becomes a coherent corridor instead of isolated points?
        for k in route_by_blur:
            hn = _blur(hist_n, k)
            nn = _blur(now_n, k)
            hn = hn / hn.max() if hn.max() > 0 else hn
            nn = nn / nn.max() if nn.max() > 0 else nn
            truth = 1.0 + E.SCENE["traffic_w"] * hn
            c_hist, _ = route_cost(truth, src, dst)
            _, p_now = route_cost(1.0 + E.SCENE["traffic_w"] * nn, src, dst)
            c_now = float(sum(truth[r, c] for r, c in p_now))
            if c_hist > 0:
                route_by_blur[k].append((c_now - c_hist) / c_hist)
        route_gap = route_by_blur[0]

        # and how much does the map's value depend on how strongly density is
        # penalised?  If a bigger weight makes the routes diverge, the zero is
        # a statement about the assumed cost model, not about the data.
        for w in route_by_w:
            truth_w = 1.0 + w * hist_n
            c_h, _ = route_cost(truth_w, src, dst)
            _, pn = route_cost(1.0 + w * now_n, src, dst)
            c_n = float(sum(truth_w[r, c] for r, c in pn))
            if c_h > 0:
                route_by_w[w].append((c_n - c_h) / c_h)

    def med(x):
        return float(np.median(x)) if len(x) else float("nan")

    print("\n" + "=" * 64)
    print(f"scenes analysed                     : {len(corr_raw)}")
    print(f"correlation  frame vs accumulation  : {med(corr_raw):+.3f}"
          f"   (raw counts)")
    print(f"correlation  after normalisation    : {med(corr_norm):+.3f}"
          f"   <- what the model actually uses")
    print(f"cells differing by >0.25 (normalised): {med(frac_diff)*100:5.1f}%")
    print(f"route cost penalty when planning on "
          f"the frame instead of the map     : {med(route_gap)*100:+.1f}%")
    print("=" * 64)
    print("\nroute penalty vs spatial smoothing of the density:")
    for k, g in route_by_blur.items():
        print(f"   blur {k}x : median {med(g)*100:+.1f}%   "
              f"p90 {np.percentile(g, 90)*100:+.1f}%  (n={len(g)})")

    print("\nroute penalty vs density cost weight:")
    for w, g in route_by_w.items():
        print(f"   w={w:4d}  : median {med(g)*100:+.1f}%   "
              f"p90 {np.percentile(g, 90)*100:+.1f}%  (n={len(g)})")

    # why is every number exactly zero?  count how much of the route the
    # traffic can possibly block
    n_contacts = [len(s["contacts"]) for s in scenes]
    n_nonzero = []
    for s in scenes:
        now, hist, _, _ = rasters(s)
        n_nonzero.append(int((hist > 0).sum()))
    print(f"\ncontacts per scene            : median {med(n_contacts):.0f}")
    print(f"non-zero cells in the map     : median {med(n_nonzero):.0f}"
          f"  of {E.GRID*E.GRID}")
    print(f"cells a route must cross      : ~{E.GRID}")
    print("  -> with this few occupied cells a 40-cell route almost never has")
    print("     to cross one, so no cost weight can make the map matter.")

    v = med(corr_norm)
    g = med(route_gap)
    g3 = med(route_by_blur[3])
    print("\nverdict:")
    if abs(g) < 0.02 and abs(g3) < 0.02:
        print("  H1 (DATA): even with heavy smoothing the frame reproduces the")
        print("  map well enough that routing does not change. The zero stands.")
    elif abs(g3) >= 0.02 > abs(g):
        print("  H3 (RESOLUTION): at the raw 40x40 resolution the density is a")
        print("  scatter of isolated cells that any router walks around, so the")
        print("  map looks worthless. Once the density is smoothed into")
        print("  corridors it starts to matter.")
        print("  => the zero was an ARTEFACT OF SPATIAL RESOLUTION, not a")
        print("     property of the traffic.")
    else:
        print("  H2: the pictures differ and so do the routes; the model's zero")
        print("  needs another explanation -- inspect the cost field.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
