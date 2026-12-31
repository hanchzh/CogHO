#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E6 -- does the value structure survive a LEARNED decision function?

WHY THIS EXISTS
---------------
Every p in the paper is measured under a hand-written reference rule. A
reviewer is entitled to ask whether the conclusion is an artefact of that rule:
a trained model might use the state differently, or use parts of it we ignore.

The claim in Sec. VII is that a learned policy changes the *magnitudes* but not
the *taxonomy*. This script tests the part that is testable offline: replace
the hand-written collision rule with a logistic regression trained on the same
scenes, and ask whether the classifier's accuracy still depends on the track
history.

  static features : nearest-contact distance, own speed, contact count,
                    bearing  (all available WITHOUT track memory)
  track features  : the above, plus per-contact speed, relative speed and
                    closing rate derived from the history window

If AUC(static) ~ AUC(track), the track history would be worthless under a
learned rule too, and the paper's claim would be wrong for this query. If
AUC(track) >> AUC(static), the learned model depends on the same artefact the
rule does -- the value structure is not an artefact of the rule.

Evidence grade: computation over real AIS, with a learned model. It is not a
deep network and does not settle what a large model would do.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_calib as E  # noqa: E402


# --------------------------------------------------------------------------
def auc(y, s):
    """Rank-based AUC (Mann-Whitney), so no threshold has to be chosen."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks over ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def features(scene):
    """Static and track-derived descriptors of the collision situation."""
    own = np.asarray(scene["own"], float)
    own_v = np.asarray(scene["own_v"], float)
    dt = scene.get("dt", E.DT)
    contacts = scene["contacts"]

    if len(contacts) == 0:
        return None, None

    # ---- static: no memory of where contacts came from -------------------
    dists = [np.hypot(c[0] - own[0], c[1] - own[1]) for c in contacts]
    i_near = int(np.argmin(dists))
    c_near = np.asarray(contacts[i_near], float)
    rel = c_near - own
    d_near = float(np.linalg.norm(rel)) + 1e-9
    cosb, sinb = rel[0] / d_near, rel[1] / d_near
    own_speed = float(np.linalg.norm(own_v))

    f_static = [d_near, own_speed, float(len(contacts)), cosb, sinb]

    # ---- track-derived: needs the history window -------------------------
    v_own = own_v
    speeds, rel_speeds, closings = [], [], []
    for (cx, cy), h in zip(contacts, scene["hist"]):
        v = E._short_window_velocity(h, dt)
        speeds.append(float(np.linalg.norm(v)))
        rel_v = v - v_own
        rel_speeds.append(float(np.linalg.norm(rel_v)))
        r = np.array([cx - own[0], cy - own[1]], float)
        nn = np.linalg.norm(r) + 1e-9
        closings.append(float(-(r @ rel_v) / nn))     # >0 means closing
    f_track = f_static + [max(speeds), max(rel_speeds), max(closings)]

    return np.array(f_static), np.array(f_track)


# --------------------------------------------------------------------------
def logreg_fit(X, y, epochs=400, lr=0.35, l2=1e-2):
    """Plain gradient descent on the logistic loss; enough for 5 features."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / len(y) + l2 * w
        w -= lr * g
    return w, mu, sd


def logreg_score(Xtr, ytr, Xte):
    w, mu, sd = logreg_fit(Xtr, ytr)
    Zte = (Xte - mu) / sd
    Zte = np.hstack([Zte, np.ones((len(Zte), 1))])
    return Zte @ w


def cv_auc(X, y, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    scores = np.empty(len(y))
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        scores[te] = logreg_score(X[tr], y[tr], X[te])
    return auc(y, scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ais", required=True)
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()

    data = E.load_ais(args.ais)
    frames, tgrid, _ = E.build_frames(data)
    scenes = E.make_scenes(frames, tgrid, args.scenes, args.seed)
    print(f"[scenes] {len(scenes)}")

    Fs, Ft, y = [], [], []
    for s in scenes:
        lab, _ = E.q1_collision(s, have_tracks=True)
        fs, ft = features(s)
        if fs is None:
            continue
        Fs.append(fs)
        Ft.append(ft)
        y.append(bool(lab))
    Fs, Ft, y = np.array(Fs), np.array(Ft), np.array(y)
    print(f"[data] {len(y)} scenes, positive rate {y.mean():.2f}")

    a_static = cv_auc(Fs, y)
    a_track = cv_auc(Ft, y)
    print("\n" + "=" * 62)
    print("LEARNED collision classifier (logistic regression, 5-fold CV)")
    print(f"  static features only : AUC = {a_static:.3f}")
    print(f"  + track-derived      : AUC = {a_track:.3f}")
    print(f"  gain from the tracks : {a_track - a_static:+.3f}")
    print("=" * 62)

    if a_track - a_static > 0.02:
        print("\nverdict: the learned model depends on the same artefact the")
        print("  hand-written rule does. The value structure is NOT an artefact")
        print("  of the rule -- a policy fitted to the data would also want the")
        print("  track history.")
    else:
        print("\nverdict: the learned model does NOT gain much from the tracks.")
        print("  Under a learned policy the track history would be less valuable")
        print("  than the rule-based measurement suggests -- a real caveat.")

    os.makedirs(args.out, exist_ok=True)
    import csv
    with open(os.path.join(args.out, "learned_q1.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "features", "auc_cv5"])
        w.writerow(["logistic-regression", "static", f"{a_static:.4f}"])
        w.writerow(["logistic-regression", "static+track", f"{a_track:.4f}"])
    print(f"\nwrote {args.out}\\learned_q1.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
