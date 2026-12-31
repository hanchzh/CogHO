#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E0 -- Decision-value calibration for Cognition Handover.

WHAT THIS DOES
--------------
Estimates the coverage matrix p[kappa][j] as the chance-normalised quality
obtained with unit kappa ALONE.  A separate single-removal drop
d[kappa][j] (full state minus leave-one-unit-out) is used by the
conjunctive rule.  p is not a leave-one-out quantity.  The central coverage
model is

    V(S) = sum_j w_j [ 1 - prod_{k in S} (1 - p[k][j]) ]


DESIGN DECISIONS (they matter more than the code)
-------------------------------------------------
1. Perception is NOT state.  The current detection frame is always available;
   what can be lost is *memory*: track history, maps, prior plan.  Removing a
   state unit therefore degrades the agent the way a real amnesiac handover
   would, instead of pretending the sensors died.

2. Scoring uses BALANCED accuracy (mean per-class recall).  Plain accuracy
   would let a degenerate "always answer no" policy score high on the
   collision query, which would make the whole matrix meaningless.

3. The agent plans with the cost model it can build from the state it has, and
   its path is SCORED on the TRUE cost.  Model mismatch, not sensor noise, is
   what makes a missing unit hurt.  This is the standard way to evaluate
   decision quality under information loss.


DATA
----
Real AIS:   --ais path/to/MarineCadastre.csv
            Needs columns: MMSI, BaseDateTime, LAT, LON, SOG, COG
            (MarineCadastre AIS 2023, public domain.)

Synthetic:  run without --ais.  The generator mimics plausible coastal traffic
            so the pipeline can be tested end-to-end, but its output is
            **NOT evidence** -- the script says so loudly on every run.
"""

import argparse
import csv
import heapq
import math
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------
KM = 1000.0
DT = 30.0                 # s, AIS resampling period
HORIZON = 360.0           # s, collision prediction horizon
D_SAFE = 500.0            # m, minimum CPA to count as a risk
HIST_MIN = 30.0 * 60.0    # s, track history held by the traffic/contact state
RANGE = 5.0 * KM          # m, contact association radius

GRID = 40                 # routing grid cells per side
BOX = 20.0 * KM           # m, side of the operating area

# Scene parameters.  These are NOT free knobs to tune until the numbers look
# nice -- they are how bad a congested / low-SNR / off-plan cell is, and they
# should come from the scenario (link budget, clearance rules).  Exposed here
# so that is obvious and repeatable.
SCENE = dict(
    radio_w=10.0,        # cost of a cell below the SNR threshold
    traffic_w=14.0,      # cost per contact in a cell's 3x3 neighbourhood
    plan_w=5.0,          # cost of leaving the cleared corridor
    plan_offset=-8,      # corridor row offset from the straight line
    plan_halfwidth=2,    # corridor half-width in cells
)

# Query weights.  These are a POLICY choice (safety vs mission), not tuning
# knobs: in SAR the two things that matter are not hitting anyone and finding
# the target; routing quality and logistics are secondary.
QKEYS = ("q1", "q2", "q3", "q4")
W = {"q1": 0.40,   # collision risk      -- safety
     "q2": 0.15,   # next-leg routing    -- efficiency
     "q3": 0.10,   # assistance request  -- logistics
     "q4": 0.35}   # target search       -- the mission itself

# state units: what memory can be lost, how big it is
UNITS = {
    "contact_tracks": dict(cls="T", size=0.6e6,  desc="per-contact track history"),
    "traffic_map":    dict(cls="T", size=8.0e6,  desc="30-min density raster"),
    "radio_map":      dict(cls="R", size=1.0e6,  desc="SNR field over the area"),
    "policy_hidden":  dict(cls="D", size=0.5e6,  desc="entry heading / prior plan"),
    "target_belief":  dict(cls="T", size=2.0e2,  desc="SAR target posterior"),
    "platform_state": dict(cls="R", size=1.0e2,  desc="endurance / fuel"),
    "diag_log":       dict(cls="T", size=0.4e6,  desc="diagnostic log (control)"),
}
UNIT_KEYS = list(UNITS)

# target-search grid (cells per side) and detection quality
SEARCH_GRID = 8
DETECT_P = 0.60        # P(observation lands on the true cell)
N_OBS = 5              # observations accumulated into the posterior


# ---------------------------------------------------------------------------
# 1. Data: real AIS or synthetic
# ---------------------------------------------------------------------------
def load_ais(path, max_rows=None):
    """Load MarineCadastre-style AIS into a plain dict-of-arrays."""
    import pandas as pd
    df = pd.read_csv(path, nrows=max_rows,
                     usecols=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG"])
    df["BaseDateTime"] = pd.to_datetime(df["BaseDateTime"], errors="coerce")
    df = df.dropna()
    df = df.sort_values(["MMSI", "BaseDateTime"])
    # Epoch seconds, resolution-independent: pandas >=3.0 may hand back
    # datetime64[us] rather than [ns], and astype("int64")//1e9 then collapses
    # every ~16.7 min onto the same value.
    t_s = ((df["BaseDateTime"] - pd.Timestamp("1970-01-01"))
           // pd.Timedelta("1s")).astype("int64")
    return dict(
        mmsi=df["MMSI"].to_numpy(),
        t=t_s.to_numpy(),
        lat=df["LAT"].to_numpy(),
        lon=df["LON"].to_numpy(),
        sog=df["SOG"].to_numpy(),
        cog=df["COG"].to_numpy(),
    )


def synth_ais(n_ships=60, minutes=180, seed=0):
    """Plausible coastal traffic.  NOT evidence -- for pipeline testing only."""
    rng = np.random.default_rng(seed)
    n_steps = int(minutes * 60 / DT)
    t0 = 1_700_000_000

    out = {k: [] for k in ("mmsi", "t", "lat", "lon", "sog", "cog")}
    for m in range(n_ships):
        lat = 58.30 + rng.uniform(-0.09, 0.09)      # Juneau-ish
        lon = -134.42 + rng.uniform(-0.12, 0.12)
        crs = rng.uniform(0, 360)
        spd = rng.uniform(2, 15)                    # knots
        for i in range(n_steps):
            crs += rng.normal(0, 1.2)               # gentle wander
            spd = float(np.clip(spd + rng.normal(0, 0.08), 1.0, 18.0))
            rad = math.radians(crs)
            dm = spd * 1852.0 / 3600.0 * DT         # metres this step
            lat += dm * math.cos(rad) / 111_320.0
            lon += dm * math.sin(rad) / (111_320.0 * math.cos(math.radians(lat)))
            out["mmsi"].append(m)
            out["t"].append(t0 + int(i * DT))
            out["lat"].append(lat)
            out["lon"].append(lon)
            out["sog"].append(spd)
            out["cog"].append(crs % 360)
    return {k: np.asarray(v) for k, v in out.items()}


def to_local_xy(lat, lon, lat0, lon0):
    """Equirectangular projection -- fine at 20 km scale."""
    x = (lon - lon0) * 111_320.0 * math.cos(math.radians(lat0))
    y = (lat - lat0) * 111_320.0
    return x, y


# ---------------------------------------------------------------------------
# 2. Geometry helpers
# ---------------------------------------------------------------------------
def cpa_tcpa(rel_pos, rel_vel):
    """Closest point of approach between two constant-velocity movers."""
    vv = float(rel_vel @ rel_vel)
    if vv < 1e-9:
        return float(np.linalg.norm(rel_pos)), 0.0
    t = -float(rel_pos @ rel_vel) / vv
    t = max(0.0, t)
    d = float(np.linalg.norm(rel_pos + rel_vel * t))
    return d, t


def knot_vel(sog_kn, cog_deg):
    """AIS motion vector in m/s (east, north)."""
    v = sog_kn * 1852.0 / 3600.0
    r = math.radians(cog_deg)
    return np.array([v * math.sin(r), v * math.cos(r)])


# ---------------------------------------------------------------------------
# 3. Scene extraction
# ---------------------------------------------------------------------------
def build_frames(data):
    """Group by timestamp, return {t: {mmsi: (x, y, sog, cog)}} plus t grid."""
    t = data["t"]
    uniq = np.unique(t)
    lat0, lon0 = float(np.mean(data["lat"])), float(np.mean(data["lon"]))
    x, y = to_local_xy(data["lat"], data["lon"], lat0, lon0)
    frames = {int(tt): {} for tt in uniq}
    for i in range(len(t)):
        frames[int(t[i])][int(data["mmsi"][i])] = (
            float(x[i]), float(y[i]), float(data["sog"][i]), float(data["cog"][i]))
    return frames, uniq, (lat0, lon0)


def make_scenes(frames, tgrid, n_scenes, seed):
    rng = np.random.default_rng(seed)
    # Real AIS is not sampled at DT; derive the actual spacing so that history
    # and horizon keep their PHYSICAL meaning (30 min, 6 min) instead of
    # silently assuming 30 s frames.
    dt_med = float(np.median(np.diff(tgrid))) if len(tgrid) > 2 else DT
    dt_med = max(dt_med, 1.0)
    hist_steps = max(2, int(round(HIST_MIN / dt_med)))
    fut_steps = max(1, int(round(HORIZON / dt_med)))
    scenes = []
    tries = 0
    while len(scenes) < n_scenes and tries < n_scenes * 60:
        tries += 1
        i = int(rng.integers(hist_steps, len(tgrid) - fut_steps - 1))
        tt = int(tgrid[i])
        present = frames[tt]
        if len(present) < 2:
            continue
        ids = list(present)
        own = int(rng.choice(ids))
        ox, oy, osog, ocog = present[own]
        # A vessel always knows its OWN motion (GPS/gyro), so own velocity is
        # perception, not memory.  Treating own ship as stationary -- as the
        # first version did -- is simply wrong: CPA involves two movers.
        own_v = knot_vel(osog, ocog)

        contacts, hist, truth_v = [], [], []
        for m in ids:
            if m == own:
                continue
            cx, cy, _, _ = present[m]
            d = math.hypot(cx - ox, cy - oy)
            if d > RANGE or d < 50.0:
                continue
            # history of this contact (for the agent's velocity estimate)
            h = []
            for k in range(i - hist_steps + 1, i + 1):
                p = frames[int(tgrid[k])].get(m)
                if p is not None:
                    h.append((k, p[0], p[1]))
            if len(h) < 5:
                continue
            contacts.append((m, cx, cy))
            hist.append(np.asarray(h, dtype=float))
            truth_v.append(knot_vel(present[m][2], present[m][3]))

        if not contacts:
            continue
        scenes.append(dict(
            i=i, tt=tt, dt=dt_med,
            own=np.array([ox, oy]),
            own_v=own_v,
            contacts=np.asarray([(c[1], c[2]) for c in contacts], dtype=float),
            hist=hist,
            truth_v=np.asarray(truth_v, dtype=float),
            grid_t=tgrid,
        ))
    return scenes


# ---------------------------------------------------------------------------
# 4. Queries
# ---------------------------------------------------------------------------
TRACK_WINDOW = 5          # fixes used for the short-window velocity estimate

# ---------------------------------------------------------------------------
# Implementation switch.  The decision functions are OUR choices, so p may be a
# property of the (state, decision-function) PAIR rather than of the state.
# "A" and "B" are two genuinely different implementations, used to measure how
# much of the value structure survives when the implementation changes.
#
#   A: straight-line CPA from a least-squares velocity; route cost = SUM of
#      cell costs; (q3, q4 as written)
#   B: circular-arc (constant turn rate) propagation sampled over the horizon;
#      route cost = MAX cell cost along the path (bottleneck routing)
#
# Ground truth is NOT changed by the switch -- a robustness study must hold the
# truth fixed and vary only the decision-maker.
# ---------------------------------------------------------------------------
IMPL = "A"


def set_impl(tag):
    global IMPL
    if tag not in ("A", "B"):
        raise ValueError("impl must be 'A' or 'B'")
    IMPL = tag


def _ctr_params(h, dt):
    """Velocity and turn rate from the tail of a track."""
    tail = h[-TRACK_WINDOW:] if len(h) >= TRACK_WINDOW else h
    if len(tail) < 3:
        return np.zeros(2), 0.0
    t = tail[:, 0] * dt
    vx = np.gradient(tail[:, 1], t)
    vy = np.gradient(tail[:, 2], t)
    v = np.array([vx.mean(), vy.mean()])
    hd = np.unwrap(np.arctan2(vx, vy))
    span = max(float(t[-1] - t[0]), 1e-9)
    omega = float(np.clip((hd[-1] - hd[0]) / span, -0.02, 0.02))  # rad/s
    return v, omega


def _arc_pos(p0, v, omega, tau):
    """Position after tau seconds of constant turn."""
    speed = float(np.linalg.norm(v))
    if speed < 1e-6:
        return p0.copy()
    if abs(omega) < 1e-7:
        return p0 + v * tau
    th0 = math.atan2(v[1], v[0])
    th = th0 + omega * tau
    r = speed / omega
    return np.array([p0[0] + (np.sin(th) - np.sin(th0)) * r,
                     p0[1] - (np.cos(th) - np.cos(th0)) * r])


def _min_sep_sampled(own, own_v, cpos, prop, horizon, n=24):
    best = np.inf
    for s in range(n + 1):
        tau = horizon * s / n
        d = float(np.linalg.norm(prop(tau) - (own + own_v * tau)))
        best = min(best, d)
    return best



def _short_window_velocity(h, dt):
    """Velocity from the most recent fixes only.

    A constant-velocity extrapolation is valid over a few minutes, not over
    half an hour: real vessels manoeuvre, and a least-squares fit across 30 min
    averages the turns away.  Using the tail of the track is the physically
    defensible estimator for a short prediction horizon.
    """
    tail = h[-TRACK_WINDOW:] if len(h) >= TRACK_WINDOW else h
    if len(tail) < 2:
        return np.zeros(2)
    t = tail[:, 0] * dt
    A = np.vstack([t - t.mean(), np.ones_like(t)]).T
    mx = np.linalg.lstsq(A, tail[:, 1], rcond=None)[0][0]
    my = np.linalg.lstsq(A, tail[:, 2], rcond=None)[0][0]
    return np.array([mx, my])


def _cpa_within(rel_pos, rel_v, horizon):
    """Closest approach, but only counting encounters inside the horizon."""
    cpa, tcpa = cpa_tcpa(rel_pos, rel_v)
    if tcpa > horizon:
        # the closest point happens after the horizon: what matters is the
        # separation we actually reach inside it
        return float(np.linalg.norm(rel_pos + rel_v * horizon))
    return cpa


def q1_collision(scene, have_tracks):
    """Collision risk: returns (TRUE label, agent score).

    The agent's score is -min_cpa over its contacts, so higher = riskier.
    Scoring the decision by a continuous quantity instead of a hard boolean
    avoids comparing two detectors at arbitrary, differently-calibrated
    thresholds -- a hard threshold makes small velocity errors flip borderline
    cases, which unfairly rewards the conservative "assume stationary" model.

    Physics: both vessels move (CPA involves two movers), own velocity comes
    from the vessel's own sensors, and the contact velocity must come from
    track memory.  Without that memory the contact cannot be predicted, so it
    is treated as stationary.
    """
    own = scene["own"]
    own_v = scene["own_v"]
    dt = scene.get("dt", DT)

    true_min = np.inf
    for (cx, cy), v in zip(scene["contacts"], scene["truth_v"]):
        d = _cpa_within(np.array([cx - own[0], cy - own[1]]), v - own_v, HORIZON)
        true_min = min(true_min, d)
    label = bool(true_min < D_SAFE)

    agent_min = np.inf
    for (cx, cy), h in zip(scene["contacts"], scene["hist"]):
        if not have_tracks:
            v, om = np.zeros(2), 0.0
        elif IMPL == "A":
            v, om = _short_window_velocity(h, dt), 0.0
        else:
            v, om = _ctr_params(h, dt)
        if IMPL == "B" and have_tracks:
            d = _min_sep_sampled(own, own_v, np.array([cx, cy]),
                                 lambda tau: _arc_pos(np.array([cx, cy]), v, om, tau),
                                 HORIZON)
        else:
            d = _cpa_within(np.array([cx - own[0], cy - own[1]]), v - own_v,
                            HORIZON)
        agent_min = min(agent_min, d)
    score = -agent_min if np.isfinite(agent_min) else -1e9
    return label, score


def _dijkstra(cost, src, dst):
    """Cheap 4-neighbour Dijkstra on a small grid.  Returns (cost, path)."""
    n = cost.shape[0]
    INF = float("inf")
    dist = np.full((n, n), INF)
    prev = -np.ones((n, n, 2), dtype=int)
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        if (r, c) == dst:
            break
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                nd = d + cost[nr, nc]
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    prev[nr, nc] = (r, c)
                    heapq.heappush(pq, (nd, (nr, nc)))
    if not np.isfinite(dist[dst]):
        return INF, []
    path = [dst]
    cur = dst
    while cur != src:
        pr, pc = prev[cur]
        cur = (int(pr), int(pc))
        path.append(cur)
    return float(dist[dst]), path[::-1]


def _densities(scene):
    """Two different traffic pictures, and the difference is the whole point.

    now  : what the sensors see in this frame -- available even with no memory.
    hist : the 30-minute accumulation, which is what a traffic MAP actually is.
           It is smoother and predictive; the instantaneous picture is a
           jittery sample of where traffic happens to be.

    An agent that lost the map still sees `now`, so it can still plan -- just
    on a much worse estimate of where traffic will be.
    """
    now = np.zeros((GRID, GRID))
    for (cx, cy) in scene["contacts"]:
        r = int(np.clip(cy / BOX * GRID, 0, GRID - 1))
        c = int(np.clip(cx / BOX * GRID, 0, GRID - 1))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < GRID and 0 <= cc < GRID:
                    now[rr, cc] += 1.0

    hist = np.zeros((GRID, GRID))
    for h in scene["hist"]:
        for _, hx, hy in h:
            r = int(np.clip(hy / BOX * GRID, 0, GRID - 1))
            c = int(np.clip(hx / BOX * GRID, 0, GRID - 1))
            hist[r, c] += 1.0
    # normalise so the two pictures are comparable in magnitude
    if now.max() > 0:
        now = now / now.max()
    if hist.max() > 0:
        hist = hist / hist.max()
    return now, hist


def _fields(scene, seed=0):
    """Build the cost-field components.  Deterministic given the scene."""
    rng = np.random.default_rng(abs(hash((scene["tt"], seed))) % (2**32))
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    phase = rng.uniform(0, 6.28)
    snr = 0.5 + 0.5 * np.sin(3.0 * xx / GRID + phase) * np.cos(2.2 * yy / GRID)
    radio_pen = SCENE["radio_w"] * (snr < 0.35)

    dens_now, dens_hist = _densities(scene)
    traffic_now = SCENE["traffic_w"] * dens_now
    traffic_hist = SCENE["traffic_w"] * dens_hist

    # cleared corridor, deliberately OFFSET from the straight line so that
    # honouring the plan costs something.  An agent that lost policy_hidden
    # does not know the corridor and takes the (locally shorter) direct path,
    plan_row = GRID // 2 + SCENE["plan_offset"]
    plan_pen = SCENE["plan_w"] * (np.abs(yy - plan_row) > SCENE["plan_halfwidth"])
    return radio_pen, traffic_now, traffic_hist, plan_pen


def _dijkstra_bottleneck(cost, src, dst):
    """Minimise the WORST cell cost along the path (min-max / bottleneck).

    An alternative routing principle: care about the single most dangerous cell
    rather than the total exposure.  Used as implementation B for q2.  Returns
    (bottleneck_cost, path).
    """
    n = cost.shape[0]
    INF = float("inf")
    dist = np.full((n, n), INF)
    prev = -np.ones((n, n, 2), dtype=int)
    dist[src] = float(cost[src])
    pq = [(dist[src], src)]
    seen = np.zeros((n, n), dtype=bool)
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if seen[r, c]:
            continue
        seen[r, c] = True
        if (r, c) == dst:
            break
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and not seen[nr, nc]:
                nd = max(d, float(cost[nr, nc]))
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    prev[nr, nc] = (r, c)
                    heapq.heappush(pq, (nd, (nr, nc)))
    if not np.isfinite(dist[dst]):
        return INF, []
    path, cur = [dst], dst
    while cur != src:
        pr, pc = prev[cur]
        if pr < 0:
            return float(dist[dst]), [dst]
        cur = (int(pr), int(pc))
        path.append(cur)
    return float(dist[dst]), path[::-1]


def q2_routing(scene, have_radio, have_traffic, have_policy):
    """Does the agent's route achieve near-optimal TRUE cost?

    The agent optimises the cost model it can build from the state it holds,
    but its chosen path is scored on the complete true cost.  Information loss
    therefore shows up as model mismatch, which is the realistic failure mode.
    """
    radio_pen, traffic_now, traffic_hist, plan_pen = _fields(scene)
    # truth: the best available picture of where traffic will be, i.e. the
    # accumulated map.  That is the standard against which routing is judged.
    truth_field = 1.0 + radio_pen + traffic_hist + plan_pen

    agent_field = np.ones((GRID, GRID))
    if have_radio:
        agent_field = agent_field + radio_pen
    # with the map: accumulated picture; without it: only this frame's contacts
    agent_field = agent_field + (traffic_hist if have_traffic else traffic_now)
    if have_policy:
        agent_field = agent_field + plan_pen

    src, dst = (GRID // 2, 0), (GRID // 2, GRID - 1)

    if IMPL == "B":
        # Bottleneck routing: the vessel minimises the WORST cell on its route,
        # not the sum.  A different objective, so each implementation is scored
        # against its own notion of an optimal route.
        opt_cost, opt_path = _dijkstra_bottleneck(truth_field, src, dst)
        _, agt_path = _dijkstra_bottleneck(agent_field, src, dst)
        if not opt_path or not agt_path:
            return 0.0, 0.0
        return float(opt_cost), float(max(truth_field[r, c] for r, c in agt_path))

    _, opt_path = _dijkstra(truth_field, src, dst)
    _, agt_path = _dijkstra(agent_field, src, dst)
    if not opt_path or not agt_path:
        return 0.0, 0.0
    true_opt = float(sum(truth_field[r, c] for r, c in opt_path))
    true_agt = float(sum(truth_field[r, c] for r, c in agt_path))
    return true_opt, true_agt


def q4_target_search(scene, have_belief, seed=0):
    """Where to search next: does the agent pick the cell holding the target?

    The belief is a Bayesian posterior over SEARCH_GRID^2 cells, updated from
    N_OBS noisy detections.  Losing target_belief means starting from a uniform
    prior every step, i.e. searching at chance level -- which is exactly what a
    handover without state transfer does to a SAR mission.
    """
    rng = np.random.default_rng(abs(hash((scene["tt"], 11, seed))) % (2**32))
    n = SEARCH_GRID * SEARCH_GRID
    c_true = int(rng.integers(0, n))

    if not have_belief:
        pred = 0                      # uniform prior -> arbitrary first cell
        return c_true, pred

    # likelihood L(o | c) = DETECT_P if o == c else (1 - DETECT_P)/(n - 1)
    post = np.full(n, 1.0 / n)
    # implementation B forgets: every step the running posterior is flattened
    # before the new evidence is folded in, so only recent detections dominate.
    # That is a different belief-update rule, not a different noise level.
    gamma = 1.0 if IMPL == "A" else 0.55
    for _ in range(N_OBS):
        obs = c_true if rng.random() < DETECT_P else int(rng.integers(0, n))
        lik = np.full(n, (1.0 - DETECT_P) / (n - 1))
        lik[obs] = DETECT_P
        if gamma < 1.0:
            post = post ** gamma
            post /= post.sum()
        post = post * lik
        post /= post.sum()
    return c_true, int(np.argmax(post))


def q3_assistance(scene, have_platform, seed=0):
    """Does the agent correctly decide to request assistance?

    A: hours-of-endurance criterion at a nominal 6 kn with a 25% reserve.
    B: range criterion at the vessel's ACTUAL speed (floored at 4 kn so a
       moored contact does not degenerate the label) with a 30% reserve.
    Both are defensible; they disagree on which cases count as "needs help".
    """
    rng = np.random.default_rng(abs(hash((scene["tt"], 7, seed))) % (2**32))
    endurance_h = float(rng.uniform(0.5, 6.0))     # hours of fuel left
    dist_km = float(np.hypot(scene["own"][0], scene["own"][1]) / KM)

    if IMPL == "A":
        hours_home = dist_km / (6.0 * 1.852)       # at 6 kn
        truth = endurance_h < hours_home * 1.25
    else:
        v_kn = float(np.linalg.norm(scene["own_v"])) / 0.514444
        v_eff = max(v_kn, 4.0)
        range_nm = endurance_h * v_eff
        dist_nm = dist_km / 1.852
        truth = range_nm < dist_nm * 1.30

    if have_platform:
        pred = truth                          # can compute it
    else:
        pred = False                          # cannot know -> default "no"
    return truth, pred


# ---------------------------------------------------------------------------
# 5. Evaluation: full state vs leave-one-out
# ---------------------------------------------------------------------------
def _auc(scores, labels):
    """Rank-based AUC.  Threshold-free, so two predictors with different
    operating points can be compared fairly."""
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s = np.asarray(scores, dtype=float)
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if len(uniq) < len(s):
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    r_pos = ranks[labels].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def scene_records(scenes, present):
    """Per-scene outcomes, so any subset can be RE-aggregated cheaply.

    Bootstrap resampling over scenes is only affordable if the scene-level
    outcomes are computed once, instead of re-running the whole pipeline for
    every resample (which would take hours).
    """
    have = {k: (k in present) for k in UNIT_KEYS}
    rec = dict(q1_score=[], q1_label=[], q2_ok=[], q3_t=[], q3_p=[], q4_ok=[])
    for s in scenes:
        lab1, sc1 = q1_collision(s, have["contact_tracks"])
        rec["q1_label"].append(bool(lab1))
        rec["q1_score"].append(float(sc1))

        t2, a2 = q2_routing(s, have["radio_map"], have["traffic_map"],
                            have["policy_hidden"])
        rec["q2_ok"].append(bool(a2 <= 1.10 * t2))

        t3, p3 = q3_assistance(s, have["platform_state"])
        rec["q3_t"].append(bool(t3))
        rec["q3_p"].append(bool(p3))

        t4, p4 = q4_target_search(s, have["target_belief"])
        rec["q4_ok"].append(bool(p4 == t4))
    return {k: np.asarray(v) for k, v in rec.items()}


def aggregate(rec, idx=None):
    """Per-scene records -> the four quality numbers.

    q1 = AUC (threshold-free), q3 = balanced accuracy, q2/q4 = hit rate.
    """
    if idx is None:
        idx = np.arange(len(rec["q1_score"]))
    out = {}
    out["q1"] = _auc(rec["q1_score"][idx], rec["q1_label"][idx])
    out["q2"] = float(rec["q2_ok"][idx].mean())

    t = rec["q3_t"][idx]
    p = rec["q3_p"][idx]
    tp = float(np.sum(t & p))
    fn = float(np.sum(t & ~p))
    tn = float(np.sum(~t & ~p))
    fp = float(np.sum(~t & p))
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    out["q3"] = 0.5 * (tpr + tnr)
    out["q4"] = float(rec["q4_ok"][idx].mean())
    return out


def calibrate(scenes, n_boot=200, seed=0):
    """Estimate p (sufficiency), drop (necessity), and bootstrap CIs.

    p[kappa][j] = chance-normalised quality with unit kappa ALONE.
    drop[kappa][j] = full-state quality minus leave-one-out quality.

    The CI resamples SCENES (not decisions), so it reflects which encounters
    the data happened to contain -- the dominant source of uncertainty here.
    """
    cache = {}

    def rec(subset):
        key = tuple(sorted(subset))
        if key not in cache:
            cache[key] = scene_records(scenes, list(key))
        return cache[key]

    base = aggregate(rec(()))
    full_raw = aggregate(rec(UNIT_KEYS))

    n = len(scenes)
    rng = np.random.default_rng(seed)
    boot = [rng.integers(0, n, n) for _ in range(n_boot)]

    def norm(raw):
        out = {}
        for q in QKEYS:
            denom = max(1.0 - base[q], 1e-9)
            out[q] = float(np.clip((raw[q] - base[q]) / denom, 0.0, 1.0))
        return out

    full = norm(full_raw)
    cold = {q: i for i, q in enumerate(QKEYS)}

    singles, loo, rows = {}, {}, []
    for k in UNIT_KEYS:
        r1 = rec([k])
        r2 = rec([x for x in UNIT_KEYS if x != k])
        singles[k] = norm(aggregate(r1))
        loo[k] = norm(aggregate(r2))

        # bootstrap distribution for p[:, k]
        d = np.array([[norm(aggregate(r1, b))[q] for q in QKEYS]
                      for b in boot])
        ci = {}
        for q in QKEYS:
            lo, hi = np.percentile(d[:, cold[q]], [2.5, 97.5])
            ci[q] = (float(lo), float(hi))

        rows.append(dict(
            unit=k, cls=UNITS[k]["cls"], size_mb=UNITS[k]["size"] / 1e6,
            p=dict(singles[k]), p_ci=ci,
            drop={q: full[q] - loo[k][q] for q in QKEYS},
        ))

    return dict(base=base, full=full, full_raw=full_raw, single=singles,
                loo=loo, rows=rows, n_boot=n_boot)


# ---------------------------------------------------------------------------
# 6. Value model + figures
# ---------------------------------------------------------------------------
# How a query composes from its state units.
#   "union" -- redundant evidence: any one unit can carry the query, so the
#              value is the probability that at least one is present.
#   "conj"  -- the query needs several aspects known AT ONCE, so the value is
#              the product of what survives; one missing aspect degrades it.
# Mixing the two is why the union-only model reported q2 = 0.47 while the
# measurement said 1.00: routing is a conjunction, not a redundancy.
QUERY_RULE = {"q1": "union", "q2": "conj", "q3": "union", "q4": "union"}


def value(pmat, dmat, active):
    """Decision value of a retained set, using each query's own rule.

    union : V_j = 1 - prod_{k in S} (1 - p_kj)
    conj  : V_j = prod_{k not in S} (1 - d_kj)
            anchored to the MEASURED single-removal drops, which it reproduces
            exactly by construction; multi-removal is an approximation.
    """
    per_q = {}
    for q in QKEYS:
        if QUERY_RULE.get(q, "union") == "union":
            miss = 1.0
            for k in active:
                miss *= (1.0 - pmat[k][q])
            per_q[q] = 1.0 - miss
        else:
            comp = 1.0
            for k in UNIT_KEYS:
                if k not in active:
                    comp *= (1.0 - dmat[k][q])
            per_q[q] = comp
    return sum(W[q] * per_q[q] for q in per_q), per_q


def tail_marginals(pmat, dmat):
    v_full, _ = value(pmat, dmat, UNIT_KEYS)
    out = {}
    for k in UNIT_KEYS:
        rest = [x for x in UNIT_KEYS if x != k]
        v_wo, _ = value(pmat, dmat, rest)
        out[k] = v_full - v_wo
    return v_full, out


def write_csvs(cal, outdir):
    pm = {r["unit"]: r["p"] for r in cal["rows"]}
    dm = {r["unit"]: r["drop"] for r in cal["rows"]}
    with open(os.path.join(outdir, "calibration.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit"] + list(QKEYS) + ["note"])
        for r in cal["rows"]:
            w.writerow([r["unit"]] + [f"{r['p'][q]:.4f}" for q in QKEYS]
                       + [UNITS[r["unit"]]["desc"]])
    v_full, marg = tail_marginals(pm, dm)
    with open(os.path.join(outdir, "accuracy_table.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit", "cls", "size_mb"]
                   + [f"p_{q}" for q in QKEYS]
                   + [f"p_{q}_lo" for q in QKEYS]
                   + [f"p_{q}_hi" for q in QKEYS]
                   + [f"drop_{q}" for q in QKEYS]
                   + ["dV", "dV_per_MB"])
        for r in cal["rows"]:
            dv = marg[r["unit"]]
            w.writerow([r["unit"], r["cls"], f"{r['size_mb']:.6f}"]
                       + [f"{r['p'][q]:.4f}" for q in QKEYS]
                       + [f"{r['p_ci'][q][0]:.4f}" for q in QKEYS]
                       + [f"{r['p_ci'][q][1]:.4f}" for q in QKEYS]
                       + [f"{r['drop'][q]:.4f}" for q in QKEYS]
                       + [f"{dv:.4f}", f"{dv / r['size_mb']:.4f}"])
    return v_full, marg


def make_figures(cal, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    rows = cal["rows"]
    pmat = {r["unit"]: r["p"] for r in rows}
    order = sorted(UNIT_KEYS,
                   key=lambda k: -sum(pmat[k][q] for q in QKEYS))
    M = np.array([[pmat[k][q] for q in QKEYS] for k in order])

    fig, ax = plt.subplots(figsize=(4.3, 2.9))
    im = ax.imshow(M, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(QKEYS)))
    ax.set_xticklabels(["Collision\nrisk", "Next-leg\nrouting",
                        "Assistance", "Target\nsearch"])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{k}  [{UNITS[k]['cls']}]" for k in order],
                       fontsize=6.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=6.5, color="black" if M[i, j] < 0.6 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                 label="coverage $p_{\\kappa j}$")
ax.set_title("Measured single-unit coverage (unit alone)", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "fig5_coverage." + ext), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)

    # --- value vs size ---------------------------------------------------
    dmat = {r["unit"]: r["drop"] for r in rows}
    v_full, marg = tail_marginals(pmat, dmat)
    xs = [UNITS[k]["size"] / 1e6 for k in UNIT_KEYS]
    ys = [marg[k] for k in UNIT_KEYS]
    cls = [UNITS[k]["cls"] for k in UNIT_KEYS]
    colors = {"R": "#4a6fa5", "T": "#c1594b", "D": "#7a7a7a"}

    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for k, x, y, c in zip(UNIT_KEYS, xs, ys, cls):
        ax.scatter(x, y, s=32, color=colors[c], zorder=3)
        ax.annotate(k, (x, y), fontsize=6, xytext=(4, 3),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("state unit size (MB)")
    ax.set_ylabel("marginal decision value $\\Delta V$")
    ax.set_title("Value is not size", fontsize=8)
    for c, lab in colors.items():
        ax.scatter([], [], color=lab, label=f"class {c}", s=24)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "fig5b_value_vs_size." + ext),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    return v_full, marg


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="E0 decision-value calibration")
    ap.add_argument("--ais", help="MarineCadastre AIS csv (omit for synthetic)")
    ap.add_argument("--rows", type=int, default=2_000_000,
                    help="max AIS rows to read")
    ap.add_argument("--scenes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.ais:
        print(f"[data] loading {args.ais} ...")
        data = load_ais(args.ais, args.rows)
        tag = "AIS"
    else:
        print("=" * 68)
        print("  WARNING: no --ais given -> SYNTHETIC tracks.")
        print("  The numbers below are NOT evidence and must not enter a paper.")
        print("  Use them only to check that the pipeline runs.")
        print("=" * 68)
        data = synth_ais(seed=args.seed)
        tag = "SYNTHETIC"

    frames, tgrid, _ = build_frames(data)
    print(f"[data] {tag}: {len(data['mmsi'])} records, "
          f"{len(tgrid)} timestamps, {len(np.unique(data['mmsi']))} vessels")

    scenes = make_scenes(frames, tgrid, args.scenes, args.seed)
    print(f"[scenes] {len(scenes)} usable scenes")
    if len(scenes) < 30:
        print("!! too few scenes -- check the data span / density")
        return 2

    cal = calibrate(scenes)
    print("\n[quality per query]")
    print(f"  {'query':6s}{'weight':>8s}{'no-state':>10s}"
          f"{'full-raw':>10s}{'full-norm':>11s}")
    for q in QKEYS:
        print(f"  {q:6s}{W[q]:8.2f}{cal['base'][q]:10.3f}"
              f"{cal['full_raw'][q]:10.3f}{cal['full'][q]:11.3f}")

    v_full, marg = write_csvs(cal, args.out)
    v_full, marg = make_figures(cal, args.out)

    print("\n[p[kappa][j]  -- quality with that unit ALONE, 95% CI in brackets]")
    print(f"{'unit':16s}{'cls':4s}{'size(MB)':>10s}"
          + "".join(f"{q:>19s}" for q in QKEYS)
          + f"{'dV':>9s}{'dV/MB':>10s}")
    for r in sorted(cal["rows"], key=lambda z: -marg[z["unit"]]):
        cells = []
        for q in QKEYS:
            lo, hi = r["p_ci"][q]
            cells.append(f"{r['p'][q]:8.3f} [{lo:.2f},{hi:.2f}]")
        print(f"{r['unit']:16s}{r['cls']:4s}{r['size_mb']:10.5f}"
              + "".join(cells)
              + f"{marg[r['unit']]:9.4f}"
              + f"{marg[r['unit']]/r['size_mb']:10.2f}")

    print("\n[drop[kappa][j]  -- full state minus leave-one-out]")
    print(f"{'unit':16s}{'cls':4s}{'size(MB)':>10s}"
          + "".join(f"{q:>8s}" for q in QKEYS))
    for r in sorted(cal["rows"], key=lambda z: -max(z["drop"].values())):
        print(f"{r['unit']:16s}{r['cls']:4s}{r['size_mb']:10.5f}"
              + "".join(f"{r['drop'][q]:8.3f}" for q in QKEYS))

    print(f"\n[V_full] {v_full:.4f}")

    pos = {k: v for k, v in marg.items() if v > 1e-6}
    if len(pos) >= 2:
        dens = {k: v / (UNITS[k]["size"] / 1e6) for k, v in pos.items()}
        ratio = max(dens.values()) / min(dens.values())
        print(f"[density spread] {ratio:,.0f}x over the {len(pos)} units that "
              f"carry value  (Go/No-Go: need >=100x)")
    else:
        print("[density spread] n/a -- fewer than two units carry value")

    dead = [r["unit"] for r in cal["rows"] if max(r["p"].values()) < 1e-6
            and max(r["drop"].values()) < 1e-6]
    control = [u for u in dead if u == "diag_log"]
    dead = [u for u in dead if u != "diag_log"]
    if control:
        print("[control unit] diag_log contributes 0 -- expected, and it is the")
        print("  sanity check that the method is not picking up irrelevant bytes.")
    if dead:
        print(f"[no measured effect] {', '.join(dead)}")
        print("  -> no query exercises these units. Either wire them to a")
        print("     decision or drop them from the taxonomy before the paper.")

    # units that only pay off in combination: useless alone, costly to lose
    compl = [r["unit"] for r in cal["rows"]
             if max(r["p"].values()) < 0.05 and max(r["drop"].values()) > 0.05]
    if compl:
        print(f"[complementary units] {', '.join(compl)}")
        print("  -> the union/coverage model undervalues these; report them")
        print("     via the drop column and flag the model limitation.")

    print(f"\nwrote: {', '.join(sorted(os.listdir(args.out)))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
