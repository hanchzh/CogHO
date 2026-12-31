#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Deterministic small agent tasks from the filtered Puget Sound AIS day.

The point of these tasks is *state*: the fact needed to answer is returned by
a tool at the old edge node and is not available after handover.  We use real
AIS positions for the ownship/contacts and deterministic derived facts for the
four task families.
"""

import argparse
import csv
import json
import math
import random
from collections import defaultdict


def load_by_time(path):
    by_time = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                by_time[r["BaseDateTime"]].append({
                    "mmsi": r["MMSI"],
                    "lat": float(r["LAT"]),
                    "lon": float(r["LON"]),
                    "sog": float(r["SOG"]),
                    "cog": float(r["COG"]),
                })
            except (KeyError, ValueError):
                continue
    return by_time


def _nm_xy(lat0, lon0, lat, lon):
    x = (lon - lon0) * 60.0 * math.cos(math.radians(lat0))
    y = (lat - lat0) * 60.0
    return x, y


def _vel(sog, cog):
    rad = math.radians(cog)
    return sog * math.sin(rad), sog * math.cos(rad)


def cpa(own, other):
    x, y = _nm_xy(own["lat"], own["lon"], other["lat"], other["lon"])
    ox, oy = _vel(own["sog"], own["cog"])
    cx, cy = _vel(other["sog"], other["cog"])
    vx, vy = cx - ox, cy - oy
    vv = vx * vx + vy * vy
    if vv < 1e-9:
        return math.hypot(x, y), 0.0, 0.0
    tcpa_h = max(0.0, -(x * vx + y * vy) / vv)
    dx, dy = x + vx * tcpa_h, y + vy * tcpa_h
    dist = math.hypot(dx, dy)
    bearing = (math.degrees(math.atan2(x, y)) + 360.0) % 360.0
    rel = (bearing - own["cog"] + 360.0) % 360.0
    return dist, tcpa_h * 60.0, rel


def make_scene(own, contacts, t, sid, seed):
    risks = []
    for c in contacts:
        d, tcpa_min, bearing = cpa(own, c)
        # avoid the degenerate t=0 "already on top of each other" cases
        if 0.5 <= tcpa_min <= 10.0 and 0.03 <= d <= 0.5:
            risks.append((d, tcpa_min, bearing, c))
    risks.sort(key=lambda x: (x[0], x[1]))
    rng = random.Random(seed * 1000 + sid)
    # route costs and fuel reserve are deterministic derived facts, not AIS
    n = len(contacts)
    a_cost = round(8.0 + 0.22 * n + 0.12 * rng.random(), 2)
    b_cost = round(9.5 + 0.18 * n + 0.16 * rng.random(), 2)
    # balance the route answer: sometimes make A cheaper, sometimes B
    if abs(a_cost - b_cost) < 1.0:
        b_cost = round(a_cost + 1.2 + rng.random(), 2)
    if sid % 2 == 0:
        a_cost, b_cost = b_cost, a_cost
    distance_nm = round(7.0 + rng.random() * 12.0, 2)
    speed_kn = max(6.0, own["sog"] if own["sog"] > 1 else 8.0)
    required_hours = round(distance_nm / speed_kn, 2)
    # balance the assistance label: half below 0.5 h, half above
    reserve_hours = (round(0.05 + rng.random() * 0.40, 2) if rng.random() < 0.5
                     else round(0.60 + rng.random() * 2.50, 2))
    fuel_hours = round(required_hours + reserve_hours, 2)
    # search posterior: 4 sectors, deterministic, one clear maximum
    # balance the four search sectors over scenes
    sector = ("N", "E", "S", "W")[sid % 4]
    rest = [round(0.10 + rng.random() * 0.20, 3) for _ in range(3)]
    s = sum(rest)
    probs = {k: round(v * (1.0 - 0.45) / s, 3)
             for k, v in zip([k for k in ("N", "E", "S", "W") if k != sector], rest)}
    probs[sector] = round(1.0 - sum(probs.values()), 3)
    best = risks[0] if risks else None
    if best:
        d, tcpa_min, rel, c = best
        action = "turn_starboard" if rel < 180.0 else "turn_port"
        collision = {"contact": c["mmsi"], "cpa_nm": round(d, 3),
                     "tcpa_min": round(tcpa_min, 1),
                     "bearing_deg": round(rel, 1), "action": action}
    else:
        collision = {"contact": None, "cpa_nm": None, "tcpa_min": None,
                     "bearing_deg": None, "action": "no_action"}
    scene = {
        "scene_id": sid,
        "time": t,
        "ownship": own,
        "contacts": [{"mmsi": c["mmsi"], "lat": c["lat"], "lon": c["lon"],
                      "sog": c["sog"], "cog": c["cog"]} for c in contacts],
        "derived": {
            "collision": collision,
            "route": {"A_cost": a_cost, "B_cost": b_cost,
                      "A_feasible": True, "B_feasible": True},
            "assistance": {"reserve_hours": reserve_hours,
                           "need_assistance": reserve_hours < 0.5},
            "search": {"sector_probabilities": probs, "sector": sector},
        },
    }
    return scene


def build_scenes(path, n_scenes=10, seed=0, max_contacts=12):
    by_time = load_by_time(path)
    times = sorted(by_time)
    rng = random.Random(seed)
    scenes = []
    tried = 0
    while len(scenes) < n_scenes and tried < 20000:
        tried += 1
        t = times[rng.randrange(len(times))]
        vessels = by_time[t]
        if len(vessels) < 4:
            continue
        own = rng.choice(vessels)
        near = []
        for c in vessels:
            if c["mmsi"] == own["mmsi"]:
                continue
            x, y = _nm_xy(own["lat"], own["lon"], c["lat"], c["lon"])
            if x * x + y * y <= 4.0 * 4.0:
                near.append(c)
        if len(near) < 3:
            continue
        near = near[:max_contacts]
        s = make_scene(own, near, t, len(scenes), seed)
        # keep scenes with a genuine risk so the collision task has state
        if s["derived"]["collision"]["action"] == "no_action":
            continue
        scenes.append(s)
    return scenes


def episodes_from_scenes(scenes, mode="copy"):
    """One episode per task per scene."""
    eps = []
    for s in scenes:
        sid = s["scene_id"]
        own = s["ownship"]
        t = s["time"]
        head = f"Ownship MMSI {own['mmsi']} at {t}."
        eps.append({
            "episode_id": f"{sid}:collision",
            "scene_id": sid,
            "task": "collision",
            "tool": "collision_tool",
            "query": head + " Determine the highest-risk contact within 10 minutes and recommend an action. "
                     "Rule: if CPA < 0.5 nm, turn_starboard when the contact is on the starboard side "
                     "(relative bearing 0-180 deg), otherwise turn_port; if no contact qualifies, no_action.",
            "answer_schema": {"contact": "MMSI or null", "action": "turn_starboard|turn_port|no_action"},
            "format_hint": '{"contact": "<MMSI or null>", "action": "turn_starboard or turn_port or no_action"}',
            "ground_truth": dict(s["derived"]["collision"]),
            "tool_result": dict(s["derived"]["collision"]),
        })
        eps.append({
            "episode_id": f"{sid}:route",
            "scene_id": sid,
            "task": "route",
            "tool": "route_tool",
            "query": head + " Compare route A and route B, and report the cheaper route and its cost.",
            "answer_schema": {"route": "A|B", "cost": "number"},
            "format_hint": '{"route": "A or B", "cost": <number>}',
            "ground_truth": ({"route": "A", "cost": s["derived"]["route"]["A_cost"]}
                             if s["derived"]["route"]["A_cost"] < s["derived"]["route"]["B_cost"]
                             else {"route": "B", "cost": s["derived"]["route"]["B_cost"]}),
            "tool_result": {"A_cost": s["derived"]["route"]["A_cost"],
                            "B_cost": s["derived"]["route"]["B_cost"],
                            "A_feasible": True, "B_feasible": True,
                            "cheaper": ("A" if s["derived"]["route"]["A_cost"] <
                                        s["derived"]["route"]["B_cost"] else "B"),
                            "cheapest_cost": min(s["derived"]["route"]["A_cost"],
                                                 s["derived"]["route"]["B_cost"])},
        })
        eps.append({
            "episode_id": f"{sid}:assistance",
            "scene_id": sid,
            "task": "assistance",
            "tool": "assistance_tool",
            "query": head + " Check the fuel reserve and report whether assistance is needed "
                     "(assistance if reserve < 0.5 h).",
            "answer_schema": {"assistance": "true|false"},
            "format_hint": '{"assistance": true or false}',
            "ground_truth": {"assistance": bool(s["derived"]["assistance"]["need_assistance"])},
            "tool_result": {"reserve_hours": s["derived"]["assistance"]["reserve_hours"],
                            "need_assistance": s["derived"]["assistance"]["need_assistance"]},
        })
        eps.append({
            "episode_id": f"{sid}:search",
            "scene_id": sid,
            "task": "search",
            "tool": "search_tool",
            "query": head + " Update the target posterior and report the most likely sector "
                     "(N/E/S/W).",
            "answer_schema": {"sector": "N|E|S|W"},
            "format_hint": '{"sector": "N or E or S or W"}',
            "ground_truth": {"sector": s["derived"]["search"]["sector"]},
            "tool_result": {"sector_probabilities": s["derived"]["search"]["sector_probabilities"],
                            "sector": s["derived"]["search"]["sector"]},
        })
    if mode == "reason":
        # keep the raw tool facts but remove the precomputed answer fields
        for e in eps:
            if e["task"] == "collision":
                e["tool_result"].pop("action", None)
            elif e["task"] == "route":
                e["tool_result"].pop("cheaper", None)
                e["tool_result"].pop("cheapest_cost", None)
            elif e["task"] == "assistance":
                e["tool_result"].pop("need_assistance", None)
            elif e["task"] == "search":
                e["tool_result"].pop("sector", None)
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ais", required=True)
    ap.add_argument("--scenes", type=int, default=10)
    ap.add_argument("--out", default="agent_episodes.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=("copy", "reason"), default="copy",
                    help="copy: tool result contains the answer fields; "
                         "reason: raw facts only")
    args = ap.parse_args()
    scenes = build_scenes(args.ais, args.scenes, args.seed)
    eps = episodes_from_scenes(scenes, args.mode)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"scenes": scenes, "episodes": eps}, f, indent=2)
    print(f"wrote {args.out}: {len(scenes)} scenes, {len(eps)} episodes")
    for e in eps[:4]:
        print(e["episode_id"], "->", e["ground_truth"])


if __name__ == "__main__":
    raise SystemExit(main())
