"""Procedural goals: variants of the 20 hand-made tasks, each checked in the simulator.

A variant applies, to one seed task and its reference design:
  - a left-right mirror (x -> 5 - x, angles negated, motors cw <-> ccw, thrust direction mirrored,
    "left" <-> "right" in the goal text), with probability 1/2;
  - a shift of the whole scene, except objects fixed to a side wall;
  - a move of the goal group (the blue object and what carries it) and a width change of floor tiles;
  - for falling-ball goals (A) a move of the ball's start.
A variant is kept only if the scene stays inside the arena with no new overlaps between scene
objects, the empty design fails, and the (moved) reference design, or a small random repair of
it, succeeds. The reference is never shown to a model.

Splits: family C is held out entirely ("heldout_family"); in A, B and D about 15% of variants are
"heldout_goal"; the rest are "train". The 20 hand-made tasks keep split "orig" (evaluation only).
"""
import copy, json, math, random, re

import numpy as np

from .tasks import TASKS
from .core import _overlap, _norm_part

HELDOUT_FAMILY = "C"
WALL = 0.3  # objects within this of x=0 or x=5 count as fixed to a side wall

# objects that move together with the goal (by seed id); default: every blue object
GOAL_GROUP = {"A3": ["pillar", "goal"], "D2": ["pillar", "goal"], "A5": ["goal"], "C1": ["goal"], "C2": ["goal"],
              "C3": ["goal"], "C5": ["goal"]}


def _mirror_part(p):
    q = dict(p, x=round(5 - p["x"], 3))
    if "angle" in q:
        q["angle"] = -q["angle"] if q["angle"] else 0
    return q


def _mirror_joint(j):
    q = dict(j, x=round(5 - j["x"], 3))
    if q.get("motor") in ("cw", "ccw"):
        q["motor"] = "ccw" if q["motor"] == "cw" else "cw"
    return q


def _mirror_thr(t):
    q = dict(t, x=round(5 - t["x"], 3))
    q["push_angle"] = round(180 - t["push_angle"], 2)
    return q


def _swap_lr(text):
    return re.sub(r"\b(left|right)\b", lambda m: "right" if m.group(1) == "left" else "left", text)


def _on_wall(o):
    half = o["r"] if o["shape"] == "ball" else o["w"] / 2
    return o["x"] - half < WALL or o["x"] + half > 5 - WALL


def _shift_design(ref, dx, ids=None):
    """Shift ref parts/joints/thrusters by dx (all of them)."""
    r = copy.deepcopy(ref)
    for p in r.get("parts", []):
        p["x"] = round(p["x"] + dx, 3)
    for j in r.get("joints", []):
        j["x"] = round(j["x"] + dx, 3)
    for t in r.get("thrusters", []):
        t["x"] = round(t["x"] + dx, 3)
    return r


def _overlaps(scene):
    ns = [_norm_part(o, o["id"], allow_role=True) for o in scene]
    return {frozenset((a["id"], b["id"])) for i, a in enumerate(ns) for b in ns[:i] if _overlap(a, b)}


def _in_arena(o):
    if o["shape"] == "ball":
        xs, ys = (o["x"] - o["r"], o["x"] + o["r"]), (o["y"] - o["r"], o["y"] + o["r"])
    else:
        c, s = abs(math.cos(math.radians(o.get("angle", 0)))), abs(math.sin(math.radians(o.get("angle", 0))))
        hw, hh = (o["w"] * c + o["h"] * s) / 2, (o["w"] * s + o["h"] * c) / 2
        xs, ys = (o["x"] - hw, o["x"] + hw), (o["y"] - hh, o["y"] + hh)
    return xs[0] >= -0.01 and xs[1] <= 5.01 and ys[0] >= 0.0 and ys[1] <= 5.0


def variant(seed, rng, k):
    """One candidate variant of a seed task (unchecked). Returns a task dict."""
    t = copy.deepcopy(seed)
    scene, ref, sj, text = t["scene"], t["ref"], t.get("scene_joints", []), t["goal"]
    ops = []
    if rng.random() < 0.5:
        scene = [_mirror_part(o) for o in scene]
        ref = dict(parts=[_mirror_part(p) for p in ref.get("parts", [])],
                   joints=[_mirror_joint(j) for j in ref.get("joints", [])],
                   thrusters=[_mirror_thr(x) for x in ref.get("thrusters", [])])
        sj = [_mirror_joint(j) for j in sj]
        text = _swap_lr(text)
        ops.append("mirror")
    dx = round(rng.uniform(-0.4, 0.4), 2)
    wall = {o["id"] for o in scene if _on_wall(o)}
    for o in scene:
        if o["id"] not in wall:
            o["x"] = round(o["x"] + dx, 3)
    ref = _shift_design(ref, dx)
    sj = [dict(j, x=round(j["x"] + dx, 3)) for j in sj]
    ops.append(f"shift{dx:+.2f}")
    grp = GOAL_GROUP.get(seed["id"]) or [o["id"] for o in scene if o.get("role") == "blue"]
    gdx = round(rng.uniform(-0.35, 0.35), 2)
    for o in scene:
        if o["id"] in grp and o["id"] not in wall:
            o["x"] = round(o["x"] + gdx, 3)
            if o["shape"] == "box" and o["h"] <= 0.1 and o.get("role") in ("blue", "red") and o["y"] < 0.6:
                o["w"] = round(o["w"] * rng.uniform(0.75, 1.25), 2)  # floor tile width
    ops.append(f"goal{gdx:+.2f}")
    if seed["family"] == "A":
        for o in scene:
            if o.get("role") == "green":
                o["x"] = round(o["x"] + rng.uniform(-0.3, 0.3), 2)
                o["y"] = round(min(4.7, o["y"] + rng.uniform(-0.25, 0.1)), 2)
        ops.append("ball")
    t.update(id=f"{seed['id']}-{k:02d}", seed=seed["id"], scene=scene, ref=ref, scene_joints=sj, goal=text, ops=ops)
    return t


def scene_ok(t, seed):
    if not all(_in_arena(o) for o in t["scene"]):
        return False
    return _overlaps(t["scene"]) <= _overlaps(seed["scene"])


def repair_candidates(ref, rng, n):
    """Small random changes of a reference design: a rigid move of the whole design, then new
    angles/lengths for unjointed ramps and new direction/power for thrusters."""
    out = []
    for i in range(n):
        r = copy.deepcopy(ref)
        dx, dy = (rng.gauss(0, 0.2), rng.gauss(0, 0.15)) if i % 3 else (0.0, 0.0)
        jointed = {j[k] for j in r.get("joints", []) for k in ("a", "b")}
        for p in r.get("parts", []):
            p["x"], p["y"] = round(p["x"] + dx, 3), round(p["y"] + dy, 3)
            if p["id"] not in jointed and p.get("shape") == "box" and rng.random() < 0.7:
                p["angle"] = round(p.get("angle", 0) + rng.gauss(0, 6), 2)
                p["w"] = round(max(0.2, p["w"] * rng.uniform(0.85, 1.15)), 3)
            if p["id"] not in jointed and p.get("shape") == "ball" and rng.random() < 0.5:
                p["r"] = round(min(0.9, max(0.08, p["r"] * rng.uniform(0.8, 1.2))), 3)
        for j in r.get("joints", []):
            j["x"], j["y"] = round(j["x"] + dx, 3), round(j["y"] + dy, 3)
            if j.get("motor") in ("cw", "ccw") and rng.random() < 0.3:
                j["speed"] = round(min(3.0, max(0.2, j.get("speed", 1.0) * rng.uniform(0.6, 1.6))), 2)
        for t in r.get("thrusters", []):
            t["push_angle"] = round(t["push_angle"] + rng.gauss(0, 8), 2)
            t["power"] = round(min(3.0, max(0.1, t["power"] * rng.uniform(0.7, 1.4))), 3)
        out.append(r)
    return out


def split_for(family, rng):
    if family == HELDOUT_FAMILY:
        return "heldout_family"
    return "heldout_goal" if rng.random() < 0.15 else "train"


def seeds():
    return [dict(t, seed=t["id"], ops=[], split="orig") for t in TASKS]
