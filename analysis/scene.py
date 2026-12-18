"""Draw a re-simulated Kinetix episode (analysis/geometry_dump.py output) with matplotlib patches.

Used by plots.py (the rollout figure) and cover.py. World units: the room is 5 x 5. Colors follow
Kinetix: green is the object to move, blue the goal, red forbidden; scene parts are gray and the
model's own parts take the `part` color. The model's parts are the last polygons and circles in
the scene (the loader appends them after the task's objects), counted from the design.
"""
import json

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

WORLD = 5.0
GREEN, BLUE, RED = "#2fa35a", "#3b6fe0", "#d94b4b"


def load(path):
    d = json.load(open(path))
    return d["times"], d["episodes"]


def model_counts(design):
    parts = design.get("parts", [])
    return (sum(1 for p in parts if p.get("shape") != "ball"), sum(1 for p in parts if p.get("shape") == "ball"))


def green_center(fr):
    for p in fr["polys"]:
        if p["role"] == 1:
            return np.mean(np.array(p["pts"]), 0)
    for c in fr["circles"]:
        if c["role"] == 1:
            return np.array(c["c"])
    return None


def frames_until(turn, times):
    """Frames up to the first touch for a success (the episode ends there), all frames otherwise."""
    fr = turn["frames"]
    if turn.get("success") and turn.get("first_t") is not None:
        n = sum(1 for t in times if t <= turn["first_t"]) + 1
        return fr[:max(2, min(n, len(fr)))]
    return fr


def draw(ax, turn, frames, x0, y0, size, pal, ghosts=(), ghost_alpha=0.18, trace=True, room=True,
         solid=True, part=None, joints=True, view=(0, WORLD, 0, WORLD)):
    """Draw frames[-1] solid (unless solid=False) and frames[i] for i in ghosts faint, inside a
    window `size` wide at (x0, y0) in data units showing world box `view` (x0, x1, y0, y1).
    pal: dict with floor, scene, part, room, bg, ink. Returns the window's height."""
    vx0, vx1, vy0, vy1 = view
    k = size / (vx1 - vx0)
    height = (vy1 - vy0) * k
    n_box, n_ball = model_counts(turn["design"])
    part = part or pal["part"]

    def T(pts):
        a = np.asarray(pts, float).reshape(-1, 2)
        return np.stack([x0 + (a[:, 0] - vx0) * k, y0 + (a[:, 1] - vy0) * k], 1)

    clip = Rectangle((x0, y0), size, height, transform=ax.transData)
    arts = []
    if room:
        arts.append(ax.add_patch(Rectangle((x0, y0), size, height, fc=pal.get("room_fc", "none"), ec=pal["room"],
                                           lw=1.0, zorder=0.5)))

    def color(p, mine):
        if p["role"] == 1:
            return GREEN
        if p["role"] == 2:
            return BLUE
        if p["role"] == 3:
            return RED
        return part if mine else pal["scene"]

    def frame(fr, a, z):
        polys, circles = fr["polys"], fr["circles"]
        for j, p in enumerate(polys):
            mine = j >= len(polys) - n_box
            col = pal["floor"] if p["i"] == 0 else color(p, mine)
            arts.append(ax.add_patch(Polygon(T(p["pts"]), closed=True, fc=col, ec="none", alpha=a, zorder=z)))
        for j, c in enumerate(circles):
            mine = j >= len(circles) - n_ball
            arts.append(ax.add_patch(Circle(tuple(T(c["c"])[0]), c["r"] * k, fc=color(c, mine), ec="none", alpha=a,
                                            zorder=z + 0.5)))

    for i in ghosts:
        frame(frames[i], ghost_alpha, 2)
    if trace:
        pts = [p for p in map(green_center, frames) if p is not None]
        if len(pts) > 1:
            P = T(pts)
            arts += ax.plot(P[:, 0], P[:, 1], color=GREEN, lw=1.4, ls=(0, (1.2, 2.0)), alpha=0.9, zorder=3)
    if solid:
        frame(frames[-1], 1.0, 4)
        if joints:
            for jp in frames[-1]["joints"]:
                arts.append(ax.add_patch(Circle(tuple(T(jp)[0]), 0.045 * k, fc=pal["bg"], ec=pal["ink"], lw=0.9, zorder=6)))
            for th in frames[-1].get("thrusters", []):
                arts.append(ax.add_patch(Circle(tuple(T(th)[0]), 0.06 * k, fc=pal["ink"], ec="none", zorder=6)))
    for a in arts:
        a.set_clip_path(clip)
    return height
