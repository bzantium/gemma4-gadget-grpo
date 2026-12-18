"""The post's cover (one 1600 x 900 PNG), drawn from real episodes of the picked checkpoint (GRPO
step 50), re-simulated by analysis/geometry_dump.py (results/raw/render/picked_dense.json). No words.

    uv run python analysis/cover.py      # docs/figures/cover_candidate_{a,b,c}.png, covers.png

A: a held-out vehicle task solved beside a new-family task missed (practiced vs new): on C2 the
   model's ball knocks the tower over, but away from the blue tile.
B: the 8 samples of one held-out goal, all solved the same way on the first try (sharpened sampling).
C: one episode's two turns: the first vehicle that fell short (faint), the second that reached the wall.
"""
import os
import sys

import plotkit as pk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")
RENDER = os.path.join(ROOT, "results", "raw", "render", "picked_dense.json")
TITLE = "RL Made Gemma 4 a Gadget Specialist, Not Yet a Physicist"
TIMES, EPS = scene.load(RENDER)


def ep(goal, traj):
    return next(e for e in EPS if e["goal"] == goal and e["file"].split("/")[0] == traj)


def pal(s, **kw):
    base = dict(floor=s.line, scene=s.ink2, part=s.accent, room=s.line, bg=s.bg, ink=s.ink)
    base.update(kw)
    return base


def ghosts(n, k=6):
    return list(range(0, n - 1, max(1, (n - 1) // k)))


def candidate_a():
    """Practiced vs new: a B4 vehicle drives the green box into the wall; on C2 the tower falls the wrong way."""
    fig, ax, s = pk.cover_canvas("paper")
    p = pal(s)
    # Same scale in both panels, floors aligned; each crops away its empty sky.
    for (goal, traj, top), x0 in ((("B4-03", "traj_traj_20_g3", 2.2), 10), (("C2-05", "traj_traj_30_g3", 3.1), 84)):
        t = ep(goal, traj)["turns"][-1]
        fr = scene.frames_until(t, TIMES)
        scene.draw(ax, t, fr, x0, 26, 66, p, ghosts=ghosts(len(fr), 10), view=(0, 5, 0.25, top))  # group centered
    return fig


def candidate_b():
    """Eight first tries at one held-out goal (A5-02), all solved, nearly the same way."""
    fig, ax, s = pk.cover_canvas("blueprint")
    p = pal(s, scene="#9fb4dd")
    es = [e for e in EPS if e["goal"] == "A5-02"][:8]
    size, gap = 33, 4
    x_start = (160 - (4 * size + 3 * gap)) / 2
    y_rows = (45 + gap / 2, 45 - gap / 2 - size)
    for i, e in enumerate(es):
        t = e["turns"][0]
        r, c = divmod(i, 4)
        fr = scene.frames_until(t, TIMES)
        scene.draw(ax, t, fr, x_start + c * (size + gap), y_rows[r], size, p, ghosts=ghosts(len(fr), 4))
    return fig


def candidate_c():
    """One B4 episode: turn 1's vehicle falls short (faint), turn 2's reaches the blue wall."""
    fig, ax, s = pk.cover_canvas("mint")
    e = ep("B4-03", "traj_traj_20_g1")
    t1, t2 = e["turns"][0], e["turns"][1]
    view = (0, 5, 0.3, 2.3)
    size = 136
    x0, y0 = (160 - size) / 2, 18
    p = pal(s)
    scene.draw(ax, t1, t1["frames"], x0, y0, size, p, ghosts=ghosts(len(t1["frames"]), 5), ghost_alpha=0.16,
               solid=True, part=s.ink2, trace=True, view=view)
    fr2 = scene.frames_until(t2, TIMES)
    scene.draw(ax, t2, fr2, x0, y0, size, p, ghosts=ghosts(len(fr2), 5), room=False, view=view)
    return fig


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    paths = [pk.save_cover(f(), os.path.join(FIG, f"cover_{f.__name__}.png"))
             for f in (candidate_a, candidate_b, candidate_c)]
    print("wrote", pk.contact_sheet(paths, os.path.join(FIG, "covers.png"), title=TITLE))
