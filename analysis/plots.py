"""Figures from results/*.tsv with plotkit: name.png and name-dark.png in docs/figures/.

    uv run python analysis/plots.py            # every figure: loop, journey, per_task, signal, rollouts
    uv run python analysis/plots.py journey    # one of them
The rollout frames come from results/raw/render/ (analysis/geometry_dump.py, run in the Kinetix env).
"""
import csv
import json
import os
import sys

import plotkit as pk
from matplotlib.patches import FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")


def tsv(name):
    with open(os.path.join(ROOT, "results", f"{name}.tsv")) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def val(rows, run, split, col):
    r = next(r for r in rows if r["run"] == run and r["split"] == split)
    return float(r[col])


# ------------------------------------------------------------------ G2: held-out success by stage
STAGES = [("base", "Base"), ("SFT end", "SFT"), ("GRPO step 50 (picked)", "GRPO 50"),
          ("GRPO step 100", "GRPO 100"), ("GRPO-2 step 30", "GRPO-2 30"), ("GRPO-2 step 50", "GRPO-2 50"),
          ("GRPO-2 step 60", "GRPO-2 60")]
MAIN, BRANCH = [0, 1, 2, 3], [4, 5, 6]  # GRPO-2 branches off GRPO step 50


def journey(size="blog"):
    t = pk.current()
    rows = tsv("heldout")
    fig, ax = pk.figure(size, title="RL lifted the practiced families far more than the new one",
                        subtitle="Held-out success in two turns (%); GRPO-2 branches off GRPO 50; dashed: Gemini Flash's first try",
                        note="Source: results/heldout.tsv. Near tasks: A5, B4, D3 (216 episodes). New family: C1-C5 (360).")
    pk.style_axes(ax, "%")
    pk.category_axis(ax, [s[1] for s in STAGES], None)
    ax.set_ylim(0, 100)
    ax.axvline(3.5, color=t.grid, lw=1.0, zorder=0)
    near = [val(rows, s[0], "seeds", "2turn_%") for s in STAGES]
    c = [val(rows, s[0], "C", "2turn_%") for s in STAGES]
    for ys, col, lab in ((near, t.blue, "Near tasks"), (c, t.orange, "New family C")):
        pk.line(ax, MAIN, [ys[i] for i in MAIN], col, lab, None)
        pk.line(ax, BRANCH, [ys[i] for i in BRANCH], col, lab, f"{ys[BRANCH[-1]]:.0f}")
        ax.plot([2, 4], [ys[2], ys[4]], color=col, lw=1.2, ls=(0, (1, 2.5)), alpha=0.8, zorder=1)
    for y, col, lab, dy, va in ((val(rows, "Gemini Flash", "seeds", "turn1_%"), t.blue, "Flash, near tasks", 1.5, "bottom"),
                                (val(rows, "Gemini Flash", "C", "turn1_%"), t.orange, "Flash, family C", -1.5, "top")):
        ax.axhline(y, color=col, lw=1.2, ls=(0, (4, 3)), alpha=0.7, zorder=1)
        ax.text(0.99, y + dy, f"{lab}: {y:.0f}", transform=ax.get_yaxis_transform(), ha="right", va=va,
                fontsize=pk.fs(8.5), color=col)
    pk.dot(ax, 2, near[2], t.blue, size=10)
    pk.value_label(ax, f"{near[2]:.1f} (picked)", (2, near[2]), 0, 10)
    pk.value_label(ax, f"{c[2]:.1f}", (2, c[2]), 0, -16, color=t.ink2)
    pk.legend(ax, [("Near tasks (A5, B4, D3)", t.blue), ("New family C", t.orange)], kind="line", loc="upper left")
    return fig


# ------------------------------------------------------------------ G3: per task at the pick
TASKS = ["A5", "B4", "D3", "C1", "C2", "C3", "C4", "C5"]


def per_task(size="blog"):
    t = pk.current()
    rows = {r["run"]: r for r in tsv("per_task")}
    fig, ax = pk.figure(size, title="The gains sit in the practiced families; two new tasks stay near zero",
                        subtitle="Success per held-out task (%): Gemma base and GRPO step 50 in two turns; Gemini Flash's first try",
                        note="Source: results/per_task.tsv. 72 episodes per task.")
    pk.style_axes(ax, "%")
    pk.category_axis(ax, TASKS, None)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    w, gap = pk.bar_width(ax, 18), pk.bar_width(ax, 2)
    series = [("Gemma base", rows["base"], t.gray), ("Gemma GRPO 50", rows["GRPO step 50 (picked)"], t.blue),
              ("Gemini Flash, first try", rows["Gemini Flash (turn 1)"], t.orange)]
    for j, (_, r, col) in enumerate(series):
        off = (j - 1) * (w + gap)
        for i, task in enumerate(TASKS):
            v = float(r[task])
            pk.bar(ax, i + off, max(v, 0.4), w, col)
            if j == 1:
                pk.value_label(ax, f"{v:.0f}", (i + off, v))
    ax.axvline(2.5, color=t.grid, lw=1.0, zorder=0)
    pk.legend(ax, [(lab, col) for lab, _, col in series], loc="upper center", ncol=3)
    return fig


# ------------------------------------------------------------------ G4: training signal
def signal(size="blog"):
    t = pk.current()
    rows = [r for r in tsv("train_signal") if r["run"] in ("grpo1", "grpo2") and r["steps_in_block"] == "10"]
    fig, ax = pk.figure(size, title="By step 50 most groups had nothing left to learn from",
                        subtitle="Share of GRPO groups whose 8 rewards were all equal (%), per 10 training steps",
                        note="Source: results/train_signal.tsv (full 10-step blocks). GRPO-2 starts from GRPO step 50 on harder goals.")
    pk.style_axes(ax, "%")
    ax.set_ylim(0, 100)
    for run, col, lab in (("grpo1", t.blue, "GRPO"), ("grpo2", t.orange, "GRPO-2 (harder goals)")):
        rs = [r for r in rows if r["run"] == run]
        x = [int(r["steps"].split("-")[0]) + 5 for r in rs]
        x = [v + (50 if run == "grpo2" else 0) for v in x]
        y = [float(r["zero_advantage_%"]) for r in rs]
        pk.line(ax, x, y, col, lab, f"{y[-1]:.0f}")
    ax.axvline(50, color=t.grid, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.set_xlabel("GRPO step (GRPO-2 counted from 50)")
    pk.legend(ax, [("GRPO, 87 training goals", t.blue), ("GRPO-2, 61 harder goals", t.orange)], kind="line", loc="upper left")
    return fig


# ------------------------------------------------------------------ G1: the two-turn loop (diagram)
def loop(size="diagram"):
    t = pk.current()
    fig, ax = pk.canvas(size, height=3.6, title="Two turns, one referee",
                        subtitle="Each episode: a design as JSON, ten simulated seconds, and one chance to fix it",
                        bottom=0.3)
    ax.set_ylim(-0.5, 8.5)
    W, X = 16.4, [2.0, 21.4, 40.8, 60.2, 79.6]
    boxes = [("Task prompt", "scene objects, goal,\nparts budget"), ("Gemma writes", "a JSON design:\nparts, joints,\nthrusters"),
             ("Kinetix runs it", "10 s of physics"), ("Feedback text", "where the green\nobject ended, how\nclose it came"),
             ("Second design", "run and scored\nthe same way")]
    for x, (head, body) in zip(X, boxes):
        pk.tile(ax, x, 2.6, W, 5.0, t.grid)
        ax.text(x + W / 2, 6.6, head, ha="center", va="center", fontsize=pk.fs(10), color=t.ink, weight="bold")
        ax.text(x + W / 2, 4.4, body, ha="center", va="center", fontsize=pk.fs(8.5), color=t.ink2, linespacing=1.3)
    for a, b in zip(X[:-1], X[1:]):
        ax.add_patch(FancyArrowPatch((a + W + 0.3, 5.1), (b - 0.3, 5.1), arrowstyle="-|>", mutation_scale=pk.fs(11),
                                     color=t.ink2, lw=1.2))
    ax.text((X[2] + W + X[3]) / 2, 6.0, "missed", ha="center", fontsize=pk.fs(8), color=t.ink2)
    cx = X[2] + W / 2
    ax.add_patch(FancyArrowPatch((cx, 2.6), (cx, 0.9), arrowstyle="-|>", mutation_scale=pk.fs(11), color=t.blue, lw=1.4))
    ax.text(cx + 1.0, 1.3, "goal touched: reward 1, episode ends", ha="left", va="center", fontsize=pk.fs(8.5), color=t.blue)
    return fig


# ------------------------------------------------------------------ G5: real rollouts (vector)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene  # noqa: E402

DENSE = os.path.join(ROOT, "results", "raw", "render", "picked_dense.json")
ROLLOUTS = [("B4-03", "traj_traj_20_g3", "B4, a held-out vehicle task: the first design drives the box into the wall",
             (0, 5, 0.3, 1.8)),
            ("C3-04", "traj_traj_19_g0", "C3, the new family: a ramp under the shelf, but nothing moves the ball onto it",
             (0, 5, 0.3, 3.6))]


def rollouts(size="blog"):
    t = pk.current()
    times, eps = scene.load(DENSE)
    fig = pk.new_figure(pk.resolve_size(size, height=4.3))
    pk.header(fig, "What the picked checkpoint builds on a practiced task and on a new one",
              "Real episodes of GRPO step 50 re-simulated; four moments of each; faint: earlier positions")
    gs = fig.add_gridspec(2, 4, left=0.02, right=0.98, top=0.80, bottom=0.08, hspace=0.30, wspace=0.04,
                          height_ratios=[v[3] - v[2] for *_, v in ROLLOUTS])
    pal = dict(floor=t.grid, scene=t.ink2, part=t.orange, room=t.grid, bg=t.bg, ink=t.ink)
    for r, (goal, traj, lab, view) in enumerate(ROLLOUTS):
        e = next(x for x in eps if x["goal"] == goal and x["file"].split("/")[0] == traj)
        turn = e["turns"][0]
        fr = scene.frames_until(turn, times)
        idx = [0, len(fr) // 4, len(fr) // 2, len(fr) - 1]
        for k, fi in enumerate(idx):
            ax = fig.add_subplot(gs[r, k])
            h = scene.draw(ax, turn, fr[:fi + 1], 0, 0, 100, pal, ghosts=list(range(0, fi, max(1, fi // 4))) if fi else [],
                           view=view)
            ax.set_xlim(-1, 101); ax.set_ylim(-1, h + 1); ax.set_aspect("equal"); ax.axis("off")
            ax.text(2, h - 3, f"{times[fi] / 30:.1f} s", fontsize=pk.fs(8), color=t.ink2, va="top")
            if k == 0:
                ax.set_title(lab, loc="left", fontsize=pk.fs(9.5), color=t.ink, pad=5)
    pk.footer(fig, "Source: results/raw/render/picked_dense.json (analysis/geometry_dump.py). Green: object to move; blue: goal; "
                   "red: must not touch; orange: the model's parts.")
    return fig


ALT = {
    "journey": "Line chart of held-out success in two turns. Near tasks: base 10%, SFT 36%, GRPO step 50 74%, step 100 62%, GRPO-2 70 to 76%. New family C: 11%, 6%, 18%, step 100 10%, GRPO-2 21 to 30%. Gemini Flash's first try is 29% on the near tasks and 62% on family C.",
    "per_task": "Grouped bars per held-out task. GRPO step 50 reaches 93, 64 and 65% on A5, B4 and D3, above Gemini Flash's first try; on family C it reaches 24, 19, 1, 46 and 0%, below Flash's 39 to 79%.",
    "signal": "Line chart: the share of GRPO groups with all-equal rewards rises from 10% in the first ten steps to 89% by steps 50-59; GRPO-2 on harder goals starts at 24% and reaches 71%.",
    "loop": "Diagram: the task prompt goes to Gemma, which writes a JSON design; Kinetix simulates it for 10 seconds; on a miss, the feedback text goes back and Gemma writes a second design; touching the goal ends the episode with reward 1.",
    "rollouts": "Simulation frames of two real episodes from the picked checkpoint. On held-out task B4 the model's two motor wheels carry the green box over the red strip into the blue wall. On new-family task C3 the model adds a fixed ramp below the shelf, but the green ball never leaves the shelf.",
}

if __name__ == "__main__":
    which = sys.argv[1:] or ["journey", "per_task", "signal", "loop", "rollouts"]
    fns = {"journey": journey, "per_task": per_task, "signal": signal, "loop": loop, "rollouts": rollouts}
    for name in which:
        try:
            r = pk.render_both(fns[name], name, FIG, alt=ALT[name])
        except (KeyError, IndexError, StopIteration, RuntimeError, FileNotFoundError) as err:
            # journey and per_task need every run in the post; a smaller set of runs skips them
            print(f"skipped {name}: a run or table it draws is missing ({err!r})")
            continue
        print(r.picture("docs/figures/"))
