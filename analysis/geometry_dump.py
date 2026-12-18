"""Re-simulate real episodes and dump the scene geometry per frame, for the rollout figure and the
cover (drawn by analysis/plots.py and analysis/cover.py with plotkit, so no pixels from here).

Runs in the Kinetix environment (CPU JAX), not in the analysis venv:

  DENSE=1 ONLY=<trajectory dirs, comma-separated> JAX_PLATFORMS=cpu \
      python analysis/geometry_dump.py <trajectories dir> data/goals_v2.jsonl results/raw/render/picked_dense.json

(Without DENSE and ONLY it dumps every episode at 13 frames per answer, about 7 MB for one eval.)

<trajectories dir> holds Tunix's per-episode logs (traj_*/metrics.json, with the full
conversation) of one eval run. For every episode the script finds the goal from the prompt, takes
each model answer, simulates it for 10 s and records, at 13 frames per answer, every visible
polygon (world-space corners) and circle with its role (green, blue, red, gray scene, or the
model's own part), whether it is fixed, and joint and thruster positions. Only answers that ran
are kept. Output: one JSON with a list of episodes.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
from gadget.core import load_design, make_rollout, stack, score, STATIC
from gadget.prompt import build_prompt
from gadget.reward import strip_scene_copies, feedback, Scorer
from gadget.core import extract_json

TIMES = [0, 10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 299]
if os.environ.get("DENSE"):  # DENSE=1 ONLY=<file,file>: a few chosen episodes, every 5th step
  TIMES = list(range(0, 300, 5)) + [299]


def geometry(s, n_scene_polys):
  nfix = STATIC.num_static_fixated_polys
  poly, circ = s.polygon, s.circle
  pr, cr = np.asarray(s.polygon_shape_roles), np.asarray(s.circle_shape_roles)
  polys, circles = [], []
  for i in range(len(np.asarray(poly.active))):
    if not bool(poly.active[i]) or (0 < i < nfix):  # walls and ceiling off; floor (0) kept
      continue
    c, sn = np.cos(float(poly.rotation[i])), np.sin(float(poly.rotation[i]))
    nv = int(poly.n_vertices[i])
    v = np.asarray(poly.vertices[i])[:nv]
    w = np.stack([c * v[:, 0] - sn * v[:, 1], sn * v[:, 0] + c * v[:, 1]], 1) + np.asarray(poly.position[i])
    polys.append(dict(i=i, pts=np.round(w, 3).tolist(), role=int(pr[i]), fixed=bool(float(poly.inverse_mass[i]) == 0)))
  for j in range(len(np.asarray(circ.active))):
    if bool(circ.active[j]):
      circles.append(dict(i=j, c=np.round(np.asarray(circ.position[j]), 3).tolist(), r=round(float(circ.radius[j]), 3),
                          role=int(cr[j]), fixed=bool(float(circ.inverse_mass[j]) == 0)))
  joints = [np.round(np.asarray(s.joint.global_position[k]), 3).tolist()
            for k in range(len(np.asarray(s.joint.active))) if bool(s.joint.active[k])]
  thr = [np.round(np.asarray(s.thruster.global_position[k]), 3).tolist()
         for k in range(len(np.asarray(s.thruster.active))) if bool(s.thruster.active[k])]
  return dict(polys=polys, circles=circles, joints=joints, thrusters=thr)


def main():
  tdir, goals_path, out = sys.argv[1:4]
  G = {g["id"]: g for g in map(json.loads, open(goals_path))}
  P = {build_prompt(g, "base"): gid for gid, g in G.items() if g.get("split") in ("heldout_seed", "heldout_family")}
  roll = make_rollout(300, keep=True)
  eps = []
  files = sorted(glob.glob(os.path.join(tdir, "**", "metrics.json"), recursive=True))
  if os.environ.get("ONLY"):
    keep = set(os.environ["ONLY"].split(","))
    files = [f for f in files if os.path.relpath(f, tdir) in keep]
  for f in files:
    conv = json.load(open(f))["extra"]["conversation_text"]
    gid = P.get(conv[0]["content"])
    if gid is None:
      continue
    task = G[gid]
    answers = [m["content"] for m in conv if m["role"] in ("assistant", "model")]
    turns = []
    for k, text in enumerate(answers):
      try:
        d = extract_json(text)
      except Exception:
        turns.append(dict(stage="parse_fail")); continue
      d, _ = strip_scene_copies(d, task)
      stage, info = load_design(d, task, lenient=True)
      if stage != "ok":
        turns.append(dict(stage=stage)); continue
      st, act, _ = info
      o, traj = roll(stack([st]), np.stack([act]))
      sc = score(jax.tree.map(np.asarray, o), 0)
      tr = jax.tree.map(lambda x: np.asarray(x[0]), traj)
      frames = [geometry(st, 0)] + [geometry(jax.tree.map(lambda x: x[t], tr), 0) for t in TIMES[1:]]
      turns.append(dict(stage="ran", success=sc["success"], first_t=sc["first_t"], design=d, frames=frames))
      if k + 1 < len(answers):
        turns[-1]["feedback"] = conv[2 * k + 2]["content"] if len(conv) > 2 * k + 2 else None
    eps.append(dict(file=os.path.relpath(f, tdir), goal=gid, seed=task["seed"], text=task["goal"], turns=turns))
    print(gid, [t.get("success", t["stage"]) for t in turns], file=sys.stderr)
  os.makedirs(os.path.dirname(out), exist_ok=True)
  json.dump(dict(times=TIMES, episodes=eps), open(out, "w"), separators=(",", ":"))
  print(f"{len(eps)} episodes of {len(files)} logs")


if __name__ == "__main__":
  main()
