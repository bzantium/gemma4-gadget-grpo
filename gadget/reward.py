"""GRPO reward for one model answer: parse, repair copied scene objects, validate, simulate, score.

Copied scene objects: the base models' most common format mistake is to repeat scene objects
inside "parts" (105 of the E2B failures). The scene is fixed, so a copy carries no design intent.
`strip_scene_copies` drops a part that reuses a scene id, or that has a new id but the same shape,
centre and size as a scene object (then joints and thrusters naming the copy are pointed at the
scene object). Such answers are scored like the same design written without the copies.

Reward (in [0, 1]):
  success                          1.0
  ran, no success                  0.1 + 0.4 * closeness  (closeness = 1 - min_dist / d0; 0 if it touched red)
  invalid / build failed / NaN     0.02
  no JSON                          0.0
`copied` is reported so a run can track how often the repair is used.
"""
import json, math

import numpy as np
import jax

from .core import DesignError, extract_json, load_design, make_rollout, stack, score

R_SUCCESS, R_RAN, R_CLOSE, R_INVALID, R_PARSE = 1.0, 0.1, 0.4, 0.02, 0.0


def _same_geometry(p, o, tol=0.05):
    if p.get("shape") != o["shape"]:
        return False
    try:
        if abs(float(p["x"]) - o["x"]) > tol or abs(float(p["y"]) - o["y"]) > tol:
            return False
        if o["shape"] == "ball":
            return abs(float(p["r"]) - o["r"]) <= tol
        return abs(float(p["w"]) - o["w"]) <= tol and abs(float(p["h"]) - o["h"]) <= tol
    except (KeyError, TypeError, ValueError):
        return False


def strip_scene_copies(design, task):
    """Returns (design without scene copies, number of copies dropped). Never raises."""
    if not isinstance(design, dict) or not isinstance(design.get("parts"), list):
        return design, 0
    scene = {o["id"]: o for o in task["scene"]}
    keep, rename, n = [], {}, 0
    for p in design["parts"]:
        if isinstance(p, dict) and p.get("id") in scene:
            n += 1
            continue
        hit = next((o for o in scene.values() if isinstance(p, dict) and _same_geometry(p, o)), None)
        if hit is not None:
            n += 1
            if isinstance(p.get("id"), str):
                rename[p["id"]] = hit["id"]
            continue
        keep.append(p)
    if not n:
        return design, 0
    d = dict(design, parts=keep)
    if rename:
        d["joints"] = [dict(j, **{k: rename.get(j.get(k), j.get(k)) for k in ("a", "b")}) if isinstance(j, dict) else j
                       for j in (design.get("joints") or [])]
        d["thrusters"] = [dict(t, part=rename.get(t.get("part"), t.get("part"))) if isinstance(t, dict) else t
                          for t in (design.get("thrusters") or [])]
    return d, n


def green_start(task):
    o = next(o for o in task["scene"] if o.get("role") == "green")
    return o["id"], o["x"], o["y"]


ASK = "Change the design so the goal is reached. Answer with one complete JSON design in a ```json block."


def feedback(r, task):
    """Text for a second turn (same wording as round2.py)."""
    st = r["stage"]
    if st == "parse_fail":
        return f"Your answer did not contain a readable JSON object ({r['error']}). {ASK}"
    if st in ("invalid", "build_fail"):
        return f"The simulator rejected the design: {r['error']}. {ASK}"
    if st == "nan":
        return f"The simulation blew up (objects overlapped or moved too fast). {ASK}"
    gid, x0, y0 = green_start(task)
    gx, gy = r["green_final"]
    msg = (f"The simulator ran your design for 10 seconds and the goal was NOT reached. "
           f"The green object \"{gid}\" started at x={x0}, y={y0} and ended at x={gx}, y={gy}. "
           f"Its centre came within {r['min_dist']:.2f} of the blue goal's centre (it started {r['d0']:.2f} away).")
    if r.get("red"):
        msg += " It touched a RED object, which ends the attempt as a failure."
    return f"{msg} {ASK}"


class Scorer:
    """Batched reward on host CPU. One compile per bucket size."""

    def __init__(self, steps=300, buckets=(16, 64, 128)):
        self.roll = make_rollout(steps)
        self.buckets = buckets

    def __call__(self, texts, tasks):
        rows, built = [], []
        for text, task in zip(texts, tasks):
            r = dict(task=task["id"], stage=None, copied=0, success=0.0, reward=R_PARSE)
            try:
                d = extract_json(text) if isinstance(text, str) else text
            except Exception as e:
                r.update(stage="parse_fail", error=str(e)[:120])
                rows.append(r); continue
            d, r["copied"] = strip_scene_copies(d, task)
            stage, info = load_design(d, task, lenient=True)
            r["stage"] = stage
            if stage == "ok":
                built.append((r, info))
            else:
                r.update(error=info, reward=R_INVALID)
            rows.append(r)
        i = 0
        while i < len(built):
            n = len(built) - i
            b = next((b for b in self.buckets if b >= n), self.buckets[-1])
            chunk = built[i:i + b]
            sts = [c[1][0] for c in chunk]; acts = [c[1][1] for c in chunk]
            sts += [sts[0]] * (b - len(chunk)); acts += [acts[0]] * (b - len(chunk))
            out = jax.tree.map(np.asarray, self.roll(stack(sts), np.stack(acts)))
            for j, (r, (st, act, norm)) in enumerate(chunk):
                sc = score(out, j)
                pr, cr = np.asarray(st.polygon_shape_roles), np.asarray(st.circle_shape_roles)
                g = out["poly_pos"][j][int(np.argmax(pr == 1))] if (pr == 1).any() else out["circ_pos"][j][int(np.argmax(cr == 1))]
                r.update(success=sc["success"], red=sc["red"], shaped=sc["shaped"], first_t=sc["first_t"],
                         green_final=[round(float(g[0]), 2), round(float(g[1]), 2)],
                         min_dist=round(float(out["min_dist"][j]), 3), d0=round(float(out["d0"][j]), 3))
                if sc["nan"]:
                    r.update(stage="nan", reward=R_INVALID)
                else:
                    r["stage"] = "ran"
                    r["reward"] = R_SUCCESS if sc["success"] else R_RAN + R_CLOSE * (0.0 if sc["red"] else sc["shaped"])
            i += b
        return rows
