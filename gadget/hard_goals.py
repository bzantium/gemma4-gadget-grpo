"""Harder procedural variants of the train seeds (families A, B, D only; never C, never the held-out
seeds A5/B4/D3): wider moves of the whole scene and of the goal group, smaller floor tiles, a moved
ball (A), a heavier green object (B, D) and an optional fixed gray obstacle. No reference design is
required: the step-100 policy's success on 8 samples decides what is kept (10-80%)."""
import copy

from gadget.goals import _mirror_part, _mirror_joint, _mirror_thr, _swap_lr, _on_wall, GOAL_GROUP

HARD_FAMILIES = ("A", "B", "D")
HELDOUT_SEEDS = ("A5", "B4", "D3")
FLOOR = 0.4


def hard_variant(seed, rng, k):
    t = copy.deepcopy(seed)
    scene, text, sj = t["scene"], t["goal"], t.get("scene_joints", [])
    ops = []
    if rng.random() < 0.5:
        scene = [_mirror_part(o) for o in scene]
        sj = [_mirror_joint(j) for j in sj]
        text = _swap_lr(text)
        ops.append("mirror")
    wall = {o["id"] for o in scene if _on_wall(o)}
    dx = round(rng.uniform(-0.8, 0.8), 2)
    for o in scene:
        if o["id"] not in wall:
            o["x"] = round(o["x"] + dx, 3)
    sj = [dict(j, x=round(j["x"] + dx, 3)) for j in sj]
    ops.append(f"shift{dx:+.2f}")
    grp = GOAL_GROUP.get(seed["id"]) or [o["id"] for o in scene if o.get("role") == "blue"]
    gdx = round(rng.uniform(-0.7, 0.7), 2)
    for o in scene:
        if o["id"] in grp and o["id"] not in wall:
            o["x"] = round(o["x"] + gdx, 3)
            if o["shape"] == "box" and o["h"] <= 0.1 and o.get("role") in ("blue", "red") and o["y"] < 0.6:
                o["w"] = round(o["w"] * (rng.uniform(0.5, 0.85) if o.get("role") == "blue" else rng.uniform(0.9, 1.3)), 2)
    ops.append(f"goal{gdx:+.2f}")
    fam = seed["family"]
    for o in scene:
        if o.get("role") != "green":
            continue
        if fam == "A":
            o["x"] = round(o["x"] + rng.uniform(-0.6, 0.6), 2)
            o["y"] = round(min(4.7, o["y"] + rng.uniform(-0.5, 0.1)), 2)
            ops.append("ball")
        elif rng.random() < 0.6:
            o["density"] = round(o.get("density", 1.0) * rng.uniform(1.5, 2.5), 2)
            ops.append(f"heavy{o['density']}")
    if rng.random() < 0.6:
        if fam == "A":
            w, h, x, y, ang = rng.uniform(0.3, 0.8), rng.uniform(0.1, 0.3), rng.uniform(1.0, 4.0), rng.uniform(1.2, 3.5), rng.uniform(-20, 20)
        elif fam == "B":
            h = rng.uniform(0.1, 0.2); w, x, y, ang = rng.uniform(0.2, 0.5), rng.uniform(1.8, 3.8), FLOOR + h / 2, 0.0
        else:
            w, h, x, y, ang = rng.uniform(0.4, 1.0), rng.uniform(0.1, 0.2), rng.uniform(1.0, 4.0), rng.uniform(2.0, 3.8), rng.uniform(-15, 15)
        scene.append(dict(id="block", shape="box", x=round(x, 2), y=round(y, 2), w=round(w, 2), h=round(h, 2),
                          angle=round(ang, 1), fixed=True, role="none", density=1.0))
        ops.append("obstacle")
    t.update(id=f"{seed['id']}-h{k:02d}", seed=seed["id"], scene=scene, scene_joints=sj, goal=text, ops=ops,
             ref={"parts": []}, split="probe")
    return t


def scene_dist(a, b):
    """Mean coordinate gap between two scenes after matching objects by (shape, role); 1.0 per unmatched object."""
    left = list(b["scene"]); tot, n = 0.0, 0
    for o in a["scene"]:
        cand = [q for q in left if q["shape"] == o["shape"] and q.get("role") == o.get("role")]
        if not cand:
            tot += 1.0; n += 1; continue
        def gap(q):
            ks = ["x", "y"] + (["r"] if o["shape"] == "ball" else ["w", "h"])
            return sum(abs(float(o.get(k, 0)) - float(q.get(k, 0))) for k in ks) / len(ks)
        q = min(cand, key=gap); left.remove(q); tot += gap(q); n += 1
    tot += len(left); n += len(left)
    return tot / max(n, 1)
