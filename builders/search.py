"""Search for working designs without an LLM: random sampling and a simple evolutionary search,
batched in the JAX simulator, per goal. Yields SFT seed data and the "simulator calls to first
success" figure.

Designs are drawn as a few motifs that compose the schema's primitives (fixed plank, loose block,
loose ball, hinged arm on a fixed post, a wheel pair on a body, a thruster on a movable part),
each with continuous parameters, within the task's budget. Invalid draws (overlap, out of the
arena, over budget) are counted as proposals but never simulated.

  python search.py --method random --sims 1024 --batch 128 --out runs/search_random.jsonl
  python search.py --method evo --gens 8 --batch 128 --out runs/search_evo.jsonl [--tasks A1,B1]
"""
import argparse, copy, json, math, os, random, sys, time
import numpy as np, jax
sys.path.insert(0, os.path.dirname(__file__))
from gadget.core import load_design, make_rollout, stack, score
from gadget.tasks import TASKS, BY_ID

U = random.uniform

# ------------------------------------------------------------------ motifs
def need(kind, own_body=False):
    return {"plank": (1, 0, 0, 0), "block": (1, 0, 0, 0), "rock": (0, 1, 0, 0), "arm": (2, 0, 1, 0),
            "wheels": (1 if own_body else 0, 2, 2, 0), "thruster": (0, 0, 0, 1)}[kind]


def movable_scene_box(task):
    return [o for o in task["scene"] if not o["fixed"] and o["shape"] == "box" and o.get("role") == "green"]


def movable_scene(task):
    return [o for o in task["scene"] if not o["fixed"]]


def rand_motif(kind, task, rng):
    if kind == "plank":
        return dict(kind=kind, x=rng.uniform(0.3, 4.7), y=rng.uniform(0.5, 4.6), w=rng.uniform(0.3, 3.0),
                    angle=rng.uniform(-60, 60))
    if kind == "block":
        return dict(kind=kind, x=rng.uniform(0.3, 4.7), y=rng.uniform(0.6, 4.6), w=rng.uniform(0.1, 0.8),
                    h=rng.uniform(0.1, 0.8))
    if kind == "rock":
        return dict(kind=kind, x=rng.uniform(0.3, 4.7), y=rng.uniform(0.6, 4.6), r=rng.uniform(0.1, 0.5))
    if kind == "arm":
        return dict(kind=kind, px=rng.uniform(0.3, 4.7), py=rng.uniform(1.0, 4.8), L=rng.uniform(0.5, 2.2),
                    th=rng.uniform(-180, 180), motor=rng.choice(["none", "none", "cw", "ccw"]), speed=rng.uniform(0.3, 2))
    if kind == "wheels":
        bodies = movable_scene_box(task)
        m = dict(kind=kind, r=rng.uniform(0.12, 0.35), d=rng.uniform(0.1, 0.5), drop=rng.uniform(0.3, 1.0),
                 motor=rng.choice(["cw", "ccw"]), speed=rng.uniform(0.3, 2))
        if bodies:
            m["body"] = rng.choice(bodies)["id"]
        else:
            m.update(body=None, bx=rng.uniform(0.6, 4.4), by=rng.uniform(0.9, 1.5), bw=rng.uniform(0.6, 1.4))
        return m
    if kind == "thruster":
        return dict(kind=kind, target=None, pa=rng.uniform(0, 360), power=rng.uniform(0.1, 2.0))
    raise ValueError(kind)


def to_json(motifs, task):
    parts, joints, thr = [], [], []
    scene = {o["id"]: o for o in task["scene"]}
    n = 0
    for m in motifs:
        n += 1
        k = m["kind"]
        if k == "plank":
            parts.append(dict(id=f"plank{n}", shape="box", x=m["x"], y=m["y"], w=m["w"], h=0.1, angle=m["angle"], fixed=True))
        elif k == "block":
            parts.append(dict(id=f"block{n}", shape="box", x=m["x"], y=m["y"], w=m["w"], h=m["h"], angle=0, fixed=False))
        elif k == "rock":
            parts.append(dict(id=f"rock{n}", shape="ball", x=m["x"], y=m["y"], r=m["r"], fixed=False))
        elif k == "arm":
            c, s = math.cos(math.radians(m["th"])), math.sin(math.radians(m["th"]))
            parts.append(dict(id=f"post{n}", shape="box", x=m["px"], y=m["py"], w=0.1, h=0.1, angle=0, fixed=True))
            parts.append(dict(id=f"arm{n}", shape="box", x=m["px"] + c * m["L"] / 2, y=m["py"] + s * m["L"] / 2,
                              w=m["L"], h=0.15, angle=m["th"], fixed=False))
            joints.append(dict(a=f"post{n}", b=f"arm{n}", x=m["px"], y=m["py"], motor=m["motor"], speed=m["speed"]))
        elif k == "wheels":
            if m["body"]:
                b = scene[m["body"]]; bid = b["id"]; bx, by, bw, bh = b["x"], b["y"], b["w"], b["h"]
            else:
                bid = f"body{n}"; bx, by, bw, bh = m["bx"], m["by"], m["bw"], 0.25
                parts.append(dict(id=bid, shape="box", x=bx, y=by, w=bw, h=bh, angle=0, fixed=False))
            off = m["d"] * bw
            wy = by - bh / 2 - m["r"] * m["drop"]
            for i, sx in enumerate((-1, 1)):
                wid = f"wheel{n}_{i}"
                parts.append(dict(id=wid, shape="ball", x=bx + sx * off, y=wy, r=m["r"], fixed=False))
                joints.append(dict(a=bid, b=wid, x=bx + sx * off, y=wy, motor=m["motor"], speed=m["speed"]))
        elif k == "thruster":
            pass
    movers = [p["id"] for p in parts if not p["fixed"]] + [o["id"] for o in movable_scene(task)]
    for m in motifs:
        if m["kind"] == "thruster" and movers:
            tgt = m["target"] if m["target"] in movers else movers[0]
            m["target"] = tgt
            allp = {p["id"]: p for p in parts}; allp.update(scene)
            thr.append(dict(part=tgt, x=allp[tgt]["x"], y=allp[tgt]["y"], push_angle=m["pa"], power=m["power"]))
    r = lambda v: round(v, 3) if isinstance(v, float) else v
    clean = lambda d: {k: r(v) for k, v in d.items()}
    return dict(parts=[clean(p) for p in parts], joints=[clean(j) for j in joints], thrusters=[clean(t) for t in thr])


def fits(motifs, task):
    b = task["budget"]; tot = [0, 0, 0, 0]
    for m in motifs:
        nd = need(m["kind"], m["kind"] == "wheels" and not m.get("body"))
        tot = [x + y for x, y in zip(tot, nd)]
    return tot[0] <= b["boxes"] and tot[1] <= b["balls"] and tot[2] <= b["joints"] and tot[3] <= b["thrusters"]


def kinds_for(task):
    b = task["budget"]; ks = ["plank", "block"]
    if b["balls"] >= 1: ks.append("rock")
    if b["boxes"] >= 2 and b["joints"] >= 1: ks.append("arm")
    if b["balls"] >= 2 and b["joints"] >= 2: ks.append("wheels")
    if b["thrusters"] >= 1: ks.append("thruster")
    return ks


def rand_design(task, rng):
    ks = kinds_for(task)
    for _ in range(50):
        motifs = []
        for _ in range(rng.randint(1, 3)):
            m = rand_motif(rng.choice(ks), task, rng)
            if fits(motifs + [m], task):
                motifs.append(m)
        if motifs:
            return motifs
    return []


SCALE = dict(x=0.3, y=0.3, w=0.3, h=0.15, angle=15, r=0.08, px=0.3, py=0.3, L=0.3, th=25, speed=0.4, d=0.1,
             drop=0.2, bx=0.3, by=0.15, bw=0.2, pa=25, power=0.3)
CLIP = dict(x=(0.05, 4.95), y=(0.0, 4.95), w=(0.05, 4.0), h=(0.05, 1.5), angle=(-90, 90), r=(0.05, 0.8), px=(0.05, 4.95),
            py=(0.4, 4.95), L=(0.3, 3.0), th=(-360, 360), speed=(0.1, 3.0), d=(0.0, 0.5), drop=(0.0, 1.2), bx=(0.3, 4.7),
            by=(0.6, 4.5), bw=(0.3, 2.0), pa=(-720, 720), power=(0.1, 3.0))


def mutate(motifs, task, rng, s):
    out = copy.deepcopy(motifs)
    for m in out:
        for k, v in m.items():
            if k in SCALE and isinstance(v, float) and rng.random() < 0.7:
                lo, hi = CLIP[k]
                m[k] = min(hi, max(lo, v + rng.gauss(0, SCALE[k] * s)))
        if "motor" in m and rng.random() < 0.1:
            m["motor"] = rng.choice(["cw", "ccw"] + (["none"] if m["kind"] == "arm" else []))
    u = rng.random()
    if u < 0.1 and len(out) > 1:
        out.pop(rng.randrange(len(out)))
    elif u < 0.2:
        m = rand_motif(rng.choice(kinds_for(task)), task, rng)
        if fits(out + [m], task):
            out.append(m)
    return out


def signature(motifs):
    return "+".join(sorted(m["kind"] + (f":{m['motor']}" if m.get("motor") else "") for m in motifs))


# ------------------------------------------------------------------ evaluation
class Evaluator:
    def __init__(self, batch, steps=300):
        self.roll = make_rollout(steps); self.batch = batch
        self.sims = 0; self.proposals = 0; self.build_s = 0.0; self.sim_s = 0.0

    def fill(self, task, propose):
        """Draw proposals until `batch` valid designs; returns list of (motifs, json, state, act)."""
        got = []
        t0 = time.time()
        while len(got) < self.batch:
            motifs = propose()
            self.proposals += 1
            d = to_json(motifs, task)
            stage, info = load_design(d, task)
            if stage == "ok":
                got.append((motifs, d, info[0], info[1]))
            if self.proposals > 200 * self.batch + 10000:
                break
        self.build_s += time.time() - t0
        return got

    def run(self, items):
        sts = [it[2] for it in items]; acts = [it[3] for it in items]
        t0 = time.time()
        out = jax.tree.map(np.asarray, self.roll(stack(sts), np.stack(acts)))
        self.sim_s += time.time() - t0
        res = []
        for i in range(len(items)):
            sc = score(out, i)
            self.sims += 1
            res.append((1.0 if sc["success"] else 0.5 * sc["shaped"], sc["success"], self.sims))
        return res


def search(task, method, a, rng):
    ev = Evaluator(a.batch)
    first = None; wins = []
    pop = []
    t0 = time.time()
    gens = a.sims // a.batch if method == "random" else a.gens
    for g in range(gens):
        if method == "random" or g == 0:
            items = ev.fill(task, lambda: rand_design(task, rng))
        else:
            elites = sorted(pop, key=lambda x: -x[0])[:a.elite]
            s = max(0.25, 1.0 - g / gens)
            def prop():
                if rng.random() < 0.2:
                    return rand_design(task, rng)
                return mutate(rng.choice(elites)[1], task, rng, s)
            items = ev.fill(task, prop)
        res = ev.run(items)
        for (motifs, d, _, _), (rew, succ, idx) in zip(items, res):
            pop.append((rew, motifs))
            if succ:
                wins.append((motifs, d))
                if first is None:
                    first = idx
        pop = sorted(pop, key=lambda x: -x[0])[:4 * a.elite]
        if a.stop_after and len(wins) >= a.stop_after:
            break
    sigs = {signature(m) for m, _ in wins}
    grid = {json.dumps(json.loads(json.dumps(d), parse_float=lambda v: round(float(v) * 4) / 4), sort_keys=True) for _, d in wins}
    return dict(task=task["id"], family=task["family"], method=method, device=jax.devices()[0].platform,
                batch=a.batch, sims=ev.sims, proposals=ev.proposals, valid_rate=round(ev.sims / max(1, ev.proposals), 3),
                first_success_sim=first, n_success=len(wins), success_rate=round(len(wins) / max(1, ev.sims), 4),
                distinct_structures=len(sigs), structures=sorted(sigs)[:8], distinct_designs_grid025=len(grid),
                best_reward=round(max([p[0] for p in pop] or [0]), 3),
                build_s=round(ev.build_s, 1), sim_s=round(ev.sim_s, 1), wall_s=round(time.time() - t0, 1)), wins


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="evo", choices=["random", "evo"])
    p.add_argument("--sims", type=int, default=1024)
    p.add_argument("--gens", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--elite", type=int, default=16)
    p.add_argument("--stop_after", type=int, default=0)
    p.add_argument("--tasks", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--goals", default="", help="goal file (data/goals.jsonl); default: the 20 hand-made tasks")
    p.add_argument("--splits", default="")
    p.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th goal starting at i")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.goals:
        BY_ID = {g["id"]: g for g in map(json.loads, open(a.goals))}
    spl = a.splits.split(",") if a.splits else None
    sel = a.tasks.split(",") if a.tasks else [i for i, g in BY_ID.items() if not spl or g.get("split") in spl]
    si, sn = map(int, a.shard.split("/"))
    sel = sel[si::sn]
    done = {json.loads(l)["task"] for l in open(a.out)} if os.path.exists(a.out) else set()
    sel = [t for t in sel if t not in done]
    wins_path = os.path.splitext(a.out)[0] + ".wins.jsonl"
    for tid in sel:
        rng = random.Random(f"{a.seed}-{tid}-{a.method}")
        rec, wins = search(BY_ID[tid], a.method, a, rng)
        print(json.dumps(rec), flush=True)
        open(a.out, "a").write(json.dumps(rec) + "\n")
        with open(wins_path, "a") as f:
            for m, d in wins:
                f.write(json.dumps(dict(task=tid, method=a.method, signature=signature(m), design=d)) + "\n")
