"""Gadget JSON -> Kinetix EnvState, validation, and a batched open-loop rollout.

World: the Kinetix arena, x in [0, 5], floor top at y = 0.4, ceiling at y = 5. Static params are
Kinetix's "l" size (12 polygons incl. 4 for floor/walls/ceiling, 4 circles, 6 joints, 2 thrusters);
"m" leaves only 2 free polygons once the floor and walls are counted, too few for scene + gadget.

A design is open loop: every motor runs at its set direction and speed, every thruster is on, for
the whole episode. Success is Kinetix's own terminal reward: a green shape touches a blue shape
(+1) before any green shape touches a red one (-1).
"""
import json, math, re

import numpy as np
import jax
import jax.numpy as jnp
from jax2d.engine import calculate_collision_matrix
from jax2d.scene import (add_circle_to_scene, add_rectangle_to_scene, add_revolute_joint_to_scene,
                         add_thruster_to_scene)
from kinetix.environment import (EnvParams, make_kinetix_env, static_env_params_from_size, ActionType,
                                 ObservationType)
from kinetix.environment.utils import create_empty_env

STATIC = static_env_params_from_size("l")
ENV_PARAMS = EnvParams().replace(max_timesteps=100000)
ENV = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, ENV_PARAMS, STATIC)
NFIX = STATIC.num_static_fixated_polys
ROLES = {"none": 0, "green": 1, "blue": 2, "red": 3}
FLOOR_Y = 0.4

LIMITS = dict(x=(0.0, 5.0), y=(0.0, 5.0), w=(0.05, 4.5), h=(0.05, 4.5), r=(0.05, 1.0), angle=(-180, 180),
              speed=(0.1, 3.0), power=(0.1, 3.0), push_angle=(-360, 360))
ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,23}$")


class DesignError(Exception):
    pass


# ---------------------------------------------------------------- parsing
def extract_json(text):
    """First balanced {...} block in the text (handles ```json fences). Returns dict or raises."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1)
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object")
    depth, instr, esc = 0, False, False
    for i in range(start, len(t)):
        c = t[i]
        if instr:
            if esc: esc = False
            elif c == "\\": esc = True
            elif c == '"': instr = False
            continue
        if c == '"': instr = True
        elif c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1])
    raise ValueError("unbalanced JSON")


# ---------------------------------------------------------------- geometry helpers
def _num(d, k, default=None, where=""):
    v = d.get(k, default)
    if v is None:
        raise DesignError(f"{where}: missing '{k}'")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise DesignError(f"{where}: '{k}' must be a number")
    lo, hi = LIMITS[k]
    if not lo <= v <= hi:
        raise DesignError(f"{where}: '{k}'={v} outside [{lo}, {hi}]")
    return float(v)


def _sample_points(p, n=9):
    """Points inside a part (for overlap tests)."""
    if p["shape"] == "ball":
        a = np.linspace(0, 2 * np.pi, 3 * n, endpoint=False)
        pts = [np.zeros(2)]
        for rr in (0.5, 0.9):
            pts += list(np.stack([np.cos(a), np.sin(a)], 1) * p["r"] * rr)
        return np.array(pts) + [p["x"], p["y"]]
    u = np.linspace(-0.45, 0.45, n)
    g = np.stack(np.meshgrid(u * p["w"], u * p["h"]), -1).reshape(-1, 2)
    c, s = math.cos(math.radians(p["angle"])), math.sin(math.radians(p["angle"]))
    return g @ np.array([[c, s], [-s, c]]) + [p["x"], p["y"]]


def _inside(p, pts):
    d = pts - [p["x"], p["y"]]
    if p["shape"] == "ball":
        return (d ** 2).sum(1) <= p["r"] ** 2
    c, s = math.cos(math.radians(p["angle"])), math.sin(math.radians(p["angle"]))
    lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    return (np.abs(lx) <= p["w"] / 2) & (np.abs(ly) <= p["h"] / 2)


def _overlap(p, q):
    return _inside(q, _sample_points(p)).any() or _inside(p, _sample_points(q)).any()


# ---------------------------------------------------------------- validation
def _norm_part(raw, where, allow_role=False):
    if not isinstance(raw, dict):
        raise DesignError(f"{where}: must be an object")
    pid = raw.get("id")
    if not isinstance(pid, str) or not ID_RE.match(pid):
        raise DesignError(f"{where}: bad or missing 'id'")
    shape = raw.get("shape")
    if shape not in ("box", "ball"):
        raise DesignError(f"{where}: 'shape' must be 'box' or 'ball'")
    p = dict(id=pid, shape=shape, x=_num(raw, "x", where=where), y=_num(raw, "y", where=where))
    if shape == "box":
        p.update(w=_num(raw, "w", where=where), h=_num(raw, "h", where=where),
                 angle=_num(raw, "angle", 0, where=where))
    else:
        p.update(r=_num(raw, "r", where=where), angle=0.0)
    fixed = raw.get("fixed", False)
    if not isinstance(fixed, bool):
        raise DesignError(f"{where}: 'fixed' must be true or false")
    p["fixed"] = fixed
    p["role"] = raw.get("role", "none") if allow_role else "none"
    if allow_role:
        p["density"] = raw.get("density", 1.0)
    return p


def validate(design, task, lenient=False):
    """Returns the normalised design or raises DesignError with a short reason.
    lenient: parts that reuse a scene object's id (the model copying the scene into its parts) are dropped."""
    if not isinstance(design, dict):
        raise DesignError("top level must be an object")
    extra = set(design) - {"parts", "joints", "thrusters"}
    if extra:
        raise DesignError(f"unknown top-level keys {sorted(extra)}")
    parts_raw = design.get("parts", [])
    joints_raw = design.get("joints", []) or []
    thr_raw = design.get("thrusters", []) or []
    if not isinstance(parts_raw, list) or not isinstance(joints_raw, list) or not isinstance(thr_raw, list):
        raise DesignError("parts, joints, thrusters must be lists")
    scene = [_norm_part(o, f"scene {o.get('id')}", allow_role=True) for o in task["scene"]]
    sids = {p["id"]: p for p in scene}
    if lenient:
        parts_raw = [p for p in parts_raw if not (isinstance(p, dict) and p.get("id") in sids)]
    parts = []
    for i, raw in enumerate(parts_raw):
        p = _norm_part(raw, f"parts[{i}]")
        if p["id"] in sids or any(q["id"] == p["id"] for q in parts):
            raise DesignError(f"parts[{i}]: id '{p['id']}' already used")
        parts.append(p)
    b = task["budget"]
    nbox = sum(p["shape"] == "box" for p in parts)
    nball = sum(p["shape"] == "ball" for p in parts)
    if nbox > b["boxes"] or nball > b["balls"] or len(joints_raw) > b["joints"] or len(thr_raw) > b["thrusters"]:
        raise DesignError(f"over budget: {nbox} boxes, {nball} balls, {len(joints_raw)} joints, "
                          f"{len(thr_raw)} thrusters (allowed {b})")
    allp = {p["id"]: p for p in scene + parts}
    joints = []
    for i, j in enumerate(joints_raw):
        w = f"joints[{i}]"
        if not isinstance(j, dict):
            raise DesignError(f"{w}: must be an object")
        a, bb = j.get("a"), j.get("b")
        if a not in allp or bb not in allp:
            raise DesignError(f"{w}: 'a' and 'b' must name parts")
        if a == bb:
            raise DesignError(f"{w}: 'a' and 'b' are the same part")
        if allp[a]["fixed"] and allp[bb]["fixed"]:
            raise DesignError(f"{w}: joins two fixed parts")
        motor = j.get("motor", "none")
        if motor not in ("cw", "ccw", "none"):
            raise DesignError(f"{w}: 'motor' must be cw, ccw or none")
        jj = dict(a=a, b=bb, x=_num(j, "x", where=w), y=_num(j, "y", where=w), motor=motor,
                  speed=_num(j, "speed", 1.0, where=w) if motor != "none" else 1.0)
        for pid in (a, bb):
            pp = allp[pid]
            # the pin should be on (or within 0.5 of) each part; farther pins act as invisible rods
            if pp["shape"] == "ball":
                ok = math.hypot(jj["x"] - pp["x"], jj["y"] - pp["y"]) <= pp["r"] + 0.5
            else:
                ok = _inside(dict(pp, w=pp["w"] + 1.0, h=pp["h"] + 1.0), np.array([[jj["x"], jj["y"]]]))[0]
            if not ok:
                raise DesignError(f"{w}: point ({jj['x']}, {jj['y']}) is too far from part '{pid}'")
        joints.append(jj)
    thrusters = []
    for i, t in enumerate(thr_raw):
        w = f"thrusters[{i}]"
        if not isinstance(t, dict):
            raise DesignError(f"{w}: must be an object")
        pid = t.get("part")
        if pid not in allp:
            raise DesignError(f"{w}: 'part' must name a part")
        if allp[pid]["fixed"]:
            raise DesignError(f"{w}: thruster on a fixed part does nothing")
        thrusters.append(dict(part=pid, x=_num(t, "x", allp[pid]["x"], where=w), y=_num(t, "y", allp[pid]["y"], where=w),
                              push_angle=_num(t, "push_angle", where=w), power=_num(t, "power", 1.0, where=w)))
    for p in parts:
        pts = _sample_points(p)
        ylo = 0.0 if p["fixed"] else FLOOR_Y - 0.02  # fixed parts may sink into the floor (ramp feet)
        if (pts[:, 0] < 0).any() or (pts[:, 0] > 5).any() or (pts[:, 1] < ylo).any() or (pts[:, 1] > 5).any():
            raise DesignError(f"part '{p['id']}' sticks out of the arena (x 0..5, y 0.4..5)")
    # overlaps: a design part may not overlap a scene object or another design part unless joined to it
    joined = {frozenset((j["a"], j["b"])) for j in joints + task.get("scene_joints", [])}
    for i, p in enumerate(parts):
        for q in scene + parts[:i]:
            if frozenset((p["id"], q["id"])) in joined:
                continue
            if p["fixed"] and q["fixed"] and q["role"] == "none":
                continue  # static scenery may touch
            if _overlap(p, q):
                raise DesignError(f"part '{p['id']}' overlaps '{q['id']}'")
    sj = [dict(j, speed=j.get("speed", 1.0), motor=j.get("motor", "none")) for j in task.get("scene_joints", [])]
    return dict(scene=scene, parts=parts, joints=sj + joints, thrusters=thrusters)


# ---------------------------------------------------------------- building
_cpu = jax.devices("cpu")[0]


def build(norm):
    """Normalised design -> (EnvState, action vector). Runs on host CPU."""
    with jax.default_device(_cpu):
        st = create_empty_env(STATIC)
        idx, pinfo = {}, {}
        pr, cr = list(np.array(st.polygon_shape_roles)), list(np.array(st.circle_shape_roles))
        for p in norm["scene"] + norm["parts"]:
            dens = float(p.get("density", 1.0))
            if p["shape"] == "box":
                st, (li, gi) = add_rectangle_to_scene(st, STATIC, jnp.array([p["x"], p["y"]]),
                                                      jnp.array([p["w"], p["h"]]), math.radians(p["angle"]),
                                                      density=dens, fixated=p["fixed"])
                pr[int(li)] = ROLES[p["role"]]
            else:
                st, (li, gi) = add_circle_to_scene(st, STATIC, jnp.array([p["x"], p["y"]]), p["r"],
                                                   density=dens, fixated=p["fixed"])
                cr[int(li)] = ROLES[p["role"]]
            idx[p["id"]] = int(gi)
            pinfo[p["id"]] = p
        st = st.replace(polygon_shape_roles=jnp.array(pr, jnp.int32), circle_shape_roles=jnp.array(cr, jnp.int32))
        motor_act = np.zeros(STATIC.num_joints, np.float32)
        for k, j in enumerate(norm["joints"]):
            pa, pb = pinfo[j["a"]], pinfo[j["b"]]
            rel = []
            for pp in (pa, pb):
                c, s = math.cos(math.radians(pp["angle"])), math.sin(math.radians(pp["angle"]))
                dx, dy = j["x"] - pp["x"], j["y"] - pp["y"]
                rel.append(jnp.array([c * dx + s * dy, -s * dx + c * dy]))
            on = j["motor"] != "none"
            st, ji = add_revolute_joint_to_scene(st, STATIC, idx[j["a"]], idx[j["b"]], rel[0], rel[1],
                                                 motor_on=on, motor_speed=j["speed"], motor_power=1.0)
            # positive action spins b counter-clockwise relative to a
            motor_act[k] = {"ccw": 1.0, "cw": -1.0, "none": 0.0}[j["motor"]]
        thr_act = np.zeros(STATIC.num_thrusters, np.float32)
        for k, t in enumerate(norm["thrusters"]):
            pp = pinfo[t["part"]]
            c, s = math.cos(math.radians(pp["angle"])), math.sin(math.radians(pp["angle"]))
            dx, dy = t["x"] - pp["x"], t["y"] - pp["y"]
            st, _ = add_thruster_to_scene(st, idx[t["part"]], jnp.array([c * dx + s * dy, -s * dx + c * dy]),
                                          math.radians(t["push_angle"] - pp["angle"]), t["power"])
            thr_act[k] = 1.0
        st = st.replace(collision_matrix=calculate_collision_matrix(STATIC, st.joint))
        return st, np.concatenate([motor_act, thr_act])


def load_design(text_or_dict, task, lenient=False):
    """Full pipeline for one LLM output: parse -> validate -> build. Returns (stage, info)."""
    if isinstance(text_or_dict, str):
        try:
            d = extract_json(text_or_dict)
        except Exception as e:
            return "parse_fail", str(e)[:120]
    else:
        d = text_or_dict
    try:
        norm = validate(d, task, lenient)
    except DesignError as e:
        return "invalid", str(e)[:160]
    except Exception as e:  # anything odd in the structure
        return "invalid", f"{type(e).__name__}: {str(e)[:120]}"
    try:
        st, act = build(norm)
    except Exception as e:
        return "build_fail", f"{type(e).__name__}: {str(e)[:120]}"
    return "ok", (st, act, norm)


# ---------------------------------------------------------------- rollout
def make_rollout(steps=300, keep=False):
    """vmapped rollout of B states with fixed actions. Returns per-env dict (and states if keep)."""

    def one(state, act):
        def body(carry, _):
            s, outcome, first_t, mind, t = carry
            _, s2, rew, done, info = ENV.engine_step(s, act, ENV_PARAMS)
            hit = jnp.sign(rew) * (jnp.abs(rew) >= 0.5)  # terminal +-1 (dense part is ~0.01)
            new_out = jnp.where((outcome == 0) & (hit != 0), hit, outcome)
            first_t = jnp.where((outcome == 0) & (hit != 0), t, first_t)
            d = info["distance"]
            mind = jnp.minimum(mind, jnp.where(jnp.isfinite(d), d, 1e9))
            return (s2, new_out, first_t, mind, t + 1), (s2 if keep else None)

        _, s0, _, _, info0 = ENV.engine_step(state, act * 0, ENV_PARAMS)
        d0 = info0["distance"]
        carry0 = (state, jnp.float32(0), jnp.int32(-1), jnp.float32(1e9), jnp.int32(0))
        (s, outcome, first_t, mind, _), traj = jax.lax.scan(body, carry0, None, length=steps)
        nan = jax.tree.reduce(jnp.logical_or, jax.tree.map(lambda x: jnp.isnan(x).any(), s), False)
        out = dict(outcome=outcome, first_t=first_t, min_dist=mind, d0=d0, nan=nan,
                   poly_pos=s.polygon.position, circ_pos=s.circle.position)
        return (out, traj) if keep else out

    return jax.jit(jax.vmap(one))


def stack(states):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *states)


def score(out_np, i):
    """Reward pieces for env i: success, shaped closeness in [0,1]."""
    succ = float(out_np["outcome"][i] > 0)
    fail_red = float(out_np["outcome"][i] < 0)
    d0, md = float(out_np["d0"][i]), float(out_np["min_dist"][i])
    shaped = 1.0 if succ else (0.0 if fail_red or d0 <= 0 else max(0.0, min(1.0, 1 - md / d0)))
    return dict(success=succ, red=fail_red, shaped=round(shaped, 4), first_t=int(out_np["first_t"][i]),
                nan=bool(out_np["nan"][i]))
