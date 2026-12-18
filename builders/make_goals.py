"""Build the procedural goal set: data/goals.jsonl (the 20 hand-made tasks plus checked variants).

  JAX_PLATFORMS=cpu python make_goals.py --per_seed 9 --tries 14 --out data/goals.jsonl
Every kept variant: scene inside the arena without new overlaps, empty design fails, reference
design (or a repair of it) succeeds. Prints a per-seed count and writes data/goals_stats.json.
"""
import argparse, collections, json, os, random, sys, time
import numpy as np, jax
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget.core import load_design, make_rollout, stack, score
from gadget.goals import variant, scene_ok, repair_candidates, split_for, seeds

B = 128


def simulate(roll, items):
    """items: list of (design, task). Returns list of success flags (None if the design is invalid)."""
    res = [None] * len(items)
    built = []
    for i, (d, t) in enumerate(items):
        st, info = load_design(d, t)
        if st == "ok":
            built.append((i, info))
    for k in range(0, len(built), B):
        ch = built[k:k + B]
        sts = [c[1][0] for c in ch]; acts = [c[1][1] for c in ch]
        sts += [sts[0]] * (B - len(ch)); acts += [acts[0]] * (B - len(ch))
        out = jax.tree.map(np.asarray, roll(stack(sts), np.stack(acts)))
        for j, (i, _) in enumerate(ch):
            sc = score(out, j)
            res[i] = bool(sc["success"]) and not sc["nan"]
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per_seed", type=int, default=9)
    p.add_argument("--tries", type=int, default=14)
    p.add_argument("--repair", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/goals.jsonl")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rng = random.Random(a.seed)
    roll = make_rollout(300)
    t0 = time.time()
    cands = []
    for s in seeds():
        for k in range(1, a.tries + 1):
            v = variant(s, rng, k)
            if scene_ok(v, s):
                cands.append((s, v))
    print(f"{len(cands)} candidates with valid scenes", flush=True)
    ok_ref = simulate(roll, [(v["ref"], v) for _, v in cands])
    ok_empty = simulate(roll, [({"parts": []}, v) for _, v in cands])
    kept, stats = collections.defaultdict(list), collections.Counter()
    need_repair = []
    for (s, v), r, e in zip(cands, ok_ref, ok_empty):
        if e:
            stats["empty_succeeds"] += 1; continue
        if r:
            stats["ref_ok"] += 1; kept[s["id"]].append(v)
        else:
            need_repair.append((s, v))
    # repair only where the seed still needs variants
    todo = [(s, v) for s, v in need_repair if len(kept[s["id"]]) < a.per_seed]
    print(f"ref ok {stats['ref_ok']}, empty succeeds {stats['empty_succeeds']}, to repair {len(todo)}", flush=True)
    for s, v in todo:
        if len(kept[s["id"]]) >= a.per_seed:
            continue
        cs = repair_candidates(v["ref"], rng, a.repair)
        res = simulate(roll, [(c, v) for c in cs])
        hit = next((c for c, r in zip(cs, res) if r), None)
        if hit:
            v["ref"] = hit; v["ops"].append("ref_repaired"); kept[s["id"]].append(v); stats["repaired"] += 1
        else:
            stats["dropped"] += 1
    rows = []
    for s in seeds():
        rows.append(dict(s))
        for v in kept[s["id"]][:a.per_seed]:
            v["split"] = split_for(v["family"], rng)
            rows.append(v)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by = collections.Counter((r["family"], r["split"]) for r in rows)
    summ = dict(n=len(rows), by_family_split={f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())},
                per_seed={s["id"]: len(kept[s["id"]][:a.per_seed]) for s in seeds()}, stats=dict(stats),
                wall_s=round(time.time() - t0, 1))
    json.dump(summ, open(os.path.join(os.path.dirname(a.out), "goals_stats.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
