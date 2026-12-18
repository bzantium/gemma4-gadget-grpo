"""Candidate hard train goals: data/goals_hard_cand.jsonl (split "probe"), checked on CPU.

  JAX_PLATFORMS=cpu python make_hard_goals.py --per_seed 20
Kept candidates: scene in the arena without new overlaps, the empty design fails, and the scene is not
near-identical to any held-out goal (heldout_seed A5/B4/D3 variants, heldout_family C, heldout_goal):
scene distance >= --min_dist and not the same text with the same objects. Writes a stats json.
"""
import argparse, collections, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget.core import make_rollout
from gadget.goals import scene_ok
from gadget.hard_goals import hard_variant, scene_dist, HARD_FAMILIES, HELDOUT_SEEDS
from make_goals import simulate

p = argparse.ArgumentParser()
p.add_argument("--goals", default="data/goals_v2.jsonl")
p.add_argument("--per_seed", type=int, default=20)
p.add_argument("--tries", type=int, default=40)
p.add_argument("--min_dist", type=float, default=0.25)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--out", default="data/goals_hard_cand.jsonl")
a = p.parse_args()
rng = random.Random(a.seed)
goals = [json.loads(l) for l in open(a.goals)]
heldout = [g for g in goals if g["split"] in ("heldout_seed", "heldout_family")]  # heldout_goal = leaky train-seed jitters, diagnostic only
seeds = [g for g in goals if g["split"] == "orig" and g["family"] in HARD_FAMILIES and g["id"] not in HELDOUT_SEEDS]
print("seeds", [s["id"] for s in seeds], "heldout", len(heldout), flush=True)
t0 = time.time(); stats = collections.Counter(); cands = []
for s in seeds:
    got = 0
    for k in range(1, a.tries + 1):
        if got >= a.per_seed * 2:
            break
        v = hard_variant(s, rng, k)
        if not scene_ok(v, s):
            stats["scene_bad"] += 1; continue
        cands.append(v); got += 1
roll = make_rollout(300)
empty_ok = simulate(roll, [({"parts": []}, v) for v in cands])
kept = collections.defaultdict(list); nn = []
for v, e in zip(cands, empty_ok):
    if e:
        stats["empty_succeeds"] += 1; continue
    d, hid = min((scene_dist(v, h), h["id"]) for h in heldout if h["family"] == v["family"]) if any(
        h["family"] == v["family"] for h in heldout) else (9.9, None)
    same_text = any(h["goal"] == v["goal"] and scene_dist(v, h) < 1.0 for h in heldout)
    if d < a.min_dist or same_text:
        stats["near_heldout"] += 1; continue
    if len(kept[v["seed"]]) < a.per_seed:
        kept[v["seed"]].append(v); nn.append((d, v["id"], hid))
rows = [v for s in seeds for v in kept[s["id"]]]
rows = rows[: len(rows) // 8 * 8]
with open(a.out, "w") as f:
    for r in goals + rows:  # held-out goals stay in the file (for the sim server); probe rows are new
        f.write(json.dumps(r) + "\n")
nn.sort()
base = sorted(min(scene_dist(g, h) for h in heldout if h["family"] == g["family"])
              for g in goals if g["split"] == "train" and any(h["family"] == g["family"] for h in heldout))
summ = dict(n=len(rows), existing_train_nn_heldout=dict(min=round(base[0], 3), median=round(base[len(base) // 2], 3)), per_seed={s["id"]: len(kept[s["id"]]) for s in seeds},
            per_family=dict(collections.Counter(r["family"] for r in rows)), stats=dict(stats),
            nn_heldout_min=nn[:3], nn_heldout_median=nn[len(nn) // 2][0] if nn else None,
            ops=dict(collections.Counter(o.rstrip("0123456789.+-").replace("heavy", "heavy") for r in rows for o in r["ops"])),
            wall_s=round(time.time() - t0, 1))
json.dump(summ, open(a.out.replace(".jsonl", "_stats.json"), "w"), indent=1)
print(json.dumps(summ))
