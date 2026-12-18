"""Turn 2 after a failed turn 1: how often it copies the turn-1 design, and how often it succeeds.

  python turn2.py <probe dir> eval_base_heldout ...
"""
import collections, json, os, sys
P = sys.argv[1]
G = {g["id"]: g for g in map(json.loads, open(os.path.join(P, "data/goals_v2.jsonl")))}
for name in sys.argv[2:]:
  c = collections.defaultdict(collections.Counter)
  for e in map(json.loads, open(os.path.join(P, "runs/vm", name, "episodes.jsonl"))):
    if len(e["turns"]) < 2: continue
    fam = "C" if G[e["goal"]]["family"] == "C" else "seeds"
    t1, t2 = e["turns"][:2]; k = c[fam]
    k["n"] += 1; k["copied"] += bool(t2.get("copied")); k["succ"] += t2["success"]
    k["t1invalid"] += t1["stage"] != "ran"; k["succ_after_invalid"] += t2["success"] * (t1["stage"] != "ran")
  for f, k in sorted(c.items()):
    n = k["n"]
    print(f"{name:24s} {f:5s} turn2 n={n} copied={100*k['copied']/n:.1f} t2succ={100*k['succ']/n:.1f} "
          f"t1invalid={100*k['t1invalid']/n:.1f} t2succ|t1invalid={100*k['succ_after_invalid']/max(k['t1invalid'],1):.1f}")
