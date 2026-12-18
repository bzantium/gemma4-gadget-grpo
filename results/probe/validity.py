"""Turn-1 validity, turn-1 success among valid designs, and 2-turn success per eval run.

  python validity.py <probe dir> eval_base_heldout eval_grpo1s50_heldout ...
Reads <probe>/runs/vm/<run>/episodes.jsonl and <probe>/data/goals_v2.jsonl. 'valid' = the design
ran in the simulator (stage 'ran'); the rest were rejected before simulation (stage 'invalid').
"""
import collections, json, os, sys
P = sys.argv[1]
G = {g["id"]: g for g in map(json.loads, open(os.path.join(P, "data/goals_v2.jsonl")))}
for name in sys.argv[2:]:
  agg = collections.defaultdict(collections.Counter)
  for e in map(json.loads, open(os.path.join(P, "runs/vm", name, "episodes.jsonl"))):
    fam = "C" if G[e["goal"]]["family"] == "C" else "seeds"
    t = e["turns"][0]; c = agg[fam]
    c["n"] += 1; c["t1valid"] += t["stage"] == "ran"; c["t1succ"] += t["success"]; c["succ"] += e["success"]
    if len(e["turns"]) > 1: c["t2valid"] += e["turns"][1]["stage"] == "ran"; c["t2n"] += 1
  for f, c in sorted(agg.items()):
    n, v = c["n"], c["t1valid"]
    print(f"{name:24s} {f:5s} n={n} t1valid={100*v/n:.1f} t1succ={100*c['t1succ']/n:.1f} "
          f"t1succ|valid={100*c['t1succ']/max(v,1):.1f} 2turn={100*c['succ']/n:.1f} t2valid={100*c['t2valid']/max(c['t2n'],1):.1f}")
