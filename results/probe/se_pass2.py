"""2-turn success with binomial and goal-clustered bootstrap SE, and the no-feedback control:
turn-1 pass@2 (two independent first tries per goal, unbiased estimator from the 8 samples).

  python se_pass2.py <probe dir> eval_base_heldout eval_grpo1s50_heldout ...
If turn 2 used the simulator's feedback, 2-turn success should beat turn-1 pass@2.
"""
import collections, json, math, os, random, sys
P = sys.argv[1]
G = {g["id"]: g for g in map(json.loads, open(os.path.join(P, "data/goals_v2.jsonl")))}
for name in sys.argv[2:]:
  by = collections.defaultdict(lambda: collections.defaultdict(list))
  for e in map(json.loads, open(os.path.join(P, "runs/vm", name, "episodes.jsonl"))):
    fam = "C" if G[e["goal"]]["family"] == "C" else "seeds"
    by[fam][e["goal"]].append((e["turns"][0]["success"], e["success"]))
  for fam, goals in sorted(by.items()):
    allv = [x for g in goals.values() for x in g]; n = len(allv); p = sum(x[1] for x in allv) / n
    keys = list(goals); random.seed(0); bs = []
    for _ in range(2000):
      s = [x for k in random.choices(keys, k=len(keys)) for x in goals[k]]; bs.append(sum(x[1] for x in s) / len(s))
    bs.sort(); se_cl = (sum((b - p) ** 2 for b in bs) / len(bs)) ** .5
    tot = 0
    for g in goals.values():
      k = len(g); c = sum(int(x[0]) for x in g)
      tot += (1 - math.comb(k - c, 2) / math.comb(k, 2)) * k if k >= 2 else 0
    print(f"{name:24s} {fam:5s} n={n} goals={len(goals)} 2turn={100*p:.1f} SEbin={100*math.sqrt(p*(1-p)/n):.1f} "
          f"SEgoal={100*se_cl:.1f} CI95=[{100*bs[50]:.1f},{100*bs[1949]:.1f}] t1pass@2={100*tot/n:.1f}")
