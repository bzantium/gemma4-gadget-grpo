"""Paired 2-turn minus turn-1 pass@2 (goal-clustered and seed-task-clustered bootstrap SE), and
unbiased pass@k (k = 1, 2, 4, 8) at turn 1 and over 2 turns, per eval run.

  python paired_passk.py <probe dir> eval_base_heldout eval_grpo1s50_heldout ...
"""
import collections, json, math, os, random, sys
P = sys.argv[1]
G = {g["id"]: g for g in map(json.loads, open(os.path.join(P, "data/goals_v2.jsonl")))}

def passk(n, c, k):
  return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)

def boot(units, f, B=2000):
  random.seed(0); keys = list(units); est = f([units[k] for k in keys]); bs = []
  for _ in range(B):
    bs.append(f([units[k] for k in random.choices(keys, k=len(keys))]))
  return est, (sum((b - est) ** 2 for b in bs) / B) ** .5

for name in sys.argv[2:]:
  by = collections.defaultdict(lambda: collections.defaultdict(list))
  for e in map(json.loads, open(os.path.join(P, "runs/vm", name, "episodes.jsonl"))):
    fam = "C" if G[e["goal"]]["family"] == "C" else "seeds"
    by[fam][e["goal"]].append((int(e["turns"][0]["success"]), int(e["success"])))
  for fam, goals in sorted(by.items()):
    # per goal: (n, c1, c2turn) ; diff = mean(2turn) - pass@2(turn1), weighted by n
    def diff(gs):
      num = sum(sum(x[1] for x in g) - len(g) * passk(len(g), sum(x[0] for x in g), 2) for g in gs)
      return 100 * num / sum(len(g) for g in gs)
    d, se_goal = boot(goals, diff)
    tasks = collections.defaultdict(list)
    for gid, g in goals.items(): tasks[G[gid]["seed"]].append(g)
    _, se_task = boot(tasks, lambda ts: diff([g for t in ts for g in t]))
    pk = []
    for col in (0, 1):
      for k in (1, 2, 4, 8):
        pk.append(100 * sum(passk(len(g), sum(x[col] for x in g), k) for g in goals.values()) / len(goals))
    print(f"{name:24s} {fam:5s} 2turn-pass@2={d:+.1f} SEgoal={se_goal:.1f} SEtask={se_task:.1f} "
          f"| turn1 pass@1/2/4/8={pk[0]:.1f}/{pk[1]:.1f}/{pk[2]:.1f}/{pk[3]:.1f} "
          f"| 2turn pass@1/2/4/8={pk[4]:.1f}/{pk[5]:.1f}/{pk[6]:.1f}/{pk[7]:.1f}")
