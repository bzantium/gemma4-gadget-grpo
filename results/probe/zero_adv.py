"""Share of GRPO groups whose 8 rewards are all equal (zero advantage), per 10 steps.

  python zero_adv.py <probe dir>
grpo1 records after the step-50 resume carry step + 50; they are relabelled (see the probe's
analysis/grpo_curve.py).
"""
import collections, json, os, sys
P = sys.argv[1]
for run, rel in (("grpo1", (100, 50)), ("grpo2", (10**9, 0))):
  g = collections.defaultdict(list)
  for l in open(os.path.join(P, "runs/vm", run, "episodes.jsonl")):
    e = json.loads(l); s = e["step"]; s = s - rel[1] if s >= rel[0] else s
    g[(s, e["group_id"])].append(e["reward"])
  blk = collections.defaultdict(lambda: [0, 0])
  for (s, _), r in g.items():
    blk[s // 10][0] += 1; blk[s // 10][1] += len(set(r)) == 1
  print(run, "steps:zero-advantage %:", " ".join(f"{b*10}-{b*10+9}:{round(100*z/n)}" for b, (n, z) in sorted(blk.items())))
