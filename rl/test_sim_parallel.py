"""Parallel sim servers give the same rows as one server (batch- and server-invariance), and how much faster.

  python rl/test_sim_parallel.py --sim_python ~/gadget/venv_k/bin/python --n 256 --servers 8 --cpus 18
Scores the same answers (SFT answers on train goals, half of them with every number nudged so that
some miss or break) concurrently through one server and through N servers, then compares reward,
success and stage row by row.
"""
import argparse, concurrent.futures as cf, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_client import SimClient

PROBE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--sim_python", required=True)
p.add_argument("--goals", default="data/goals_v2.jsonl")
p.add_argument("--data", default="data/sft_v2.jsonl")
p.add_argument("--n", type=int, default=256)
p.add_argument("--servers", type=int, default=8)
p.add_argument("--cpus", type=int, default=18)
p.add_argument("--window_s", type=float, default=1.0)
a = p.parse_args()
rng = random.Random(0)
rows = [json.loads(l) for l in open(os.path.join(PROBE, a.data))]
rng.shuffle(rows)
items = []
for i, r in enumerate(rows[:a.n]):
  t = r["answer"]
  if i % 2:
    t = re.sub(r"(?<=: )-?\d+\.\d+", lambda m: f"{float(m.group()) + rng.uniform(-0.4, 0.4):.2f}", t)
  items.append((t, r["goal"]))


def run(n_servers, cpus):
  c = SimClient(os.path.join(PROBE, "sim_server.py"), python=a.sim_python, goals=os.path.join(PROBE, a.goals),
                window_s=a.window_s, n_servers=n_servers, cpus_per_server=cpus)
  c.score(items[0][0], items[0][1])  # warm up: import + compile of the first bucket
  if n_servers > 1:
    with cf.ThreadPoolExecutor(n_servers * 4) as ex:  # warm every server's buckets
      list(ex.map(lambda x: c.score(*x), items[:n_servers * 16]))
  c.reset_stats()
  t = time.time()
  with cf.ThreadPoolExecutor(128) as ex:
    out = list(ex.map(lambda x: c.score(*x), items))
  wall = time.time() - t
  st = c.reset_stats()
  c.close()
  return out, wall, st


r1, w1, s1 = run(1, 0)
rn, wn, sn = run(a.servers, a.cpus)
key = lambda r: (r["reward"], r["success"], r["stage"])
diff = [i for i, (x, y) in enumerate(zip(r1, rn)) if key(x) != key(y)]
print(json.dumps({"n": len(items), "success": sum(r["success"] for r in r1), "stages": sorted({r["stage"] for r in r1}),
                  "wall_1": round(w1, 1), "wall_n": round(wn, 1), "speedup": round(w1 / max(wn, 1e-9), 2),
                  "stats_1": s1, "stats_n": sn, "mismatches": len(diff),
                  "examples": [(i, key(r1[i]), key(rn[i])) for i in diff[:5]]}))
sys.exit(1 if diff else 0)
