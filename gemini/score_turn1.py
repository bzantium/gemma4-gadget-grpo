"""Score Gemini Flash's first answers on the held-out goals with the same simulator and reward as
Gemma's evals, one row per answer, for analysis/summary.py (no API calls).

  JAX_PLATFORMS=cpu python gemini/score_turn1.py results/raw/gemini-2026-12-18/flash_turn1.jsonl \
      data/goals_v2.jsonl results/raw/gemini-2026-12-18/flash_turn1.scored.jsonl
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gadget.reward import Scorer

src, goals, out = sys.argv[1:4]
G = {g["id"]: g for g in map(json.loads, open(goals))}
rows = [r for r in map(json.loads, open(src)) if not r.get("meta") and r["task"] in G]
sc, res = Scorer(), []
for i in range(0, len(rows), 64):
  ch = rows[i:i + 64]
  res += sc([r["text"] for r in ch], [G[r["task"]] for r in ch])
with open(out, "w") as f:
  for r, s in zip(rows, res):
    f.write(json.dumps(dict(task=r["task"], k=r["k"], t1_stage=s["stage"], t1_success=float(s["success"]))) + "\n")
print(f"{len(res)} answers, {sum(s['success'] for s in res)} successes")
