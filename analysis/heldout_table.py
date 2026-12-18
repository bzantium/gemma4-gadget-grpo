"""Per-base-task held-out success (turn 1 and 2 turns) from eval episodes.jsonl files, vs a base run.

  python analysis/heldout_table.py base=runs/vm/eval_base_heldout sft2=runs/vm/eval_sft2_heldout ...
     [--gemini runs/heldout_gflash.scored]   (first name is the reference for the change column)
"""
import collections, json, sys

G = {g["id"]: g for g in map(json.loads, open("data/goals_v2.jsonl"))}
runs = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
ORDER = ["C1", "C2", "C3", "C4", "C5", "C (all)", "A5", "B4", "D3", "seeds (all)"]


def table(path):
  agg = collections.defaultdict(lambda: [[], []])
  for e in map(json.loads, open(f"{path}/episodes.jsonl")):
    g = G[e["goal"]]
    keys = [g["seed"], "C (all)" if g["family"] == "C" else "seeds (all)"]
    for k in keys:
      agg[k][0].append(e["turns"][0]["success"]); agg[k][1].append(e["success"])
  return {k: (len(v[0]), sum(v[0]) / len(v[0]), sum(v[1]) / len(v[1])) for k, v in agg.items()}


tabs = {name: table(path) for name, path in runs}
ref = runs[0][0]
head = "| base task | " + " | ".join(f"{n} turn1 | {n} 2-turn" for n, _ in runs) + " | n |"
print(head)
print("|" + "---|" * (2 * len(runs) + 2))
for k in ORDER:
  cells = []
  for n, _ in runs:
    t = tabs[n].get(k)
    if not t:
      cells += ["", ""]; continue
    r = tabs[ref].get(k)
    d1 = "" if n == ref or not r else f" ({100 * (t[1] - r[1]):+.1f})"
    d2 = "" if n == ref or not r else f" ({100 * (t[2] - r[2]):+.1f})"
    cells += [f"{100 * t[1]:.1f}{d1}", f"{100 * t[2]:.1f}{d2}"]
  n_ = tabs[ref].get(k, (0,))[0]
  print(f"| {k} | " + " | ".join(cells) + f" | {n_} |")
