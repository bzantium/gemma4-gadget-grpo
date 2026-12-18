"""Which goal splits and seed tasks the SFT pairs and the GRPO train goals come from.

  python leakage.py <probe dir>
"""
import collections, json, os, sys
P = sys.argv[1]
G = {g["id"]: g for g in map(json.loads, open(os.path.join(P, "data/goals_v2.jsonl")))}
print("goals_v2 (family, split):", dict(collections.Counter((g["family"], g.get("split")) for g in G.values())))
sft = [json.loads(l) for l in open(os.path.join(P, "data/sft_v2.jsonl"))]
print("sft_v2 pairs by split:", dict(collections.Counter(G[r["goal"]]["split"] for r in sft)))
print("sft_v2 pairs by seed:", dict(sorted(collections.Counter(G[r["goal"]]["seed"] for r in sft).items())))
v3 = [json.loads(l) for l in open(os.path.join(P, "data/goals_v3.jsonl"))]
print("goals_v3 train seeds:", dict(sorted(collections.Counter(g["seed"] for g in v3 if g.get("split") == "train").items())))
held = {"A5", "B4", "D3"} | {f"C{i}" for i in range(1, 6)}
bad = [r["goal"] for r in sft if G[r["goal"]]["seed"] in held] + [g["id"] for g in v3 if g.get("split") == "train" and g["seed"] in held]
print("held-out seeds found in SFT pairs or goals_v3 train:", len(bad))
