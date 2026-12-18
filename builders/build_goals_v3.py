"""data/goals_v3.jsonl: the harder train set for grpo2 (families A, B, D; no C data).

  python build_goals_v3.py --probe runs/probe_hard/episodes.jsonl --grpo1 runs/grpo1/episodes.jsonl
Train = hard candidates whose step-100 policy success over 8 samples is in [lo, hi] (default 10-80%)
      + goals_v2 train goals that grpo1 did not fully solve in its last visits (steps 80-99).
Held-out rows (heldout_seed, heldout_family, heldout_goal) and orig rows are copied unchanged, so the
held-out evals stay the same; probe rows outside the band are dropped. Writes goals_v3_stats.json.
"""
import argparse, collections, json
p = argparse.ArgumentParser()
p.add_argument("--cand", default="data/goals_hard_cand.jsonl")
p.add_argument("--probe", required=True)
p.add_argument("--grpo1", required=True)
p.add_argument("--lo", type=float, default=0.1)
p.add_argument("--hi", type=float, default=0.8)
p.add_argument("--recent_from", type=int, default=80)
p.add_argument("--out", default="data/goals_v3.jsonl")
a = p.parse_args()
rows = [json.loads(l) for l in open(a.cand)]
succ = collections.defaultdict(list)
for l in open(a.probe):
    e = json.loads(l); succ[e["goal"]].append(e["success"])
recent = collections.defaultdict(list)
for l in open(a.grpo1):
    e = json.loads(l); s = e["step"] - 50 if e["step"] >= 100 else e["step"]  # grpo1's post-resume labels were +50
    if s >= a.recent_from:
        recent[e["goal"]].append(e["success"])
out, st = [], collections.Counter()
rates = {}
for r in rows:
    if r["split"] == "probe":
        xs = succ.get(r["id"], [])
        if len(xs) < 8:
            st["probe_missing"] += 1; continue
        rate = sum(xs) / len(xs); rates[r["id"]] = rate
        if rate < a.lo:
            st["probe_too_hard"] += 1; continue
        if rate > a.hi:
            st["probe_too_easy"] += 1; continue
        r = dict(r, split="train", probe_success=round(rate, 3)); st["probe_kept"] += 1
    elif r["split"] == "train":
        xs = recent.get(r["id"], [])
        if xs and min(xs) == 1.0:
            st["old_train_solved_dropped"] += 1; continue
        st["old_train_kept"] += 1
    out.append(r)
with open(a.out, "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
tr = [r for r in out if r["split"] == "train"]
hist = collections.Counter(min(9, int(v * 10)) for v in rates.values())
summ = dict(train=len(tr), train_by_family=dict(collections.Counter(r["family"] for r in tr)),
            new_by_family=dict(collections.Counter(r["family"] for r in tr if "probe_success" in r)),
            stats=dict(st), probe_success_hist={f"{k*10}-{k*10+9}%" if k < 9 else "90-100%": hist[k] for k in range(10)},
            probe_mean_success=round(sum(rates.values()) / max(len(rates), 1), 3),
            heldout_rows=sum(r["split"].startswith("heldout") for r in out))
json.dump(summ, open(a.out.replace(".jsonl", "_stats.json"), "w"), indent=1)
print(json.dumps(summ))
