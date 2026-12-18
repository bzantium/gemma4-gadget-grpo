"""Build the SFT warm-start set: simulator-checked Gemini answers + evolutionary-search wins, deduplicated.

  JAX_PLATFORMS=cpu python build_sft.py --goals data/goals.jsonl \
      --gemini runs/sft_gflash_w1.jsonl,... --search runs/sft_search_s0.wins.jsonl,... --out data/sft.jsonl
Each Gemini answer is re-scored here (copy repair as in the RL reward); only successes on train goals
are kept. Dedup key: the design with every number rounded to a 0.25 grid. Per goal at most
--cap_gemini Gemini and --cap_search search pairs. Search wins get a templated one-line plan so
every answer reads "plan, then JSON". Writes data/sft.jsonl and data/sft_stats.json.
"""
import argparse, collections, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget.core import extract_json
from gadget.prompt import build_prompt
from gadget.reward import Scorer, strip_scene_copies


def grid_key(d):
    def r(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return v
        return round(float(v) * 4) / 4
    def norm(o):
        if isinstance(o, dict):
            return {k: norm(v) for k, v in sorted(o.items()) if k != "id"}
        if isinstance(o, list):
            return sorted((norm(x) for x in o), key=lambda z: json.dumps(z, sort_keys=True))
        return r(o)
    return json.dumps(norm({k: d.get(k, []) for k in ("parts", "joints", "thrusters")}), sort_keys=True)


def compact_json(d):
    lines = ["{"]
    keys = ["parts", "joints", "thrusters"]
    for i, k in enumerate(keys):
        items = d.get(k, []) or []
        end = "," if i < len(keys) - 1 else ""
        if not items:
            lines.append(f' "{k}": []{end}'); continue
        lines.append(f' "{k}": [')
        for j, it in enumerate(items):
            lines.append("  " + json.dumps(it) + ("," if j < len(items) - 1 else ""))
        lines.append(f" ]{end}")
    lines.append("}")
    return "\n".join(lines)


def describe(d, task):
    """Templated plan for a search design."""
    s = []
    green = next(o["id"] for o in task["scene"] if o.get("role") == "green")
    jointed = {j[k] for j in d.get("joints", []) for k in ("a", "b")}
    parts = {p["id"]: p for p in d.get("parts", [])}
    for p in d.get("parts", []):
        if p["id"] in jointed:
            continue
        if p["shape"] == "box" and p.get("fixed"):
            a = math.radians(p.get("angle", 0)); hx, hy = p["w"] / 2 * math.cos(a), p["w"] / 2 * math.sin(a)
            (x1, y1), (x2, y2) = sorted([(p["x"] - hx, p["y"] - hy), (p["x"] + hx, p["y"] + hy)], key=lambda q: -q[1])
            s.append(f"a fixed plank from ({x1:.2f}, {y1:.2f}) down to ({x2:.2f}, {y2:.2f})" if abs(y1 - y2) > 0.05
                     else f"a fixed flat plank at y={p['y']:.2f} from x={p['x'] - p['w'] / 2:.2f} to {p['x'] + p['w'] / 2:.2f}")
        elif p["shape"] == "box":
            s.append(f"a loose block at ({p['x']:.2f}, {p['y']:.2f}) that falls")
        else:
            s.append(f"a loose ball of radius {p['r']:.2f} dropped from ({p['x']:.2f}, {p['y']:.2f})")
    for j in d.get("joints", []):
        a, b = j["a"], j["b"]
        pb = parts.get(b, {})
        if pb.get("shape") == "ball":
            s.append(f"wheel '{b}' pinned to '{a}' at ({j['x']:.2f}, {j['y']:.2f}) turning {j['motor']}")
        elif j.get("motor", "none") == "none":
            s.append(f"'{b}' hinged to '{a}' at ({j['x']:.2f}, {j['y']:.2f}), swinging freely under gravity")
        else:
            s.append(f"'{b}' hinged to '{a}' at ({j['x']:.2f}, {j['y']:.2f}), driven {j['motor']} at speed {j['speed']}")
    for t in d.get("thrusters", []):
        s.append(f"a thruster on '{t['part']}' pushing toward {t['push_angle'] % 360:.0f} degrees with power {t['power']:.2f}")
    if not s:
        return f"No gadget is needed beyond what is listed: the green '{green}' reaches the goal."
    return f"Plan: use {'; '.join(s)}. This moves the green '{green}' onto the blue goal."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--goals", default="data/goals.jsonl")
    p.add_argument("--gemini", default="")
    p.add_argument("--search", default="")
    p.add_argument("--cap_gemini", type=int, default=16)
    p.add_argument("--cap_search", type=int, default=12)
    p.add_argument("--out", default="data/sft.jsonl")
    a = p.parse_args()
    goals = {g["id"]: g for g in map(json.loads, open(a.goals))}
    train = {i for i, g in goals.items() if g["split"] == "train"}
    keys = collections.defaultdict(set)
    pairs = collections.defaultdict(list)
    st = collections.Counter()
    # Gemini
    rows = [json.loads(l) for f in filter(None, a.gemini.split(",")) for l in open(f)]
    rows = [r for r in rows if not r.get("meta") and r["task"] in train and r.get("text")]
    scorer = Scorer()
    res = []
    for i in range(0, len(rows), 128):
        ch = rows[i:i + 128]
        res += scorer([r["text"] for r in ch], [goals[r["task"]] for r in ch])
    for r, sc in zip(rows, res):
        st["gemini_answers"] += 1
        if not sc["success"]:
            continue
        st["gemini_success"] += 1
        d, _ = strip_scene_copies(extract_json(r["text"]), goals[r["task"]])
        k = grid_key(d)
        if k in keys[r["task"]] or sum(x["source"] == "gemini" for x in pairs[r["task"]]) >= a.cap_gemini:
            st["gemini_dup_or_cap"] += 1; continue
        keys[r["task"]].add(k)
        plan = r["text"].split("```")[0].strip()
        ans = (plan + "\n" if plan else "") + "```json\n" + compact_json(d) + "\n```"
        pairs[r["task"]].append(dict(goal=r["task"], source="gemini", answer=ans, design=d))
    # search
    wins = [json.loads(l) for f in filter(None, a.search.split(",")) for l in open(f)]
    random.Random(0).shuffle(wins)
    for w in wins:
        if w["task"] not in train:
            continue
        st["search_wins"] += 1
        d = w["design"]; k = grid_key(d)
        if k in keys[w["task"]] or sum(x["source"] == "search" for x in pairs[w["task"]]) >= a.cap_search:
            st["search_dup_or_cap"] += 1; continue
        keys[w["task"]].add(k)
        ans = describe(d, goals[w["task"]]) + "\n```json\n" + compact_json(d) + "\n```"
        pairs[w["task"]].append(dict(goal=w["task"], source="search", answer=ans, design=d, signature=w.get("signature")))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n = 0
    with open(a.out, "w") as f:
        for gid in sorted(pairs):
            for x in pairs[gid]:
                x["prompt"] = build_prompt(goals[gid], "base")
                x["family"] = goals[gid]["family"]
                f.write(json.dumps(x) + "\n"); n += 1
    fam = collections.Counter((x["family"], x["source"]) for v in pairs.values() for x in v)
    per_goal = [len(pairs.get(g, [])) for g in sorted(train)]
    summ = dict(pairs=n, train_goals=len(train), goals_with_pairs=sum(1 for v in per_goal if v),
                per_goal_min=min(per_goal), per_goal_median=sorted(per_goal)[len(per_goal) // 2], per_goal_max=max(per_goal),
                by_family_source={f"{k[0]}/{k[1]}": v for k, v in sorted(fam.items())}, counts=dict(st))
    json.dump(summ, open(os.path.join(os.path.dirname(a.out), "sft_stats.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
