"""Run outputs -> results/*.tsv -> the AUTO tables in docs/results.md. Nothing is typed by hand.

    python analysis/summary.py results/raw/v6e8-2026-12-18 results/raw/gemini-2026-12-18 [results/raw/<more>]

Gemma runs are folders with episodes.jsonl (one line per episode: goal, success, turns[{success,
stage}]) and events.jsonl (the run's arguments). Gemini Flash's first answers are flash_turn1.scored.jsonl,
written by gemini/score_turn1.py (Flash has first answers only). Every row carries a ``source`` column. docs/results.md holds each
table between ``<!-- AUTO:<name> -->`` and ``<!-- /AUTO:<name> -->``; a rerun replaces exactly that
block and leaves the hand-written text around it.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import math
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DOC = os.path.join(ROOT, "docs", "results.md")
GOALS = os.path.join(ROOT, "data", "goals_v2.jsonl")

# Run folder -> label, in the order tables show them. Folders not listed are skipped.
LABELS = {
    "eval_base_heldout": "base", "eval_sft2s50_heldout": "SFT step 50", "eval_sft2s100_heldout": "SFT step 100",
    "eval_sft2_heldout": "SFT end", "eval_grpo1s50_heldout": "GRPO step 50 (picked)",
    "eval_grpo1s100_heldout": "GRPO step 100", "eval_grpo1s100_fast": "GRPO step 100 (fast eval)",
    "eval_grpo2s30_heldout": "GRPO-2 step 30", "eval_grpo2s50_heldout": "GRPO-2 step 50",
    "eval_grpo2s60_heldout": "GRPO-2 step 60",
    "flash": "Gemini Flash",
}
TASKS = ["A5", "B4", "D3", "C1", "C2", "C3", "C4", "C5"]
_G = None


def goals():
    global _G
    if _G is None:
        _G = {g["id"]: g for g in map(json.loads, open(GOALS))}
    return _G


def split_of(goal_id):
    return "C" if goals()[goal_id]["family"] == "C" else "seeds"


def episodes(dirs):
    """{label: (source, [(goal, turn1_success, final_success, turn1_valid)])} for every known run."""
    out = {}
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        for p in sorted(glob.glob(os.path.join(d, "*", "episodes.jsonl"))):
            run = os.path.basename(os.path.dirname(p))
            if run not in LABELS:
                continue
            eps = []
            for e in map(json.loads, open(p)):
                t = e["turns"][0]
                eps.append((e["goal"], int(t["success"]), int(e["success"]), int(t["stage"] == "ran")))
            out[LABELS[run]] = (f"{tag}/{run}/episodes.jsonl", eps)
        t1p = os.path.join(d, "flash_turn1.scored.jsonl")
        if os.path.exists(t1p):  # Gemini Flash: first answers only (its second turn, E12, was cancelled)
            eps = [(r["task"], int(r["t1_success"]), None, int(r["t1_stage"] == "ran")) for r in map(json.loads, open(t1p))]
            out[LABELS["flash"]] = (f"{tag}/flash_turn1.scored.jsonl", eps)
    return {k: out[k] for k in LABELS.values() if k in out}


def by_goal(eps, split=None, task=None):
    g = collections.defaultdict(list)
    for e in eps:
        if (split and split_of(e[0]) != split) or (task and goals()[e[0]]["seed"] != task):
            continue
        g[e[0]].append(e)
    return g


def pct(x):
    return round(100 * x, 1)


def passk(n, c, k):
    return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)


def boot_se(groups, f, b=2000):
    """Goal-clustered bootstrap SE of f over the goal groups (a lower bound: goals share tasks)."""
    keys = list(groups)
    if len(keys) < 2:
        return 0.0
    rng = random.Random(0)
    est = f([groups[k] for k in keys])
    vals = [f([groups[k] for k in rng.choices(keys, k=len(keys))]) for _ in range(b)]
    return math.sqrt(sum((v - est) ** 2 for v in vals) / b)


def mean_final(gs):
    xs = [e[2] for g in gs for e in g if e[2] is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def complete(eps):
    return all(e[2] is not None for e in eps)


# ------------------------------------------------------------------------- tables
def heldout(dirs):
    """2-turn and turn-1 success on held-out seed tasks and family C, with the goal-clustered SE."""
    header = ["run", "split", "episodes", "turn1_%", "2turn_%", "2turn_se", "2turn_se_task", "source"]
    rows = []
    for label, (src, eps) in episodes(dirs).items():
        for split in ("seeds", "C"):
            if not by_goal(eps, split):  # a run with one split only
                continue
            g = by_goal(eps, split)
            n = sum(len(v) for v in g.values())
            t1 = sum(e[1] for v in g.values() for e in v) / n
            two = mean_final(list(g.values())) if complete(eps) else float("nan")
            se = boot_se(g, mean_final) if complete(eps) else float("nan")
            tasks = collections.defaultdict(list)
            for gid, v in g.items():
                tasks[goals()[gid]["seed"]].extend(v)
            se_t = boot_se(tasks, mean_final) if complete(eps) else float("nan")
            rows.append([label, split, n, pct(t1), pct(two) if two == two else "-", pct(se) if se == se else "-",
                         pct(se_t) if se_t == se_t else "-", src])
    return header, rows


SIDE = {"GRPO step 100 (fast eval)"}  # a check of the fast eval path; shown in the heldout table only


def per_task(dirs):
    """2-turn success per held-out task (turn 1 for a run without second turns)."""
    header = ["run"] + TASKS + ["source"]
    rows = []
    for label, (src, eps) in episodes(dirs).items():
        if label in SIDE:
            continue
        cells = []
        for t in TASKS:
            v = [e for g in by_goal(eps, task=t).values() for e in g]
            col = 2 if complete(v) else 1
            cells.append(pct(sum(e[col] for e in v) / len(v)) if v else "-")
        rows.append([label + ("" if complete(eps) else " (turn 1)")] + cells + [src])
    return header, rows


def per_task_turn1(dirs):
    """First-try success per held-out task, every run (Gemini Flash has first tries only)."""
    header = ["run"] + TASKS + ["source"]
    rows = []
    for label, (src, eps) in episodes(dirs).items():
        if label in SIDE:
            continue
        cells = []
        for t in TASKS:
            v = [e for g in by_goal(eps, task=t).values() for e in g]
            cells.append(pct(sum(e[1] for e in v) / len(v)) if v else "-")
        rows.append([label] + cells + [src])
    return header, rows


def validity(dirs):
    """Format vs physics: share of first answers the simulator ran, and success among those."""
    header = ["run", "split", "turn1_valid_%", "turn1_success_%", "success_among_valid_%", "source"]
    rows = []
    for label, (src, eps) in episodes(dirs).items():
        if label in SIDE:
            continue
        for split in ("seeds", "C"):
            if not by_goal(eps, split):  # a run with one split only
                continue
            v = [e for g in by_goal(eps, split).values() for e in g]
            nv = sum(e[3] for e in v)
            rows.append([label, split, pct(nv / len(v)), pct(sum(e[1] for e in v) / len(v)),
                         pct(sum(e[1] for e in v) / nv) if nv else "-", src])
    return header, rows


def second_turn(dirs):
    """Is a second look worth more than a fresh first try? 2-turn success minus turn-1 pass@2 (two
    independent first answers, unbiased from the samples per goal), with a paired goal-clustered SE."""
    header = ["run", "split", "2turn_%", "turn1_pass@2_%", "difference", "difference_se", "source"]

    def diff(gs):
        num = sum(sum(e[2] for e in g) - len(g) * passk(len(g), sum(e[1] for e in g), 2) for g in gs)
        return num / sum(len(g) for g in gs)

    rows = []
    for label, (src, eps) in episodes(dirs).items():
        if not complete(eps) or label in SIDE:
            continue
        for split in ("seeds", "C"):
            if not by_goal(eps, split):  # a run with one split only
                continue
            g = by_goal(eps, split)
            gs = list(g.values())
            p2 = sum(len(v) * passk(len(v), sum(e[1] for e in v), 2) for v in gs) / sum(len(v) for v in gs)
            rows.append([label, split, pct(mean_final(gs)), pct(p2), pct(diff(gs)), pct(boot_se(g, diff)), src])
    return header, rows


def coverage(dirs):
    """pass@k (unbiased) over the samples per goal: does training reach new designs or sharpen known ones?"""
    header = ["run", "split", "turn1_pass@1", "turn1_pass@8", "2turn_pass@1", "2turn_pass@8", "source"]
    rows = []
    for label, (src, eps) in episodes(dirs).items():
        if label in SIDE:
            continue
        for split in ("seeds", "C"):
            if not by_goal(eps, split):  # a run with one split only
                continue
            gs = list(by_goal(eps, split).values())
            c = lambda col, k: pct(sum(passk(len(v), sum(e[col] for e in v), k) for v in gs) / len(gs))
            two = complete(eps)
            rows.append([label, split, c(1, 1), c(1, 8), c(2, 1) if two else "-", c(2, 8) if two else "-", src])
    return header, rows


PRE_RL = ["base", "SFT step 50", "SFT step 100", "SFT end"]


def reach(dirs):
    """Goals solved at least once in 8 samples (2 turns), against every pre-RL sample pooled (base and
    the three SFT checkpoints, 32 samples per goal). With pass@1 this low, pass@8 cannot tell
    sharpening from new designs; 'new' counts goals no pre-RL sample ever solved."""
    header = ["run", "split", "goals", "goals_solved", "new_vs_pre_RL_pool", "source"]
    runs = episodes(dirs)
    pool = collections.defaultdict(int)
    for lab in PRE_RL:
        if lab in runs:
            for e in runs[lab][1]:
                pool[e[0]] |= int(e[2] or 0)
    rows = []
    for label, (src, eps) in runs.items():
        if label in SIDE or not complete(eps):
            continue
        for split in ("seeds", "C"):
            if not by_goal(eps, split):  # a run with one split only
                continue
            g = by_goal(eps, split)
            solved = {gid for gid, v in g.items() if any(e[2] for e in v)}
            new = {gid for gid in solved if not pool.get(gid)}
            rows.append([label, split, len(g), len(solved), len(new) if label not in PRE_RL else "-", src])
    for split in ("seeds", "C"):
        ks = [k for k in pool if split_of(k) == split]
        if ks:
            rows.append(["pre-RL pool (base + SFT, 32 per goal)", split, len(ks), sum(pool[k] for k in ks), "-", "pooled"])
    return header, rows


def signal_left(dirs):
    """GRPO step 50 to 100 (after the training set saturated): which families the groups that still
    had a reward spread came from."""
    header = ["run", "steps", "groups", "groups_with_spread", "A", "B", "D", "source"]
    rows = []
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        p = os.path.join(d, "grpo1", "episodes.jsonl")
        if not os.path.exists(p):
            continue
        groups = collections.defaultdict(list)
        for e in map(json.loads, open(p)):
            s = e["step"] - 50 if e["step"] >= 100 else e["step"]
            if s >= 50:
                groups[(s, e["group_id"], e["goal"])].append(e["reward"])
        spread = [k[2] for k, r in groups.items() if len(set(r)) > 1]
        fam = collections.Counter(g[0] for g in spread)
        rows.append(["grpo1", "50-100", len(groups), len(spread), fam["A"], fam["B"], fam["D"], f"{tag}/grpo1/episodes.jsonl"])
    return header, rows


def second_turn_after(dirs):
    """Episodes won on the second turn, split by what the first answer did: rejected by the simulator
    (the feedback is the rejection message) or ran and missed (the feedback is the trajectory report).
    fixed_after_miss_% is the share of ran-and-missed first answers that the second turn fixed."""
    header = ["run", "split", "turn2_wins", "after_rejected", "after_ran_and_missed", "fixed_after_miss_%", "source"]
    rows = []
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        for p in sorted(glob.glob(os.path.join(d, "*", "episodes.jsonl"))):
            run = os.path.basename(os.path.dirname(p))
            if run not in LABELS or not run.startswith("eval_") or LABELS[run] in SIDE:
                continue
            eps = [e for e in map(json.loads, open(p))]
            for split in ("seeds", "C"):
                v = [e for e in eps if split_of(e["goal"]) == split]
                if not v:  # a run with one split only
                    continue
                wins = [e for e in v if len(e["turns"]) > 1 and e["turns"][1]["success"]]
                missed = [e for e in v if e["turns"][0]["stage"] == "ran" and not e["turns"][0]["success"]]
                fixed = [e for e in missed if len(e["turns"]) > 1 and e["turns"][1]["success"]]
                rows.append([LABELS[run], split, len(wins), sum(e["turns"][0]["stage"] != "ran" for e in wins),
                             sum(e["turns"][0]["stage"] == "ran" for e in wins),
                             pct(len(fixed) / len(missed)) if missed else "-", f"{tag}/{run}/episodes.jsonl"])
    return header, rows


def train_signal(dirs):
    """Per 10 GRPO steps on the training goals: share of groups whose 8 rewards are all equal (no
    advantage, no gradient) and the training success rate. grpo1's records after its step-50 resume
    carry step + 50 and are relabelled."""
    header = ["run", "steps", "steps_in_block", "zero_advantage_%", "train_success_%", "source"]
    rows = []
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        for run, relabel in (("grpo1", (100, 50)), ("grpo2", (10**9, 0))):
            p = os.path.join(d, run, "episodes.jsonl")
            if not os.path.exists(p):
                continue
            groups, succ = collections.defaultdict(list), collections.defaultdict(list)
            for e in map(json.loads, open(p)):
                s = e["step"] - relabel[1] if e["step"] >= relabel[0] else e["step"]
                groups[(s // 10, s, e["group_id"])].append(e["reward"])
                succ[s // 10].append(e["success"])
            blocks = collections.defaultdict(lambda: [0, 0, set()])
            for (b, step, _), r in groups.items():
                blocks[b][0] += 1
                blocks[b][1] += len(set(r)) == 1
                blocks[b][2].add(step)
            for b in sorted(blocks):
                n, z, steps = blocks[b]
                rows.append([run, f"{10 * b}-{10 * b + 9}", len(steps), pct(z / n), pct(sum(succ[b]) / len(succ[b])),
                             f"{tag}/{run}/episodes.jsonl"])
    return header, rows


TABLES = {"heldout": heldout, "per_task": per_task, "validity": validity, "second_turn": second_turn,
          "coverage": coverage, "reach": reach, "per_task_turn1": per_task_turn1, "second_turn_after": second_turn_after,
          "train_signal": train_signal, "signal_left": signal_left}


def env(dirs):
    """results/env.tsv: the settings of every Gemma run, from the start event of its events.jsonl."""
    keys = ["model_path", "split", "num_steps", "goals_per_step", "num_generations", "max_turns",
            "max_tokens_per_turn", "temperature", "lora_rank", "expert_lora_rank", "lr", "beta", "epsilon", "epsilon_high", "seed"]
    header = ["source"] + keys
    rows = []
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        for p in sorted(glob.glob(os.path.join(d, "*", "events.jsonl"))):
            for e in map(json.loads, open(p)):
                if e.get("event") == "start":
                    a = dict(e.get("args", {}))
                    if a.get("eval_only"):
                        a["lr"] = 0  # evals roll out and score only; the actor update is skipped
                    rows.append([os.path.relpath(p, os.path.dirname(os.path.normpath(d)))] + [a.get(k, "") for k in keys])
                    break
    return header, rows


def write_tsv(name, header, rows):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"{name}.tsv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return path


def md_table(header, rows):
    def cell(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return f"{v:,}"  # thousands with commas, ints and floats alike
        return " ".join(str(v).split()).replace("|", "\\|")  # one line, no stray column breaks
    num = [bool(rows) and all(isinstance(r[i], (int, float)) for r in rows) for i in range(len(header))]
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---:" if n else "---" for n in num) + "|"]  # fmt: skip
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def refresh_docs(tables):
    if not os.path.exists(DOC):
        return []
    text = open(DOC).read()
    done = []
    for name, (header, rows) in tables.items():
        pat = re.compile(rf"(<!-- AUTO:{re.escape(name)} -->).*?(<!-- /AUTO:{re.escape(name)} -->)", re.S)
        if pat.search(text):
            table = md_table(header, rows) if rows else "(no rows)"
            text = pat.sub(lambda m: f"{m.group(1)}\n{table}\n{m.group(2)}", text)
            done.append(name)
    open(DOC, "w").write(text)
    return done


def main(dirs):
    if not dirs:
        sys.exit("usage: python analysis/summary.py results/raw/<RUN_TAG> [...]")
    tables = {name: fn(dirs) for name, fn in TABLES.items()}
    for name, (header, rows) in {**tables, "env": env(dirs)}.items():
        print("wrote", write_tsv(name, header, rows), f"({len(rows)} rows)")
    print("refreshed AUTO blocks:", ", ".join(refresh_docs(tables)) or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
