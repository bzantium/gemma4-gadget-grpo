"""Reward server for RL: the Kinetix simulator in its own process (own venv, host CPU), JSON lines over stdio.

  JAX_PLATFORMS=cpu python sim_server.py [--goals data/goals.jsonl]
Request  (one line): {"texts": ["model answer", ...], "goals": ["goal id", ...]}
Response (one line): {"rows": [{"reward", "success", "stage", "copied", "feedback", ...}, ...], "sim_s": seconds}
Anything the server prints for itself goes to stderr; stdout carries only responses.
Without --goals the 20 hand-made tasks are used.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_goals(path):
    if not path:
        from gadget.tasks import TASKS
        return {t["id"]: t for t in TASKS}
    return {g["id"]: g for g in map(json.loads, open(path))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--goals", default="")
    a = p.parse_args()
    out = sys.stdout
    sys.stdout = sys.stderr  # keep stray prints off the protocol stream
    goals = load_goals(a.goals)
    from gadget.reward import Scorer, feedback
    scorer = Scorer()
    print(f"sim_server ready, {len(goals)} goals", file=sys.stderr, flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        t0 = time.time()
        tasks = [goals[g] for g in req["goals"]]
        rows = scorer(req["texts"], tasks)
        for r, t in zip(rows, tasks):
            if not r["success"]:
                r["feedback"] = feedback(r, t)
        out.write(json.dumps(dict(rows=rows, sim_s=round(time.time() - t0, 2))) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
