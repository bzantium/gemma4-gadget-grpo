"""SimClient against the real sim_server.py (Kinetix venv): hand-made reference designs succeed,
a non-answer gets reward 0 and a feedback text, and concurrent calls are batched.

  python rl/test_sim_client.py [--sim_python ../.venv/bin/python]
"""
import argparse
import concurrent.futures
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gadget.tasks import TASKS  # pylint: disable=g-import-not-at-top
from sim_client import SimClient  # pylint: disable=g-import-not-at-top


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--sim_python", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), ".venv/bin/python"))
  a = p.parse_args()
  sim = SimClient(os.path.join(os.path.dirname(HERE), "sim_server.py"), python=a.sim_python, window_s=0.5)
  try:
    tasks = TASKS[:6]
    texts = ["```json\n" + json.dumps(t["ref"]) + "\n```" for t in tasks] + ["no design, sorry"]
    goals = [t["id"] for t in tasks] + [tasks[0]["id"]]
    with concurrent.futures.ThreadPoolExecutor(len(texts)) as ex:
      rows = list(ex.map(sim.score, texts, goals))
    for g, r in zip(goals, rows):
      print(g, r["stage"], r["success"], round(r["reward"], 3), (r.get("feedback") or "")[:70])
    stats = sim.reset_stats()
    print("stats", stats)
    assert all(r["success"] == 1.0 for r in rows[:-1]), "reference designs should succeed"
    assert rows[-1]["stage"] == "parse_fail" and rows[-1]["reward"] == 0.0 and rows[-1]["feedback"]
    assert stats["requests"] < len(texts), "concurrent calls were not batched"
    print("OK")
  finally:
    sim.close()


if __name__ == "__main__":
  main()
