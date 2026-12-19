"""E12: Gemini Flash's second turn on the held-out goals, reusing its existing first-turn answers.

  JAX_PLATFORMS=cpu python gemini/flash_turn2.py --turn1 <heldout_gflash.jsonl> --goals data/goals_v2.jsonl \
      --out results/raw/gemini-2026-12-18/flash_turn2.jsonl --cap_usd 6

Each first-turn answer is scored again with the same simulator and reward as Gemma's evals
(gadget/reward.py: scene-copy repair, lenient validation). A failed answer gets the same feedback
text Gemma saw (gadget.reward.feedback) as the next user turn, in a chat of
[prompt, Flash's first answer, feedback]; Flash answers once more and the answer is scored. Same
model and settings as the first turn (gemini-3.8-flash, thinking low, temperature 1).

Vertex AI (global endpoint) with the local gcloud user's access token, used in-process only and
never written or printed. Every call appends a row (tokens, USD) to <out dir>/ledger.jsonl; the run
stops before the ledger would pass --cap_usd with the calls in flight.
"""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gadget.prompt import build_prompt
from gadget.reward import Scorer, feedback

PRICE = {"gemini-3.8-flash": (0.75, 3.75)}  # USD per 1M tokens in / out (thinking billed as out), Vertex global, 2026-12-17

p = argparse.ArgumentParser()
p.add_argument("--turn1", required=True)
p.add_argument("--goals", required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", default="gemini-3.8-flash")
p.add_argument("--thinking", default="low")
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--max_out", type=int, default=12000)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--cap_usd", type=float, default=6.0)
p.add_argument("--project", default=os.environ.get("VERTEX_PROJECT", ""))
p.add_argument("--dry", action="store_true", help="score turn 1 only, no API calls")
a = p.parse_args()

G = {g["id"]: g for g in map(json.loads, open(a.goals))}
rows = [r for r in map(json.loads, open(a.turn1)) if not r.get("meta") and r["task"] in G]
sc = Scorer()
t1 = []
for i in range(0, len(rows), 64):
  ch = rows[i:i + 64]
  t1 += sc([r["text"] for r in ch], [G[r["task"]] for r in ch])
print(f"turn 1 scored: {len(t1)} answers, {sum(s['success'] for s in t1)} successes", file=sys.stderr)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
LEDGER = os.path.join(os.path.dirname(os.path.abspath(a.out)), "ledger.jsonl")
if a.dry:
  print(json.dumps(dict(turn1=len(t1), success=sum(s["success"] for s in t1))))
  sys.exit(0)

from google import genai
from google.genai import types
import google.oauth2.credentials

pin, pout = PRICE[a.model]
worst = (8000 * pin + a.max_out * pout) / 1e6
lock = threading.Lock()
state = {"c": None, "t": 0, "usd": sum(json.loads(l)["usd"] for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0}


def client():
  with lock:
    if state["c"] is None or time.time() - state["t"] > 2400:
      tok = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True).stdout.strip()
      state["c"] = genai.Client(vertexai=True, project=a.project, location="global",
                                credentials=google.oauth2.credentials.Credentials(tok))
      state["t"] = time.time()
    return state["c"]


done = set()
if os.path.exists(a.out):
  done = {(r["task"], r["k"]) for r in map(json.loads, open(a.out))}


def turn2(r, s):
  task = G[r["task"]]
  with lock:
    if state["usd"] + worst * a.workers > a.cap_usd:
      return None
  fb = feedback(s, task)
  contents = [types.Content(role="user", parts=[types.Part(text=build_prompt(task, "base"))]),
              types.Content(role="model", parts=[types.Part(text=r["text"])]),
              types.Content(role="user", parts=[types.Part(text=fb)])]
  t0, err = time.time(), ""
  for attempt in range(4):
    try:
      resp = client().models.generate_content(
          model=a.model, contents=contents,
          config=types.GenerateContentConfig(temperature=a.temp, max_output_tokens=a.max_out,
                                             thinking_config=types.ThinkingConfig(thinking_level=a.thinking)))
      break
    except Exception as e:
      err = f"{type(e).__name__}: {str(e)[:200]}"
      time.sleep(5 * (attempt + 1))
  else:
    return dict(task=r["task"], k=r["k"], error=err)
  u = resp.usage_metadata
  n_in, n_out, n_think = u.prompt_token_count or 0, u.candidates_token_count or 0, u.thoughts_token_count or 0
  usd = (n_in * pin + (n_out + n_think) * pout) / 1e6
  with lock:
    state["usd"] += usd
    with open(LEDGER, "a") as f:
      f.write(json.dumps(dict(time=time.strftime("%H:%M:%S"), model=a.model, task=r["task"], k=r["k"], in_tok=n_in,
                              out_tok=n_out, think_tok=n_think, usd=round(usd, 5), cum_usd=round(state["usd"], 4))) + "\n")
  return dict(task=r["task"], k=r["k"], feedback=fb, text=resp.text or "", n_in=n_in, n_out=n_out, n_think=n_think,
              usd=round(usd, 5), wall_s=round(time.time() - t0, 1))


jobs = [(r, s) for r, s in zip(rows, t1) if not s["success"] and (r["task"], r["k"]) not in done]
print(f"turn 2 calls to make: {len(jobs)} (ledger so far USD {state['usd']:.2f}, cap {a.cap_usd})", file=sys.stderr)
n_ok = 0
with cf.ThreadPoolExecutor(a.workers) as ex:
  for res in ex.map(lambda rs: turn2(*rs), jobs):
    if res is None or "error" in res:
      if res:
        print(f"error {res['task']} k={res['k']}: {res['error']}", file=sys.stderr)
      continue
    n_ok += 1
    with open(a.out, "a") as f:  # raw answer written at once, so a crash loses no paid call
      f.write(json.dumps(res) + "\n")
# score every turn-2 answer on file
raw = [r for r in map(json.loads, open(a.out))] if os.path.exists(a.out) else []
scored = []
for i in range(0, len(raw), 64):
  ch = raw[i:i + 64]
  ss = sc([r["text"] for r in ch], [G[r["task"]] for r in ch])
  scored += [dict(r, t2_stage=s["stage"], t2_success=float(s["success"])) for r, s in zip(ch, ss)]
t1rows = [dict(task=r["task"], k=r["k"], t1_stage=s["stage"], t1_success=float(s["success"])) for r, s in zip(rows, t1)]
base = os.path.splitext(a.out)[0]
with open(base + ".scored.jsonl", "w") as f:
  for r in scored:
    f.write(json.dumps({k: v for k, v in r.items() if k != "text"}) + "\n")
with open(base + ".turn1.jsonl", "w") as f:
  for r in t1rows:
    f.write(json.dumps(r) + "\n")
print(json.dumps(dict(turn2_calls_this_run=n_ok, skipped=len(jobs) - n_ok, turn2_on_file=len(raw), ledger_usd=round(state["usd"], 4))))
