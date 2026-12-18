"""Gemini on Vertex AI as a designer: same prompts as Gemma, output in gen.py's format, with a cost ledger.

  python gemini_gen.py --model gemini-3.8-flash --n 10 --out runs/gen_gflash.jsonl
Cap: the run stops before the ledger total passes USD 70 (Gemini) or the MaaS rows pass USD 10.
Auth: the local gcloud user's access token (gcloud auth print-access-token), project $VERTEX_PROJECT,
global endpoint. The token is used in-process only and never written or printed.
Every call appends to runs/gemini_ledger.jsonl (tokens, USD); the run stops before the cap.
"""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gadget.prompt import build_prompt
from gadget.tasks import TASKS

# USD per 1M tokens, Vertex AI global endpoint, Standard, <=200k context (pricing page, 2026-12-17)
PRICE = {"google/gemma-4-26b-a4b-it-maas": (0.15, 0.60), "gemini-3.8-flash": (0.75, 3.75), "gemini-3.1-pro-preview": (2.00, 12.00), "gemini-2.5-flash": (0.30, 2.50)}
LEDGER = os.path.join(os.path.dirname(__file__), "runs", "gemini_ledger.jsonl")
CAPS = {"gemini": 70.0, "maas": 10.0}  # Gemini cap (2026-12-18: USD 70 for all ledger rows, MaaS included) and hosted-Gemma cap

p = argparse.ArgumentParser()
p.add_argument("--model", default="gemini-3.8-flash")
p.add_argument("--n", type=int, default=10)
p.add_argument("--k0", type=int, default=0, help="first sample index (to extend a run)")
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--variant", default="base")
p.add_argument("--tasks", default="")
p.add_argument("--goals", default="", help="goal file (data/goals.jsonl); default: the 20 hand-made tasks")
p.add_argument("--splits", default="", help="comma list of goal splits to use, e.g. train")
p.add_argument("--families", default="")
p.add_argument("--plan", type=int, default=0, help="ask for a short visible plan before the JSON (SFT data)")
p.add_argument("--workers", type=int, default=8)
p.add_argument("--max_out", type=int, default=12000)
p.add_argument("--thinking", default="", help="thinking level: low, medium, high (empty = model default)")
p.add_argument("--out", required=True)
a = p.parse_args()

from google import genai
from google.genai import types
import google.oauth2.credentials

_lock = threading.Lock()
_client = {"c": None, "t": 0}


def client():
    with _lock:
        if _client["c"] is None or time.time() - _client["t"] > 2400:
            tok = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True).stdout.strip()
            creds = google.oauth2.credentials.Credentials(tok)
            _client["c"] = genai.Client(vertexai=True, project=os.environ["VERTEX_PROJECT"], location="global", credentials=creds)
            _client["t"] = time.time()
        return _client["c"]


def kind(m):
    return "maas" if m.endswith("-maas") else "gemini"


def spent(k=None):
    if not os.path.exists(LEDGER):
        return 0.0
    rows = [json.loads(l) for l in open(LEDGER)]
    return sum(r["usd"] for r in rows if k is None or kind(r["model"]) == k)


pin, pout = PRICE[a.model]
worst = (3000 * pin + a.max_out * pout) / 1e6


def call(task, k):
    with _lock:
        used = spent() if kind(a.model) == "gemini" else spent("maas")
        if used + worst * a.workers > CAPS[kind(a.model)]:
            return None
    prompt = build_prompt(task, a.variant) + (PLAN if a.plan else "")
    t0 = time.time()
    if a.model.endswith("-maas"):
        return call_openai(task, k, prompt, t0)
    for attempt in range(4):
        try:
            r = client().models.generate_content(
                model=a.model, contents=prompt,
                config=types.GenerateContentConfig(temperature=a.temp, max_output_tokens=a.max_out,
                                                   **({"thinking_config": types.ThinkingConfig(thinking_level=a.thinking)} if a.thinking else {})))
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(5 * (attempt + 1))
    else:
        return dict(task=task["id"], k=k, text="", error=err, n_in=0, n_out=0, finish="error")
    u = r.usage_metadata
    n_in = u.prompt_token_count or 0
    n_resp = u.candidates_token_count or 0
    n_think = u.thoughts_token_count or 0
    usd = (n_in * pin + (n_resp + n_think) * pout) / 1e6
    text = r.text or ""
    fin = str(r.candidates[0].finish_reason) if r.candidates else "none"
    with _lock:
        tot = spent() + usd
        open(LEDGER, "a").write(json.dumps(dict(time=time.strftime("%H:%M:%S"), model=a.model, task=task["id"], k=k,
                                                in_tok=n_in, out_tok=n_resp, think_tok=n_think, usd=round(usd, 5),
                                                cum_usd=round(tot, 4), wall_s=round(time.time() - t0, 1))) + "\n")
    return dict(task=task["id"], k=k, text=text, n_in=n_in, n_out=n_resp + n_think, n_think=n_think, finish=fin,
                wall_s=round(time.time() - t0, 1), usd=round(usd, 5))


def call_openai(task, k, prompt, t0):
    """Vertex AI MaaS (OpenAI-compatible chat completions, global endpoint) for hosted Gemma."""
    import urllib.request
    with _lock:
        if _client.get("tok") is None or time.time() - _client.get("tt", 0) > 2400:
            _client["tok"] = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True).stdout.strip()
            _client["tt"] = time.time()
        tok = _client["tok"]
    u = f"https://aiplatform.googleapis.com/v1/projects/{os.environ['VERTEX_PROJECT']}/locations/global/endpoints/openapi/chat/completions"
    body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": a.temp,
                       "max_tokens": a.max_out}).encode()
    err = ""
    for attempt in range(4):
        try:
            req = urllib.request.Request(u, data=body, headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=600).read())
            break
        except Exception as e:
            err = f"{type(e).__name__}: {(e.read()[:200] if hasattr(e, 'read') else str(e)[:200])}"
            time.sleep(5 * (attempt + 1))
    else:
        return dict(task=task["id"], k=k, text="", error=err, n_in=0, n_out=0, finish="error")
    n_in = d["usage"]["prompt_tokens"]; n_out = d["usage"]["completion_tokens"]
    usd = (n_in * pin + n_out * pout) / 1e6
    ch = d["choices"][0]
    with _lock:
        tot = spent() + usd
        open(LEDGER, "a").write(json.dumps(dict(time=time.strftime("%H:%M:%S"), model=a.model, task=task["id"], k=k,
                                                in_tok=n_in, out_tok=n_out, think_tok=0, usd=round(usd, 5),
                                                cum_usd=round(tot, 4), wall_s=round(time.time() - t0, 1))) + "\n")
    return dict(task=task["id"], k=k, text=ch["message"].get("content") or "", n_in=n_in, n_out=n_out, n_think=0,
                finish=ch.get("finish_reason"), wall_s=round(time.time() - t0, 1), usd=round(usd, 5))


PLAN = ("\nBefore the JSON, explain your plan in two to four short sentences with the key numbers "
        "(where things start, where they must go, which angle or direction makes that happen).")
GOALS = [json.loads(l) for l in open(a.goals)] if a.goals else TASKS
sel = a.tasks.split(",") if a.tasks else None
spl = a.splits.split(",") if a.splits else None
fam = a.families.split(",") if a.families else None
GOALS = [t for t in GOALS if (not sel or t["id"] in sel) and (not spl or t.get("split") in spl) and (not fam or t["family"] in fam)]
jobs = [(t, k) for k in range(a.k0, a.k0 + a.n) for t in GOALS]
if os.path.exists(a.out):  # resume: skip (goal, k) already answered in the output file
    done = set()
    for l in open(a.out, "rb"):
        try:
            r = json.loads(l.replace(b"\x00", b""))
        except ValueError:
            continue
        if not r.get("meta") and r.get("text"):
            done.add((r["task"], r["k"]))
    jobs = [(t, k) for t, k in jobs if (t["id"], k) not in done]
    print(f"resume: {len(done)} done, {len(jobs)} to go", file=sys.stderr)
t0 = time.time(); rows = []
with cf.ThreadPoolExecutor(a.workers) as ex:
    for res in ex.map(lambda tk: call(*tk), jobs):
        if res is None:
            continue
        rows.append(res)
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
skipped = len(jobs) - len(rows)
meta = dict(meta=True, model=a.model, goals=a.goals, splits=a.splits, plan=a.plan, thinking=a.thinking or "default", variant=a.variant, n=a.n, temp=a.temp, completions=len(rows), skipped_for_cap=skipped,
            wall_s=round(time.time() - t0, 1), usd=round(sum(r.get("usd", 0) for r in rows), 4), ledger_total=round(spent(), 4),
            mean_out_tokens=round(sum(r["n_out"] for r in rows) / max(1, len(rows)), 1),
            mean_think_tokens=round(sum(r.get("n_think", 0) for r in rows) / max(1, len(rows)), 1))
with open(a.out, "a") as f:
    f.write(json.dumps(meta) + "\n")
print(json.dumps(meta))
