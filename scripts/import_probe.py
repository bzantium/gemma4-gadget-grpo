"""Copy the experiment's code, data and run outputs from the working folder (the "probe") into this
repo, with private strings scrubbed and a provenance file. The probe is never changed.

  python scripts/import_probe.py <probe dir> [--runs eval_grpo1s50_heldout ...]

Writes:
  results/raw/v6e8-2026-12-18/<run>/{episodes,steps,events}.jsonl   (Gemma runs on the v6e-8)
  results/raw/gemini-2026-12-18/flash_turn1.jsonl                     (Gemini Flash first turns)
  results/raw/PROVENANCE.md                                           (where each file came from)
Code and data copies (gadget/, rl/, sim_server.py, data/, patches/, builders/) are listed in
PROVENANCE.md too. Private strings (home paths, the GCS bucket and project, VM host names) are
replaced by placeholders in every copied text file.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Generic patterns here; the private names (bucket, project, VM names) live in an untracked
# .scrub.json ([[regex, replacement], ...]) so they never enter the repo.
SCRUB = [(re.compile(r"/home/[a-z0-9_]+/"), "~/"), (re.compile(r"t1v-n-[0-9a-f]+-w-\d+"), "<tpu-vm>")]
# The probe's script names, rewritten to where the scripts live in this repo.
SCRUB += [(re.compile(re.escape(o)), n) for o, n in [
    ("scripts/vm26b_setup.sh", "scripts/vm/setup.sh"), ("scripts/vm26b_sft.sh", "scripts/vm/sft.sh"),
    ("scripts/vm26b_queue.sh", "scripts/vm/grpo.sh"), ("scripts/vm26b_grpo2.sh", "scripts/vm/grpo2.sh"),
    ("scripts/vm26b_ckpt_eval.sh", "scripts/vm/ckpt_eval.sh"),
    ("python3 build_goals_v3.py", "python3 builders/build_goals_v3.py")]]
_private = os.path.join(ROOT, ".scrub.json")
if os.path.exists(_private):
  SCRUB += [(re.compile(p), r) for p, r in json.load(open(_private))]
else:
  print("warning: no .scrub.json; private names are not scrubbed", file=sys.stderr)
RUNS = ["eval_base_heldout", "eval_sft2s50_heldout", "eval_sft2s100_heldout", "eval_sft2_heldout",
        "eval_grpo1s50_heldout", "eval_grpo1s100_heldout", "eval_grpo1s100_fast", "eval_grpo2s30_heldout",
        "eval_grpo2s50_heldout", "eval_grpo2s60_heldout", "grpo1", "grpo2", "sft2r"]
CODE = {  # destination -> source, relative to the probe
    "gadget": "gadget", "sim_server.py": "sim_server.py",
    "rl/train_gadget.py": "rl/train_gadget.py", "rl/sft_gadget.py": "rl/sft_gadget.py",
    "rl/sim_client.py": "rl/sim_client.py", "rl/tiny.py": "rl/tiny.py",
    "rl/bf16_remainder.py": "rl/bf16_remainder.py", "rl/fp32_master.py": "rl/fp32_master.py",
    "rl/requirements-tunix.txt": "rl/requirements-tunix.txt",
    "rl/test_sim_client.py": "rl/test_sim_client.py", "rl/test_sim_parallel.py": "rl/test_sim_parallel.py",
    "rl/test_bf16_remainder.py": "rl/test_bf16_remainder.py", "rl/test_tiny_e2e.sh": "rl/test_tiny_e2e.sh",
    "builders/make_goals.py": "make_goals.py", "builders/make_hard_goals.py": "make_hard_goals.py",
    "builders/build_goals_v3.py": "build_goals_v3.py", "builders/build_sft.py": "build_sft.py",
    "builders/search.py": "search.py", "gemini/gemini_gen.py": "gemini_gen.py",
    "analysis/heldout_table.py": "analysis/heldout_table.py", "analysis/grpo_curve.py": "analysis/grpo_curve.py",
    "data/goals_v2.jsonl": "data/goals_v2.jsonl", "data/goals_v3.jsonl": "data/goals_v3.jsonl",
    "data/sft_v2.jsonl": "data/sft_v2.jsonl", "patches/tunix": "patches/tunix",
    "scripts/vm/setup.sh": "scripts/vm26b_setup.sh", "scripts/vm/sft.sh": "scripts/vm26b_sft.sh",
    "scripts/vm/grpo.sh": "scripts/vm26b_queue.sh", "scripts/vm/grpo2.sh": "scripts/vm26b_grpo2.sh",
    "scripts/vm/ckpt_eval.sh": "scripts/vm26b_ckpt_eval.sh",
}
TEXT = (".py", ".sh", ".txt", ".jsonl", ".json", ".patch", ".md", ".log")


def scrub(text):
  for pat, rep in SCRUB:
    text = pat.sub(rep, text)
  return text


def copy(src, dst):
  os.makedirs(os.path.dirname(dst), exist_ok=True)
  if src.endswith(TEXT):
    with open(src, errors="surrogateescape") as f:
      data = scrub(f.read())
    with open(dst, "w", errors="surrogateescape") as f:
      f.write(data)
  else:
    shutil.copy2(src, dst)


def sha(path):
  return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("probe")
  p.add_argument("--runs", nargs="*", default=RUNS)
  a = p.parse_args()
  P = os.path.abspath(a.probe)
  git = subprocess.run(["git", "-C", P, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
  lines = ["# Provenance", "",
           f"Copied from the working folder (probe) at its commit `{git}` by `scripts/import_probe.py`;",
           "private strings scrubbed (home paths, bucket, project, VM names). The v6e-8 runs were mirrored",
           "from the VM to the GCS bucket and from there to the probe; adapters, checkpoints and",
           "TensorBoard logs stay in the bucket. sha256 prefixes are of the copies in this repo.", "",
           "| file in this repo | source in the probe | sha256 |", "|---|---|---|"]
  for dst, src in CODE.items():
    s = os.path.join(P, src)
    if os.path.isdir(s):
      for dirpath, _, files in os.walk(s):
        for fn in sorted(files):
          if "__pycache__" in dirpath or fn.endswith(".pyc"):
            continue
          rel = os.path.relpath(os.path.join(dirpath, fn), s)
          d = os.path.join(ROOT, dst, rel)
          copy(os.path.join(dirpath, fn), d)
          lines.append(f"| {os.path.join(dst, rel)} | {os.path.join(src, rel)} | {sha(d)} |")
    else:
      d = os.path.join(ROOT, dst)
      copy(s, d)
      lines.append(f"| {dst} | {src} | {sha(d)} |")
  for run in a.runs:
    for fn in ("episodes.jsonl", "steps.jsonl", "events.jsonl", "example.txt"):
      s = os.path.join(P, "runs/vm", run, fn)
      if os.path.exists(s):
        d = os.path.join(ROOT, "results/raw/v6e8-2026-12-18", run, fn)
        copy(s, d)
        lines.append(f"| {os.path.relpath(d, ROOT)} | runs/vm/{run}/{fn} | {sha(d)} |")
  for src, dst in (("runs/heldout_gflash.jsonl", "results/raw/gemini-2026-12-18/flash_turn1.jsonl"),
                   ("runs/heldout_gflash.heldout.json", "results/raw/gemini-2026-12-18/flash_turn1.heldout.json")):
    d = os.path.join(ROOT, dst)
    copy(os.path.join(P, src), d)
    lines.append(f"| {dst} | {src} | {sha(d)} |")
  lines += ["", "## Made in this repo, not copied", "",
            "| file | made by |", "|---|---|",
            "| results/raw/gemini-2026-12-18/flash_turn1.scored.jsonl | `gemini/score_turn1.py` on flash_turn1.jsonl with data/goals_v2.jsonl (CPU Kinetix, same scorer as the Gemma evals) |",
            "| results/raw/gemini-2026-12-18/e12_cancelled/ | `gemini/flash_turn2.py`, stopped when the owner cancelled E12 (see its README) |",
            "| results/raw/render/picked_dense.json | `DENSE=1 ONLY=<episodes> analysis/geometry_dump.py` on the GRPO step 50 eval's Tunix trajectory logs (from the bucket; not in the repo), every 5th simulator step, for the rollout figure and the cover. A full pass over all 576 logs (7 MB, kept out of git) re-simulated 74.1% (near) and 18.1% (C), as in the eval |",
            "| results/probe/*.txt | the scripts next to them, on the probe folder (Phase 1 checks) |",
            "| results/*.tsv, docs/results.md AUTO blocks | `analysis/summary.py` |"]
  with open(os.path.join(ROOT, "results/raw/PROVENANCE.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
  print(f"copied {len(lines) - 8} files from probe {git}")


if __name__ == "__main__":
  main()
