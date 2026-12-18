"""Two-turn GRPO + LoRA for gadget design: Gemma 4 (26B-A4B-it on a TPU v6e-8, or a tiny random
MoE on CPU with --tiny) answers build_prompt(goal) with a JSON design; sim_server.py (Kinetix, its
own venv and process) scores it. If the design does not reach the goal, the simulator's feedback
is the next user turn and the model answers again. The episode's reward is the reward of the
final answer (turn rewards are logged).

Built on Tunix's agentic GRPO learner with the vanilla_v2 rollout engine, as agentic-rl-v5e
rl/train_v5e.py (which this follows where it fits). Needs the gadget-26b Tunix branch
(patches/tunix/).

  python rl/train_gadget.py --model_path <HF dir> --out_dir runs/rl_smoke --num_steps 5
  python rl/train_gadget.py --tiny --out_dir /tmp/rl_tiny --num_steps 2 ...   (CPU test)

Per step, out_dir/steps.jsonl gets timings (rollout / sim / train), rewards, success rates, token
counts and HBM per device; out_dir/episodes.jsonl one line per episode. The LoRA adapter is saved
to out_dir/lora/ at the end.
"""
import argparse
import collections
import json
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.dirname(HERE)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model_path", default="google/gemma-4-26B-A4B-it",
               help="HF checkpoint dir or repo id (repo ids are resolved through the HF cache).")
p.add_argument("--model_config", default="gemma4_26b_a4b_it", help="tunix ModelConfig classmethod.")
p.add_argument("--tiny", action="store_true",
               help="Random tiny Gemma 4 MoE (rl/tiny.py) with the real tokenizer, on CPU.")
p.add_argument("--tiny_heads", type=int, default=16, help="--tiny: query heads (KV heads: half).")
p.add_argument("--cpu_devices", type=int, default=0,
               help="--tiny: number of host CPU devices (default: the mesh size).")
p.add_argument("--goals", default="", help="goals jsonl (task dicts + split); default: the 20 tasks.")
p.add_argument("--split", default="train", help="Goals of this split (families A-C for the 20 tasks).")
p.add_argument("--variant", default="base", choices=["base", "tips", "scaffold"])
p.add_argument("--num_steps", type=int, default=5)
p.add_argument("--goals_per_step", type=int, default=8)
p.add_argument("--num_generations", type=int, default=8)
p.add_argument("--max_turns", type=int, default=2)
p.add_argument("--max_tokens_per_turn", type=int, default=1024)
p.add_argument("--feedback_tokens", type=int, default=256,
               help="Budget per feedback turn (simulator text + chat template) in the episode length.")
p.add_argument("--max_prompt_length", type=int, default=1536, help="The 20 tasks' prompts: 1085-1228 tokens.")
p.add_argument("--thinking", type=int, default=0, help="Gemma 4 thinking mode (0: empty thought channel).")
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--lora_rank", type=int, default=16)
p.add_argument("--lora_alpha", type=float, default=32.0)
p.add_argument("--lora_modules", default=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)",
               help="qwix module_path regex. The routed experts (ragged_dot) get no LoRA from qwix.")
p.add_argument("--expert_lora_rank", type=int, default=0,
               help="> 0: LoRA of this rank on the routed experts too (Tunix patch, gemma4 moe.apply_expert_lora).")
p.add_argument("--expert_lora_alpha", type=float, default=0.0, help="Default: 2 * --expert_lora_rank.")
p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--b1", type=float, default=0.9)
p.add_argument("--b2", type=float, default=0.95)
p.add_argument("--max_grad_norm", type=float, default=1.0)
p.add_argument("--fp32_master", type=int, default=1, help="fp32 copy of the LoRA params in the optimizer.")
p.add_argument("--master", default="fp32", choices=["fp32", "remainder"],
               help="remainder: fp32 master kept as bf16 param + int16 remainder (rl/bf16_remainder.py).")
p.add_argument("--beta", type=float, default=0.0,
               help="KL coefficient; > 0 adds the reference model (the frozen base, shared with the actor).")
p.add_argument("--epsilon", type=float, default=0.2)
p.add_argument("--epsilon_high", type=float, default=0.28)
p.add_argument("--loss_algo", default="grpo", choices=["grpo", "gspo-token"])
p.add_argument("--advantage_estimator", default="grpo")
p.add_argument("--mesh", default="fsdp=1,tp=8",
               help="Actor mesh, e.g. 'fsdp=1,tp=8' (weights shared with the rollout) or 'fsdp=8' "
                    "(experts and weights split over fsdp; the rollout keeps its own tp copy).")
p.add_argument("--rollout_tp", type=int, default=0, help="vanilla_v2 tensor parallelism (default: all devices).")
p.add_argument("--rollout_devices", type=int, default=0,
               help="> 0: disaggregated. The rollout runs on the first N devices (its own weight copy, LoRA-only "
                    "sync); the actor mesh (--mesh) uses the remaining devices.")
p.add_argument("--off_policy_steps", type=int, default=0,
               help="Rollout may run this many policy versions ahead of training (overlap; changes the algorithm).")
p.add_argument("--max_seq_tokens_per_device", type=int, default=0,
               help="> 0: Tunix sequence packing of train/logps batches (removes per-episode padding).")
p.add_argument("--d2d_sync", type=int, default=1,
               help="Reshard weight syncs into a rollout copy on device (no host round trip).")
p.add_argument("--trace_train_step", type=int, default=-1,
               help=">= 0: jax.profiler trace around the actor update of this global step (device tracer on).")
p.add_argument("--remat", default="decoder", choices=["decoder", "block", "none"])
p.add_argument("--flash_block_size", type=int, default=256, help="Train-step splash attention block (TPU).")
p.add_argument("--train_trajectory_micro_batch_size", type=int, default=0,
               help="> 0: train micro-steps of this many episodes (a group can span several).")
p.add_argument("--compute_logps_chunk_size", type=int, default=512)
p.add_argument("--v2_device_size_gib", type=float, default=0.0,
               help="vanilla_v2 KV cache GiB per device (Tunix patch); 0 sizes it from --v2_hbm_utilization.")
p.add_argument("--v2_hbm_utilization", type=float, default=0.6)
p.add_argument("--v2_max_num_seqs", type=int, default=0, help="Default: goals_per_step * num_generations.")
p.add_argument("--v2_max_batched_tokens", type=int, default=4096)
p.add_argument("--v2_chunked_prefill_length", type=int, default=512)
p.add_argument("--v2_page_size", type=int, default=16)
p.add_argument("--v2_num_scheduler_steps", type=int, default=4)
p.add_argument("--max_concurrency", type=int, default=0, help="Default: goals_per_step * num_generations.")
p.add_argument("--episode_timeout", type=float, default=3600.0)
p.add_argument("--sim_python", default=os.path.join(os.path.dirname(PROBE), ".venv", "bin", "python"))
p.add_argument("--sim_window_s", type=float, default=0.25)
p.add_argument("--sim_servers", type=int, default=1, help="Parallel sim_server processes (one shared queue).")
p.add_argument("--sim_cpus_per_server", type=int, default=0,
               help="Pin each sim server to this many cores from the top; 0 = no pinning.")
p.add_argument("--log_prompts", type=int, default=4,
               help="Write the first N second-turn prompts (as sent to the model) to out_dir/prompts.txt.")
p.add_argument("--debug_ref_answer_prob", type=float, default=0.0,
               help="CPU tests only: with this probability the simulator scores the goal's hand-made "
                    "reference design instead of the model's answer, so a random model gets varied rewards "
                    "and nonzero advantages (the trained tokens are still the model's).")
p.add_argument("--out_dir", required=True)
p.add_argument("--ckpt_dir", default="", help="Tunix checkpoint root (local or gs://): LoRA, optimizer and step; "
               "a rerun with the same root resumes from the latest checkpoint, data position included.")
p.add_argument("--save_every", type=int, default=20, help="Checkpoint every N global steps (with --ckpt_dir).")
p.add_argument("--keep_ckpts", type=int, default=3)
p.add_argument("--export_only", type=int, default=0, help="Restore the latest checkpoint in --ckpt_dir, write out_dir/lora, exit.")
p.add_argument("--init_lora", default="", help="adapter dir (adapter.safetensors from sft_gadget.py or a "
               "previous run) to start from; a checkpoint in --ckpt_dir takes precedence.")
p.add_argument("--eval_only", type=int, default=0, help="Roll out and score, no weight updates (lr 0).")
p.add_argument("--eval_skip_train", type=int, default=1,
               help="With --eval_only: skip the (lr 0) actor update entirely, so a step is rollout + scoring only.")
p.add_argument("--dynamic_sampling", type=int, default=0,
               help="Goal selection skips goals whose last group had 8 equal rewards (no GRPO signal) for "
                    "--ds_cooldown steps; at most --ds_max_skips skips per batch so a step never stalls.")
p.add_argument("--ds_cooldown", type=int, default=20)
p.add_argument("--ds_max_skips", type=int, default=32)
p.add_argument("--lr_warmup", type=int, default=0)
p.add_argument("--profile_steps", default="", help="a,b: jax.profiler trace from the end of global step a to "
               "the end of step b (written to <out_dir>/profile).")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

MESH = dict((k, int(v)) for k, v in (kv.split("=") for kv in args.mesh.split(",")))
MESH = {"fsdp": MESH.get("fsdp", 1), "tp": MESH.get("tp", 1)}
N_DEV = MESH["fsdp"] * MESH["tp"]
N_ALL = N_DEV + args.rollout_devices
if args.tiny:  # must precede the first jax import
  os.environ["JAX_PLATFORMS"] = "cpu"
  # Unoptimized CPU codegen: compiles take much less host memory (the test is about wiring, not speed).
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                             f" --xla_force_host_platform_device_count={args.cpu_devices or N_ALL}"
                             " --xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true").strip()
os.makedirs(args.out_dir, exist_ok=True)
sys.path.insert(0, PROBE)
sys.path.insert(0, HERE)

import logging  # pylint: disable=g-import-not-at-top,wrong-import-position
logging.basicConfig(stream=sys.stdout, level=logging.INFO, force=True,
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%H:%M:%S")
from absl import logging as absl_logging  # pylint: disable=g-import-not-at-top,wrong-import-position
absl_logging.use_python_logging()

import jax  # pylint: disable=g-import-not-at-top,wrong-import-position
from jax import numpy as jnp  # pylint: disable=g-import-not-at-top,wrong-import-position
import numpy as np  # pylint: disable=g-import-not-at-top,wrong-import-position
import optax  # pylint: disable=g-import-not-at-top,wrong-import-position
from flax import nnx  # pylint: disable=g-import-not-at-top,wrong-import-position
import qwix  # pylint: disable=g-import-not-at-top,wrong-import-position
import transformers  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.models.gemma4 import model as model_lib  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.models.gemma4 import params_safetensors as params_lib  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.rl import rl_cluster as rl_engine_lib  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.rl.agentic.agentic_grpo_learner import GRPOConfig, GRPOLearner  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.rl.agentic.agents import agent_types, model_agent  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.rl.agentic.environments import base_environment  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.rl.agentic.parser.chat_template_parser import parser as parser_lib  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.rl.rollout import base_rollout  # pylint: disable=g-import-not-at-top,wrong-import-position
from tunix.sft import metrics_logger  # pylint: disable=g-import-not-at-top,wrong-import-position

from gadget.prompt import build_prompt  # pylint: disable=g-import-not-at-top,wrong-import-position
from sim_client import SimClient  # pylint: disable=g-import-not-at-top,wrong-import-position

GiB = 2**30
T0 = time.time()


def log_event(name, **kw):
  rec = {"event": name, "s": round(time.time() - T0, 2), **kw}
  with open(os.path.join(args.out_dir, "events.jsonl"), "a") as f:
    f.write(json.dumps(rec) + "\n")
  print("EVENT", json.dumps(rec), flush=True)


def hbm():
  """Per-device HBM (GiB) in use and peak; None on backends without memory stats (CPU)."""
  used, peak = [], []
  for d in jax.local_devices():
    try:
      s = d.memory_stats() or {}
    except Exception:  # pylint: disable=broad-except
      s = {}
    used.append(round(s["bytes_in_use"] / GiB, 2) if "bytes_in_use" in s else None)
    peak.append(round(s["peak_bytes_in_use"] / GiB, 2) if "peak_bytes_in_use" in s else None)
  return used, peak


def host_rss_gib():
  with open("/proc/self/status") as f:
    for line in f:
      if line.startswith("VmRSS:"):
        return round(int(line.split()[1]) * 1024 / GiB, 2)
  return None


log_event("start", args=vars(args), devices=[str(d) for d in jax.devices()], jax=jax.__version__)

# ====== Goals ======
if args.goals:
  ALL_GOALS = {g["id"]: g for g in map(json.loads, open(args.goals))}
  _splits = set(args.split.split(",")) if args.split else None
  train_ids = [g for g, t in ALL_GOALS.items() if not _splits or t.get("split", "train") in _splits]
else:
  from gadget.tasks import TASKS, TRAIN_FAMILIES, HELDOUT_FAMILIES  # pylint: disable=g-import-not-at-top
  ALL_GOALS = {t["id"]: t for t in TASKS}
  fams = {"train": TRAIN_FAMILIES, "heldout": HELDOUT_FAMILIES}.get(args.split)
  train_ids = [t["id"] for t in TASKS if fams is None or t["family"] in fams]
assert train_ids, f"no goals in split {args.split!r}"


class GoalStats:
  """Per-goal outcome of the most recent finished group (for --dynamic_sampling)."""

  def __init__(self, group_size):
    self.group_size, self.lock = group_size, threading.Lock()
    self.groups = {}       # group_id -> rewards so far
    self.tied_at = {}      # goal -> batch index when its last group tied (all rewards equal)
    self.batch_index = 0
    self.log = collections.Counter()

  def add(self, group_id, goal, reward):
    with self.lock:
      rs = self.groups.setdefault(group_id, [])
      rs.append(reward)
      if len(rs) == self.group_size:
        del self.groups[group_id]
        tied = max(rs) - min(rs) < 1e-6
        self.log["groups"] += 1; self.log["tied"] += tied
        if tied:
          self.tied_at[goal] = self.batch_index
        else:
          self.tied_at.pop(goal, None)

  def cooling(self, goal, cooldown):
    with self.lock:
      t = self.tied_at.get(goal)
      return t is not None and self.batch_index - t < cooldown


class GoalBatches:
  """`num_steps` batches of `goals_per_step` goal ids: shuffled passes over the training goals.
  With `stats` (dynamic sampling) goals whose last group tied are passed over while cooling down; the
  passes are capped per batch, and the batches already trained before a resume are not replayed."""

  def __init__(self, ids, per_step, num_steps, seed, skip=0, stats=None, cooldown=20, max_skips=32):
    self.ids, self.per_step, self.num_steps, self.seed, self.skip = list(ids), per_step, num_steps, seed, skip
    self.stats, self.cooldown, self.max_skips = stats, cooldown, max_skips

  def __iter__(self):
    if self.stats is not None:
      yield from self._dynamic()
      return
    rng, order = random.Random(self.seed), []
    for i in range(self.num_steps):
      batch = []
      while len(batch) < self.per_step:
        if not order:
          order = self.ids[:]
          rng.shuffle(order)
        batch.append(order.pop())
      if i >= self.skip:  # resume: the same order, batches already trained are skipped
        yield {"goal_id": batch}

  def _dynamic(self):
    rng, order = random.Random(self.seed), []
    for i in range(self.skip, self.num_steps):
      batch, skips, passed = [], 0, []
      while len(batch) < self.per_step:
        if not order:
          order = [g for g in self.ids if g not in batch]
          rng.shuffle(order)
        g = order.pop()
        if g in batch:
          continue
        if skips < self.max_skips and self.stats.cooling(g, self.cooldown):
          skips += 1; passed.append(g); continue
        batch.append(g)
      order = passed + order  # passed-over goals stay first in line once they cool down
      with self.stats.lock:
        self.stats.batch_index = i
        self.stats.log["skips"] += skips; self.stats.log["batches"] += 1
      log_event("dynamic_batch", index=i, skips=skips, cooling=sum(self.stats.cooling(g, self.cooldown) for g in self.ids),
                groups=self.stats.log["groups"], tied=self.stats.log["tied"])
      yield {"goal_id": batch}


# ====== Simulator (its own venv, CPU) ======
sim = SimClient(os.path.join(PROBE, "sim_server.py"), python=args.sim_python, goals=args.goals,
                log_path=os.path.join(args.out_dir, "sim_server.log"), window_s=args.sim_window_s,
                n_servers=args.sim_servers, cpus_per_server=args.sim_cpus_per_server)


class Recorder:
  """Episodes as they finish, and the per-step summary when the learner closes a global step."""

  def __init__(self):
    self.lock = threading.Lock()
    self.episodes = {}  # step -> list of episode records
    self.train_s = 0.0
    self.logps_s = 0.0
    self.sync_s = 0.0
    self.step_start = time.time()
    self.step = 0

  def episode(self, rec):
    with self.lock:
      self.episodes.setdefault(rec["step"], []).append(rec)
    with open(os.path.join(args.out_dir, "episodes.jsonl"), "a") as f:
      f.write(json.dumps(rec) + "\n")

  def step_end(self, learner_step_time):
    now = time.time()
    with self.lock:
      eps = self.episodes.pop(self.step, [])
      train_s, logps_s, sync_s = self.train_s, self.logps_s, self.sync_s
      self.train_s = self.logps_s = self.sync_s = 0.0
    simst = sim.reset_stats() or {}
    wall = now - self.step_start
    turns = [t for e in eps for t in e["turns"]]
    mean = lambda xs: round(float(np.mean(xs)), 4) if xs else None  # pylint: disable=unnecessary-lambda-assignment
    used, peak = hbm()
    rec = {
        "step": self.step, "wall_s": round(wall, 2), "learner_step_s": round(learner_step_time, 2),
        "train_s": round(train_s, 2), "logps_s": round(logps_s, 2),
        "sync_s": round(sync_s, 2),  # weight release/restore/sync (inside train_s/rollout_s, not added)
        "rollout_s": round(wall - train_s - logps_s, 2),  # generation + env steps (sim waits included)
        "sim_s": round(simst.get("sim_s", 0.0), 2), "sim_wall_s": round(simst.get("wall_s", 0.0), 2),
        "sim_requests": simst.get("requests"), "sim_texts": simst.get("texts"), "sim_max_batch": simst.get("max_batch"),
        "episodes": len(eps), "turns": len(turns),
        "reward_mean": mean([e["reward"] for e in eps]),
        "reward_turn1_mean": mean([e["turns"][0]["reward"] for e in eps]),
        "success_rate": mean([e["success"] for e in eps]),
        "success_turn1": mean([e["turns"][0]["success"] for e in eps]),
        "second_turn_rate": mean([float(len(e["turns"]) > 1) for e in eps]),
        "mean_tokens_per_turn": mean([t["tokens"] for t in turns]),
        "mean_tokens_per_episode": mean([sum(t["tokens"] for t in e["turns"]) for e in eps]),
        "stages": {s: sum(t["stage"] == s for t in turns) for s in sorted({t["stage"] for t in turns})},
        "hbm_in_use_gib": used, "hbm_peak_gib": peak,
        "hbm_peak_max_gib": max([x for x in peak if x is not None], default=None),
        "host_rss_gib": host_rss_gib(),
    }
    with open(os.path.join(args.out_dir, "steps.jsonl"), "a") as f:
      f.write(json.dumps(rec) + "\n")
    print("STEP", json.dumps(rec), flush=True)
    self.step += 1
    if args.profile_steps:
      pa, pb = map(int, args.profile_steps.split(","))
      try:
        if self.step == pa + 1:
          opts = jax.profiler.ProfileOptions()
          opts.python_tracer_level = 0  # the first trace (host + python, 1 GB) had no TPU device planes
          opts.host_tracer_level = 1
          opts.raise_error_on_start_failure = True
          jax.profiler.start_trace(os.path.join(args.out_dir, "profile"), profiler_options=opts)
          log_event("profile_start", step=self.step)
        elif self.step == pb + 1:
          jax.profiler.stop_trace()
          log_event("profile_stop", step=self.step)
      except Exception as e:  # pylint: disable=broad-except
        log_event("profile_failed", error=str(e)[:300])
    if args.save_every and self.step % args.save_every == 0 and not args.eval_only:
      try:
        save_lora(os.path.join(args.out_dir, f"lora_step{self.step}"))
      except Exception as e:  # pylint: disable=broad-except
        log_event("lora_export_failed", error=str(e)[:300])
    self.step_start = now


recorder = Recorder()
goal_stats = GoalStats(args.num_generations) if args.dynamic_sampling else None
STEP0 = 0  # global step this process starts at (set after a checkpoint restore)


# ====== Agent and environment ======
class GadgetAgent(model_agent.ModelAgent):
  """ModelAgent without the empty system turn (the -it chat template has none by default)."""

  def _init_messages(self, system_prompt):
    self._messages = [{"role": "system", "content": system_prompt}] if system_prompt else []


def _scalar(v):
  if isinstance(v, np.ndarray):
    v = v.reshape(-1)[0]
  return v.item() if isinstance(v, np.generic) else v


DEBUG_RNG = random.Random(args.seed + 1)


class GadgetEnv(base_environment.BaseTaskEnv):
  """Turn 1: the design prompt. A design that fails gets the simulator's feedback as the next user
  turn, up to `max_turns` answers. Reward: 0 for turns that hand back feedback, the simulator's
  reward of the last answer on the final turn (so the episode return is the final answer's reward)."""

  def __init__(self, single_example, *, group_id=None, pair_index=None, max_turns=2, tokenizer=None,
               goals_per_step=1, **kwargs):
    goal_id = str(_scalar(single_example["goal_id"]))
    super().__init__(task={"goal_id": goal_id}, max_steps=max_turns, group_id=group_id,
                     pair_index=pair_index, **kwargs)
    self.goal = ALL_GOALS[goal_id]
    self.max_turns, self.tokenizer = max_turns, tokenizer
    # group_id keeps counting across a checkpoint resume (the learner restores how many examples it
    # consumed), so it already is the global step; adding STEP0 labelled the step-50 resume as 100+.
    self.global_step = (group_id or 0) // goals_per_step
    self.turns = []

  def _initial_observation(self):
    return {"prompts": build_prompt(self.goal, args.variant)}

  def _step_impl(self, action):
    text = action.action if isinstance(action, agent_types.Action) else action
    scored = text
    if args.debug_ref_answer_prob > 0 and self.goal.get("ref") and DEBUG_RNG.random() < args.debug_ref_answer_prob:
      scored = "```json\n" + json.dumps(self.goal["ref"]) + "\n```"
    row = sim.score(scored, self.goal["id"])
    ntok = len(self.tokenizer.encode(text, add_special_tokens=False)) if self.tokenizer else None
    self.turns.append({"reward": float(row["reward"]), "success": float(row["success"]), "stage": row["stage"],
                       "copied": int(row.get("copied", 0)), "tokens": ntok,
                       **({"debug_ref": True} if scored is not text else {})})
    final = bool(row["success"]) or self.step_count >= self.max_turns
    if final:
      if goal_stats is not None:
        goal_stats.add(_scalar(self.extra_kwargs.get("group_id")), self.goal["id"], float(row["reward"]))
      recorder.episode({"step": self.global_step, "group_id": _scalar(self.extra_kwargs.get("group_id")),
                        "pair_index": _scalar(self.extra_kwargs.get("pair_index")), "goal": self.goal["id"],
                        "reward": float(row["reward"]), "success": float(row["success"]), "turns": self.turns})
      return base_environment.EnvStepResult(observation=None, reward=float(row["reward"]), done=True,
                                            info={"turn_rewards": [t["reward"] for t in self.turns]})
    return base_environment.EnvStepResult(observation=row["feedback"], reward=0.0, done=False,
                                          info={"turn1_reward": float(row["reward"])})


class GadgetGRPOLearner(GRPOLearner):
  """Caps each turn's generation at --max_tokens_per_turn (the episode budget spans all turns)."""

  _prompts_logged = 0

  def _model_call(self, chat_lists, env=None, max_generation_steps=None, **kwargs):
    ids = kwargs.get("prompt_token_ids")
    if self._prompts_logged < args.log_prompts and (
        ids is not None or (chat_lists and sum(m.get("role") == "user" for m in chat_lists) > 1)):
      # Later turns arrive as token ids (Tunix tracks the episode's tokens): log what the model sees.
      GadgetGRPOLearner._prompts_logged += 1
      if ids is not None:
        text = tokenizer.decode(np.asarray(ids).reshape(-1).tolist(), skip_special_tokens=False)
      else:
        msgs = [{k: str(_scalar(v)) for k, v in m.items()} for m in chat_lists]
        text = chat_parser.parse(msgs, add_generation_prompt=True, is_first_msg=True)
      with open(os.path.join(args.out_dir, "prompts.txt"), "a") as f:
        f.write(text + "\n" + "=" * 80 + "\n")
    if max_generation_steps is not None:
      max_generation_steps = min(max_generation_steps, args.max_tokens_per_turn)
    else:
      max_generation_steps = args.max_tokens_per_turn
    return super()._model_call(chat_lists, env, max_generation_steps=max_generation_steps, **kwargs)


# ====== Model ======
if args.tiny:
  import tiny  # pylint: disable=g-import-not-at-top
  import huggingface_hub  # pylint: disable=g-import-not-at-top
  tok_dir = args.model_path if os.path.isdir(args.model_path) else huggingface_hub.snapshot_download(
      args.model_path, allow_patterns=["*.json", "tokenizer*", "*.jinja"],
      ignore_patterns=["model.safetensors.index.json"])
  model_dir = tiny.make_tiny_checkpoint(os.path.join(args.out_dir, f"tiny_ckpt_h{args.tiny_heads}"), tok_dir,
                                       num_heads=args.tiny_heads)
  config = tiny.tiny_config(model_lib, num_heads=args.tiny_heads)
else:
  model_dir = args.model_path
  if not os.path.isdir(model_dir):
    import huggingface_hub  # pylint: disable=g-import-not-at-top
    model_dir = huggingface_hub.snapshot_download(model_dir, ignore_patterns=["*.gguf"])
  config = getattr(model_lib.ModelConfig, args.model_config)()
config.remat_config = {"decoder": model_lib.RematConfig.DECODER, "block": model_lib.RematConfig.BLOCK,
                       "none": model_lib.RematConfig.NONE}[args.remat]
config.use_flash_attention = jax.default_backend() == "tpu"
config.flash_attention_block_size = args.flash_block_size  # 256 as agentic-rl-v5e (Tunix default 1024)
config.dtype = jnp.bfloat16

if args.rollout_devices:
  _devs = np.array(jax.devices()[:N_ALL])
  mesh = jax.sharding.Mesh(_devs[args.rollout_devices:].reshape(MESH["fsdp"], MESH["tp"]), ("fsdp", "tp"),
                           axis_types=(jax.sharding.AxisType.Auto,) * 2)
  rollout_mesh = jax.sharding.Mesh(_devs[:args.rollout_devices].reshape(1, args.rollout_devices), ("fsdp", "tp"),
                                   axis_types=(jax.sharding.AxisType.Auto,) * 2)
else:
  mesh = jax.make_mesh((MESH["fsdp"], MESH["tp"]), ("fsdp", "tp"),
                       axis_types=(jax.sharding.AxisType.Auto,) * 2)
  rollout_mesh = mesh
t = time.time()
base = params_lib.create_model_from_safe_tensors(model_dir, config, mesh, dtype=jnp.bfloat16)
log_event("base_loaded", dur_s=round(time.time() - t, 1), hbm_in_use_gib=hbm()[0])

_remat = base.config.remat_config
base.config.remat_config = model_lib.RematConfig.NONE  # qwix's init forward
# qwix's init forward: Tunix's dummy input has batch 2, which an fsdp axis of 4 or 8 cannot split.
_init_input = base.get_model_input()
_bs = max(2, MESH["fsdp"])
_init_input = {k: (jnp.ones((_bs,) + v.shape[1:], v.dtype) if hasattr(v, "shape") else v) for k, v in _init_input.items()}
with mesh:
  actor = qwix.apply_lora_to_model(
      base, qwix.LoraProvider(module_path=args.lora_modules, rank=args.lora_rank, alpha=args.lora_alpha),
      rngs=nnx.Rngs(args.seed), **_init_input)
actor.config.remat_config = _remat
n_moe = 0
if args.expert_lora_rank > 0:
  from tunix.models.gemma4 import moe as moe_lib  # pylint: disable=g-import-not-at-top
  n_moe = moe_lib.apply_expert_lora(actor, args.expert_lora_rank,
                                    args.expert_lora_alpha or 2.0 * args.expert_lora_rank,
                                    rngs=nnx.Rngs(args.seed + 1))
  # The reference (beta > 0) must stay the base model: qwix gave the actor its own modules.
  assert not any(getattr(m, "gating_lora_a", None) is not None
                 for _, m in nnx.iter_modules(base)), "expert LoRA leaked into the base model"
lora_state = nnx.state(actor, nnx.LoRAParam)
n_lora = sum(x.size for x in jax.tree.leaves(lora_state))
lora_paths = sorted({".".join(str(getattr(k, "key", k)) for k in pth[2:-1])
                     for pth, _ in jax.tree_util.tree_flatten_with_path(lora_state)[0]})
log_event("lora_applied", lora_params=int(n_lora), modules=lora_paths, expert_lora_blocks=n_moe,
          hbm_in_use_gib=hbm()[0])
def _lora_key(pth):
  return ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in pth if str(getattr(k, "key", k)) != "value")


if args.init_lora:
  from safetensors import numpy as safe_np  # pylint: disable=g-import-not-at-top
  _src = safe_np.load_file(os.path.join(args.init_lora, "adapter.safetensors"))
  _st = nnx.state(actor, nnx.LoRAParam)
  _flat = jax.tree_util.tree_flatten_with_path(_st)
  _new, _missing = [], []
  for pth, x in _flat[0]:
    k = _lora_key(pth)
    if k in _src:
      assert _src[k].shape == x.shape, (k, _src[k].shape, x.shape)
      _new.append(jax.device_put(jnp.asarray(_src[k], dtype=x.dtype), x.sharding))
    else:
      _missing.append(k); _new.append(x)
  nnx.update(actor, jax.tree_util.tree_unflatten(_flat[1], _new))
  log_event("init_lora", path=args.init_lora, loaded=len(_flat[0]) - len(_missing), missing=_missing[:5],
            unused=len(set(_src) - {_lora_key(p_) for p_, _ in _flat[0]}))
  del _src

# The reference is the frozen base itself: qwix kept its arrays, so actor and reference share them.
reference = base if args.beta > 0 else None

tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
chat_parser = parser_lib.Gemma4ChatTemplateParser(tokenizer, enable_thinking=bool(args.thinking))
EOS = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")]

if args.tiny and args.max_seq_tokens_per_device:
  # CPU test of sequence packing: Gemma 4's eager (non-flash) attention takes a dense mask and ignores the
  # packed rows' segment ids, which only the TPU flash kernel reads. Build the block-causal mask from them.
  from tunix.models.gemma4 import attention as _attn_lib  # pylint: disable=g-import-not-at-top
  _block = _attn_lib.Attention.block

  def _block_with_segments(self, x, segment_pos, cache, attn_mask, kv_shared_cache=None, segment_ids=None, **k):
    if attn_mask is None and segment_ids is not None and cache is None:
      t = segment_ids.shape[1]
      same = segment_ids[:, :, None] == segment_ids[:, None, :]
      attn_mask = same & (segment_ids[:, :, None] != 0) & jnp.tril(jnp.ones((t, t), bool))[None]
    return _block(self, x, segment_pos, cache, attn_mask, kv_shared_cache=kv_shared_cache,
                  segment_ids=segment_ids, **k)
  _attn_lib.Attention.block = _block_with_segments

# ====== RL config ======
n_episodes = args.goals_per_step * args.num_generations
max_response = args.max_turns * args.max_tokens_per_turn + (args.max_turns - 1) * args.feedback_tokens
_lr = 0.0 if args.eval_only else args.lr
_sched = optax.linear_schedule(0.0, _lr, args.lr_warmup) if args.lr_warmup else optax.constant_schedule(_lr)
optimizer = optax.chain(
    optax.clip_by_global_norm(args.max_grad_norm),
    optax.adamw(learning_rate=_sched, b1=args.b1, b2=args.b2, weight_decay=0.0))
if args.master == "remainder":
  import bf16_remainder  # pylint: disable=g-import-not-at-top
  optimizer = bf16_remainder.with_bf16_remainder(optimizer)
elif args.fp32_master:
  import fp32_master  # pylint: disable=g-import-not-at-top
  optimizer = fp32_master.with_fp32_master(optimizer)

R_DEV = args.rollout_devices or N_DEV
rollout_tp = args.rollout_tp or R_DEV
rollout_config = base_rollout.RolloutConfig(
    max_prompt_length=args.max_prompt_length,
    max_tokens_to_generate=max_response,
    kv_cache_size=args.max_prompt_length + max_response + 256,
    temperature=args.temperature, top_p=1.0, top_k=None,
    return_logprobs=True,
    eos_tokens=EOS,
    tensor_parallel_size=rollout_tp, data_parallel_size=R_DEV // rollout_tp,
    rollout_vanilla_v2_server_mode=True,
    rollout_vanilla_v2_hbm_utilization=args.v2_hbm_utilization,
    rollout_vanilla_v2_device_size_gib=args.v2_device_size_gib,
    rollout_vanilla_v2_kv_cache_page_size=args.v2_page_size,
    rollout_vanilla_v2_max_num_seqs=args.v2_max_num_seqs or n_episodes,
    rollout_vanilla_v2_enable_prefix_caching=True,  # turn 2 reuses turn 1's KV
    rollout_vanilla_v2_max_num_batched_tokens=args.v2_max_batched_tokens,
    rollout_vanilla_v2_num_scheduler_steps=args.v2_num_scheduler_steps,
    rollout_vanilla_v2_chunked_prefill_length=args.v2_chunked_prefill_length,
)
training_kwargs = {}
if args.ckpt_dir:
  from orbax.checkpoint import v1 as ocp  # pylint: disable=g-import-not-at-top
  from tunix.sft import checkpoint_options as ckpt_opts  # pylint: disable=g-import-not-at-top
  training_kwargs.update(
      checkpoint_root_directory=args.ckpt_dir,
      checkpointing_options=ckpt_opts.create_checkpointing_options(
          save_decision_policy=ocp.training.save_decision_policies.FixedIntervalPolicy(args.save_every),
          preservation_policy=ocp.training.preservation_policies.LatestN(n=args.keep_ckpts),
          enable_async_checkpointing=True))
if args.max_seq_tokens_per_device:
  training_kwargs.update(max_seq_tokens_per_device=args.max_seq_tokens_per_device)
if args.train_trajectory_micro_batch_size:
  training_kwargs.update(train_trajectory_micro_batch_size=args.train_trajectory_micro_batch_size,
                         num_generations=args.num_generations)
cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh={rl_engine_lib.Role.ACTOR: mesh, rl_engine_lib.Role.REFERENCE: mesh,
                  rl_engine_lib.Role.ROLLOUT: rollout_mesh},
    rollout_engine="vanilla_v2",
    offload_to_cpu=False,
    training_config=rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optimizer,
        eval_every_n_steps=10**9,
        max_steps=args.num_steps,
        mini_batch_size=args.goals_per_step,
        train_micro_batch_size=1,
        compute_logps_micro_batch_size=1,
        compute_logps_chunk_size=args.compute_logps_chunk_size,
        metrics_logging_options=metrics_logger.MetricsLoggerOptions(
            log_dir=os.path.join(args.out_dir, "tensorboard"), flush_every_n_steps=1,
            backend_kwargs={"wandb": None}),
        **training_kwargs,
    ),
    rollout_config=rollout_config,
)
grpo_config = GRPOConfig(
    num_generations=args.num_generations, num_iterations=1,
    max_response_length=max_response,
    beta=args.beta, epsilon=args.epsilon, epsilon_high=args.epsilon_high,
    loss_algo=args.loss_algo, advantage_estimator=args.advantage_estimator,
    loss_agg_mode="sequence-mean-token-mean",
    system_prompt="",
    max_concurrency=args.max_concurrency or n_episodes,
    off_policy_steps=args.off_policy_steps,
    episode_timeout=args.episode_timeout,
)

def shares_arrays():
  """Whether the rollout engine runs the actor's own weight arrays (no second copy)."""
  try:
    a = jax.tree.leaves(nnx.state(rl_engine.actor_trainer.model, nnx.Param))
    r = jax.tree.leaves(nnx.state(rl_engine.rollout.model(), nnx.Param))
    return len(a) == len(r) and all(x is y for x, y in zip(a, r))
  except Exception as e:  # pylint: disable=broad-except
    return f"unknown ({type(e).__name__})"


if args.tiny and args.rollout_devices and not args.d2d_sync:
  # CPU only: Tunix guards host transfers in sync_weights on CPU, and a LoRA copy between disjoint CPU device
  # sets goes through the host (on TPU the guard is off and the copy is device to device).
  import contextlib  # pylint: disable=g-import-not-at-top
  rl_engine_lib.jax = type("_J", (), {k: getattr(jax, k) for k in dir(jax) if not k.startswith("__")})
  rl_engine_lib.jax.transfer_guard_device_to_host = lambda *_: contextlib.nullcontext()
  rl_engine_lib.jax.transfer_guard_host_to_device = lambda *_: contextlib.nullcontext()
# Tunix builds the rollout's own copy (WeightPlacement.SEPARATE: an fsdp actor, or disaggregated devices) from
# each variable's partition-spec metadata, mapped onto the rollout ('dp', 'tp') mesh. Metadata can name an axis
# the dimension cannot be split by there: Gemma 4's 2 global KV heads carry 'tp', fine on the fsdp=8,tp=1 actor
# (tp size 1) but not on a tp=8 rollout. The loaders replicate such axes; do the same for the rollout copy.
from tunix.utils import reshard as _reshard  # pylint: disable=g-import-not-at-top
_get_shardings_on_mesh = _reshard.get_shardings_on_mesh


def _divisible_shardings_on_mesh(state, mesh_, memory_kind):
  shardings = _get_shardings_on_mesh(state, mesh_, memory_kind)

  def fix(sh, x):
    shape = getattr(x, "shape", None)
    if shape is None:
      return sh
    spec = []
    for i, ax in enumerate(sh.spec):
      size = 1
      for n in (ax if isinstance(ax, tuple) else (ax,)):
        if n is not None:
          size *= mesh_.shape[n]
      spec.append(ax if i < len(shape) and shape[i] % size == 0 else None)
    return jax.sharding.NamedSharding(sh.mesh, jax.sharding.PartitionSpec(*spec), memory_kind=sh.memory_kind)
  return jax.tree.map(fix, shardings, state, is_leaf=lambda v: isinstance(v, jax.sharding.NamedSharding))
_reshard.get_shardings_on_mesh = _divisible_shardings_on_mesh


# Weight sync into a rollout copy (vanilla_v2 model_runner.update_params -> reshard.reshard_pytree ->
# jax.device_put). When the source and target shardings differ, device_put takes its slow path, which gathers
# each array through the host: 15-19 s per sync for the LoRA on the 4/4 disaggregated slice. Reshard on device
# first: with the same devices, a jitted identity to the target sharding (collectives on device); with other
# devices of the same count, a jitted identity into the target's layout on the source devices, after which
# device_put sees equal shardings and copies shard by shard device to device.
from tunix.experimental.generate import model_runner as _model_runner  # pylint: disable=g-import-not-at-top


def _to_layout(x, dst):
  if not (isinstance(x, jax.Array) and isinstance(dst, jax.sharding.NamedSharding)):
    return x
  if x.sharding.is_equivalent_to(dst, x.ndim):
    return x
  src_devs, dst_devs = set(x.sharding.device_set), set(dst.device_set)
  if src_devs == dst_devs:
    return jax.jit(lambda y: y, out_shardings=dst)(x)
  if len(src_devs) == len(dst_devs) and isinstance(x.sharding, jax.sharding.NamedSharding):
    src_arr = np.array(list(x.sharding.mesh.devices.flat)).reshape(dst.mesh.devices.shape)
    tmp = jax.sharding.NamedSharding(jax.sharding.Mesh(src_arr, dst.mesh.axis_names), dst.spec,
                                     memory_kind=dst.memory_kind)
    return jax.jit(lambda y: y, out_shardings=tmp)(x)
  return x


class _SyncReshard:
  def __getattr__(self, k):
    return getattr(_reshard, k)

  @staticmethod
  def reshard_pytree(source, target, *a, **k):
    if args.d2d_sync:
      dst = jax.tree.map(lambda t: t.sharding if isinstance(t, jax.Array) else t, target)
      source = jax.tree.map(_to_layout, source, dst)
    return _reshard.reshard_pytree(source, target, *a, **k)
_model_runner.reshard = _SyncReshard()

t = time.time()
rl_engine = rl_engine_lib.RLEngine(actor=actor, reference=reference, tokenizer=tokenizer,
                                   cluster_config=cluster_config)
log_event("rl_engine_ready", dur_s=round(time.time() - t, 1),
          weight_placement=str(getattr(rl_engine, "_weight_placement", None)),
          rollout_shares_actor_arrays=shares_arrays(),
          hbm_in_use_gib=hbm()[0], hbm_peak_gib=hbm()[1])


def _timed(obj, name, attr):
  fn = getattr(obj, name)

  def wrapped(*a, **k):
    t0 = time.time()
    try:
      return fn(*a, **k)
    finally:
      with recorder.lock:
        setattr(recorder, attr, getattr(recorder, attr) + time.time() - t0)
  setattr(obj, name, wrapped)


if args.eval_only and args.eval_skip_train:
  # Eval: the actor update is skipped outright (it ran with lr 0 before and left the adapter bit-identical,
  # but cost ~30 s a step). The step still closes: global_steps advances in the weight sync, not here.
  rl_engine.update_actor = lambda *a, **k: None
if args.trace_train_step >= 0:
  _upd = rl_engine.update_actor

  def _traced_update(*a, **k):
    if int(rl_engine.global_steps) != args.trace_train_step or _traced_update.done:
      return _upd(*a, **k)
    _traced_update.done = True  # one actor update (one group) per run, not every update of the step
    opts = jax.profiler.ProfileOptions()
    opts.python_tracer_level = 0
    opts.host_tracer_level = 2
    opts.device_tracer_level = 1
    opts.raise_error_on_start_failure = True
    log_event("trace_start", step=int(rl_engine.global_steps), thread=threading.current_thread().name)
    try:
      with jax.profiler.trace(os.path.join(args.out_dir, "trace"), profiler_options=opts):
        out = _upd(*a, **k)
        jax.block_until_ready(jax.tree.leaves(nnx.state(rl_engine.actor_trainer.model, nnx.LoRAParam)))
      log_event("trace_stop", step=int(rl_engine.global_steps))
      return out
    except Exception as e:  # pylint: disable=broad-except
      log_event("trace_failed", error=str(e)[:300])
      return _upd(*a, **k)
  _traced_update.done = False
  rl_engine.update_actor = _traced_update
_timed(rl_engine, "update_actor", "train_s")
for _name in ("release_rollout_for_training", "maybe_restore_rollout_for_generation", "sync_weights"):
  if hasattr(rl_engine, _name):
    _timed(rl_engine, _name, "sync_s")
for _name in ("get_ref_per_token_logps", "get_actor_per_token_logps"):
  if hasattr(rl_engine, _name):
    _timed(rl_engine, _name, "logps_s")
_buffer = rl_engine.buffer_metrics_async


def _buffer_metrics(metrics, *a, **k):
  out = _buffer(metrics, *a, **k)
  if isinstance(metrics, dict) and "perf/global_step_time" in metrics:
    recorder.step_end(float(metrics["perf/global_step_time"][0]))
  return out


rl_engine.buffer_metrics_async = _buffer_metrics

learner = GadgetGRPOLearner(
    rl_engine=rl_engine,
    agent_class=GadgetAgent,
    agent_kwargs={},
    env_class=GadgetEnv,
    env_kwargs={"max_turns": args.max_turns, "tokenizer": tokenizer, "goals_per_step": args.goals_per_step},
    algo_config=grpo_config,
    chat_parser=chat_parser,
)


def save_lora(path):
  """The adapter as safetensors (Tunix param paths) + adapter_config.json."""
  from safetensors import numpy as safe_np  # pylint: disable=g-import-not-at-top
  os.makedirs(path, exist_ok=True)
  state = nnx.state(rl_engine.actor_trainer.model, nnx.LoRAParam)
  tensors = {}
  for pth, x in jax.tree_util.tree_flatten_with_path(state)[0]:
    key = ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in pth if str(getattr(k, "key", k)) != "value")
    tensors[key] = np.ascontiguousarray(np.asarray(jax.device_get(x), dtype=np.float32))
  safe_np.save_file(tensors, os.path.join(path, "adapter.safetensors"))
  b_norm = float(np.sqrt(sum(float((v * v).sum()) for k, v in tensors.items() if "lora_b" in k)))
  with open(os.path.join(path, "adapter_config.json"), "w") as f:
    json.dump({"base_model": args.model_path if not args.tiny else "tiny", "rank": args.lora_rank,
               "alpha": args.lora_alpha, "module_path": args.lora_modules,
               "expert_rank": args.expert_lora_rank,
               "expert_alpha": args.expert_lora_alpha or 2.0 * args.expert_lora_rank, "tensors": len(tensors),
               "params": int(sum(v.size for v in tensors.values())), "lora_b_norm": b_norm,
               "train_steps": int(rl_engine.actor_trainer.train_steps)}, f, indent=1)
  return b_norm


STEP0 = int(rl_engine.global_steps)
recorder.step = STEP0
log_event("resume_point", global_step=STEP0, train_steps=int(rl_engine.actor_trainer.train_steps))
if args.export_only:
  b_norm = save_lora(os.path.join(args.out_dir, "lora"))
  log_event("lora_saved", path=os.path.join(args.out_dir, "lora"), lora_b_norm=b_norm, export_only=True)
  sim.close(); sys.stdout.flush(); os._exit(0)

try:
  t = time.time()
  learner.train(GoalBatches(train_ids, args.goals_per_step, args.num_steps, args.seed, skip=STEP0, stats=goal_stats,
                            cooldown=args.ds_cooldown, max_skips=args.ds_max_skips))
  log_event("train_done", dur_s=round(time.time() - t, 1), global_steps=int(rl_engine.global_steps),
            train_steps=int(rl_engine.actor_trainer.train_steps))
  if args.tiny:  # weight-sync check: the rollout's LoRA equals the actor's after the last sync
    try:
      _a = jax.tree.leaves(nnx.state(rl_engine.actor_trainer.model, nnx.LoRAParam))
      _r = jax.tree.leaves(nnx.state(rl_engine.rollout.model(), nnx.LoRAParam))
      _d = max(float(jnp.max(jnp.abs(jnp.asarray(jax.device_get(x), jnp.float32) -
                                     jnp.asarray(jax.device_get(y), jnp.float32)))) for x, y in zip(_a, _r))
      log_event("sync_check", leaves=len(_a), rollout_leaves=len(_r), max_abs_diff=_d)
    except Exception as e:  # pylint: disable=broad-except
      log_event("sync_check", error=str(e)[:300])
  b_norm = save_lora(os.path.join(args.out_dir, "lora"))
  log_event("lora_saved", path=os.path.join(args.out_dir, "lora"), lora_b_norm=b_norm,
            sim_totals=sim.totals)
except BaseException as e:  # keep the failure as data
  log_event("crash", error=f"{type(e).__name__}: {str(e)[:3000]}")
  import traceback  # pylint: disable=g-import-not-at-top
  traceback.print_exc()
  sys.stdout.flush(); sys.stderr.flush()
  sim.close()
  os._exit(1)
sim.close()
sys.stdout.flush()
os._exit(0)  # engine threads may linger
