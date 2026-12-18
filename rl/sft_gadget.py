"""Stage 2: LoRA SFT warm start of Gemma 4 26B-A4B-it on data/sft.jsonl (simulator-checked designs).

Same LoRA as rl/train_gadget.py (modules, rank, alpha) and the same chat formatting as the RL rollout
(Gemma4ChatTemplateParser, thinking off), so the adapter loads into GRPO with --init_lora. Loss only on
the answer tokens (+ the end-of-turn token). Tunix checkpoints (LoRA + optimizer + step) go to --ckpt_dir
(local or gs://); a rerun with the same --ckpt_dir resumes, data order included. The final adapter is
written as <out_dir>/lora/adapter.safetensors (train_gadget.py's key format).

  python rl/sft_gadget.py --data data/sft.jsonl --out_dir ~/gadget/runs/sft1 --ckpt_dir gs://.../ckpt/sft1
"""
import argparse, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.dirname(HERE)
p = argparse.ArgumentParser()
p.add_argument("--model_path", default="google/gemma-4-26B-A4B-it")
p.add_argument("--model_config", default="gemma4_26b_a4b_it")
p.add_argument("--data", default=os.path.join(PROBE, "data", "sft.jsonl"))
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--max_len", type=int, default=2048)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=20)
p.add_argument("--lora_rank", type=int, default=16)
p.add_argument("--lora_alpha", type=float, default=32.0)
p.add_argument("--lora_modules", default=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)")
p.add_argument("--expert_lora_rank", type=int, default=0)
p.add_argument("--expert_lora_alpha", type=float, default=0.0)
p.add_argument("--mesh", default="fsdp=1,tp=8")
p.add_argument("--remat", default="decoder", choices=["decoder", "block", "none"])
p.add_argument("--ckpt_dir", default="")
p.add_argument("--save_every", type=int, default=40)
p.add_argument("--export_at", default="", help="comma list of steps at which to also write lora_step<N>/ adapters")
p.add_argument("--stop_after_export", type=int, default=0)
p.add_argument("--holdout", type=int, default=64, help="pairs kept out for an eval loss")
p.add_argument("--out_dir", required=True)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
sys.path.insert(0, PROBE)

import logging  # pylint: disable=g-import-not-at-top
logging.basicConfig(stream=sys.stdout, level=logging.INFO, force=True,
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%H:%M:%S")
from absl import logging as absl_logging  # pylint: disable=g-import-not-at-top
absl_logging.use_python_logging()
import jax  # pylint: disable=g-import-not-at-top
from jax import numpy as jnp  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top
import optax  # pylint: disable=g-import-not-at-top
from flax import nnx  # pylint: disable=g-import-not-at-top
import qwix  # pylint: disable=g-import-not-at-top
import transformers  # pylint: disable=g-import-not-at-top
from tunix.models.gemma4 import model as model_lib  # pylint: disable=g-import-not-at-top
from tunix.models.gemma4 import params_safetensors as params_lib  # pylint: disable=g-import-not-at-top
from tunix.rl.agentic.parser.chat_template_parser import parser as parser_lib  # pylint: disable=g-import-not-at-top
from tunix.sft import peft_trainer, utils as sft_utils, metrics_logger  # pylint: disable=g-import-not-at-top

GiB = 2**30
T0 = time.time()


def log_event(name, **kw):
  rec = {"event": name, "s": round(time.time() - T0, 2), **kw}
  with open(os.path.join(args.out_dir, "events.jsonl"), "a") as f:
    f.write(json.dumps(rec) + "\n")
  print("EVENT", json.dumps(rec), flush=True)


def hbm_peak():
  out = []
  for d in jax.local_devices():
    s = d.memory_stats() or {}
    out.append(round(s.get("peak_bytes_in_use", 0) / GiB, 2))
  return out


log_event("start", args=vars(args), devices=len(jax.devices()))

# ---- model + LoRA (as train_gadget.py)
MESH = dict((k, int(v)) for k, v in (kv.split("=") for kv in args.mesh.split(",")))
mesh = jax.make_mesh((MESH.get("fsdp", 1), MESH.get("tp", 1)), ("fsdp", "tp"),
                     axis_types=(jax.sharding.AxisType.Auto,) * 2)
model_dir = args.model_path
if not os.path.isdir(model_dir):
  import huggingface_hub  # pylint: disable=g-import-not-at-top
  model_dir = huggingface_hub.snapshot_download(model_dir, ignore_patterns=["*.gguf"])
config = getattr(model_lib.ModelConfig, args.model_config)()
config.remat_config = {"decoder": model_lib.RematConfig.DECODER, "block": model_lib.RematConfig.BLOCK,
                       "none": model_lib.RematConfig.NONE}[args.remat]
config.use_flash_attention = jax.default_backend() == "tpu"
config.flash_attention_block_size = 256
config.dtype = jnp.bfloat16
base = params_lib.create_model_from_safe_tensors(model_dir, config, mesh, dtype=jnp.bfloat16)
_remat = base.config.remat_config
base.config.remat_config = model_lib.RematConfig.NONE
with mesh:
  model = qwix.apply_lora_to_model(
      base, qwix.LoraProvider(module_path=args.lora_modules, rank=args.lora_rank, alpha=args.lora_alpha),
      rngs=nnx.Rngs(args.seed), **base.get_model_input())
model.config.remat_config = _remat
if args.expert_lora_rank > 0:
  from tunix.models.gemma4 import moe as moe_lib  # pylint: disable=g-import-not-at-top
  moe_lib.apply_expert_lora(model, args.expert_lora_rank, args.expert_lora_alpha or 2.0 * args.expert_lora_rank,
                            rngs=nnx.Rngs(args.seed + 1))
log_event("model_ready", hbm_peak_gib=hbm_peak())

# ---- data: same chat formatting as the RL rollout
tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
chat_parser = parser_lib.Gemma4ChatTemplateParser(tokenizer, enable_thinking=False)
END = "<turn|>"
rows = [json.loads(l) for l in open(args.data)]
examples, too_long = [], 0
for r in rows:
  prompt = chat_parser.parse([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, is_first_msg=True)
  p_ids = tokenizer.encode(prompt, add_special_tokens=False)
  a_ids = tokenizer.encode(r["answer"] + END, add_special_tokens=False)
  if len(p_ids) + len(a_ids) > args.max_len:
    too_long += 1
    continue
  examples.append((p_ids, a_ids, r["goal"], r["source"]))
rng = random.Random(args.seed)
rng.shuffle(examples)
held, train = examples[:args.holdout], examples[args.holdout:]
steps_per_epoch = len(train) // args.batch_size
max_steps = int(math.ceil(args.epochs * steps_per_epoch))
log_event("data", pairs=len(rows), used=len(examples), too_long=too_long, train=len(train), holdout=len(held),
          steps_per_epoch=steps_per_epoch, max_steps=max_steps,
          mean_answer_tokens=round(float(np.mean([len(e[1]) for e in examples])), 1),
          mean_prompt_tokens=round(float(np.mean([len(e[0]) for e in examples])), 1))
with open(os.path.join(args.out_dir, "example.txt"), "w") as f:
  f.write(tokenizer.decode(train[0][0] + train[0][1]))


def to_input(batch):
  toks = np.zeros((len(batch), args.max_len), np.int32)
  mask = np.zeros((len(batch), args.max_len), np.int32)
  for i, (p_ids, a_ids, _, _) in enumerate(batch):
    ids = p_ids + a_ids
    toks[i, :len(ids)] = ids
    mask[i, len(p_ids):len(ids)] = 1
  return peft_trainer.TrainingInput(input_tokens=toks, input_mask=mask)


class Batches:
  """Epoch-shuffled batches; deterministic, so a resumed run continues at the same position."""

  def __init__(self, data, n_steps, skip):
    self.data, self.n_steps, self.skip = data, n_steps, skip

  def __iter__(self):
    r, order, i = random.Random(args.seed + 7), [], 0
    for step in range(self.n_steps):
      b = []
      while len(b) < args.batch_size:
        if not order:
          order = list(range(len(self.data))); r.shuffle(order)
        b.append(self.data[order.pop()])
      if step >= self.skip:
        yield to_input(b)


def gen_model_input_fn(x):
  pad = x.input_tokens != 0
  return {"input_tokens": x.input_tokens, "input_mask": x.input_mask,
          "positions": sft_utils.build_positions_from_mask(pad),
          "attention_mask": sft_utils.make_causal_attn_mask(pad)}


def save_adapter(out, steps):
  from safetensors import numpy as safe_np  # pylint: disable=g-import-not-at-top
  os.makedirs(out, exist_ok=True)
  tensors = {}
  for pth, x in jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.LoRAParam))[0]:
    key = ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in pth if str(getattr(k, "key", k)) != "value")
    tensors[key] = np.ascontiguousarray(np.asarray(jax.device_get(x), dtype=np.float32))
  safe_np.save_file(tensors, os.path.join(out, "adapter.safetensors"))
  json.dump({"base_model": args.model_path, "rank": args.lora_rank, "alpha": args.lora_alpha,
             "module_path": args.lora_modules, "expert_rank": args.expert_lora_rank, "sft_steps": int(steps),
             "tensors": len(tensors)}, open(os.path.join(out, "adapter_config.json"), "w"), indent=1)
  return len(tensors)


from tunix.sft import hooks as hooks_lib  # pylint: disable=g-import-not-at-top
EXPORT = {int(x) for x in args.export_at.split(",") if x}


class ExportHook(hooks_lib.TrainingHooks):
  """Writes the adapter after the listed train steps (max_inflight_computations=1 keeps it exact)."""

  def on_train_start(self, t): pass
  def on_train_end(self, t): pass
  def on_train_step_start(self, t): pass
  def on_eval_step_start(self, t): pass
  def on_eval_step_end(self, t, *a, **k): pass
  def load_next_train_batch(self, t): return None

  def on_train_step_end(self, t, *a, **k):
    n = int(t.train_steps)
    if n in EXPORT:
      EXPORT.discard(n)
      log_event("adapter_export", step=n, tensors=save_adapter(os.path.join(args.out_dir, f"lora_step{n}"), n))
      if not EXPORT and args.stop_after_export:
        log_event("stop_after_export", step=n)
        sys.stdout.flush()
        os._exit(0)


sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, args.warmup, max_steps, end_value=args.lr * 0.1)
optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.99, weight_decay=0.0))
tkw = {}
if args.ckpt_dir:
  from orbax.checkpoint import v1 as ocp  # pylint: disable=g-import-not-at-top
  from tunix.sft import checkpoint_options as ckpt_opts  # pylint: disable=g-import-not-at-top
  tkw = dict(checkpoint_root_directory=args.ckpt_dir,
             checkpointing_options=ckpt_opts.create_checkpointing_options(
                 save_decision_policy=ocp.training.save_decision_policies.FixedIntervalPolicy(args.save_every),
                 preservation_policy=ocp.training.preservation_policies.LatestN(n=2),
                 enable_async_checkpointing=True))
tcfg = peft_trainer.TrainingConfig(
    eval_every_n_steps=max(1, steps_per_epoch // 2), max_steps=max_steps,
    metrics_logging_options=metrics_logger.MetricsLoggerOptions(
        log_dir=os.path.join(args.out_dir, "tensorboard"), flush_every_n_steps=1, backend_kwargs={"wandb": None}),
    data_sharding_axis=("fsdp",), max_inflight_computations=1 if EXPORT else 2, **tkw)
with mesh:
  trainer = peft_trainer.PeftTrainer(model, optimizer, tcfg).with_gen_model_input_fn(gen_model_input_fn)
  if EXPORT:
    trainer.with_training_hooks(ExportHook())
  start = int(trainer.train_steps)
  log_event("resume_point", train_steps=start)



  t = time.time()
  eval_batches = [to_input(held[i:i + args.batch_size]) for i in range(0, len(held) - args.batch_size + 1, args.batch_size)]
  trainer.train(Batches(train, max_steps, start), eval_batches)
log_event("train_done", dur_s=round(time.time() - t, 1), train_steps=int(trainer.train_steps), hbm_peak_gib=hbm_peak())

# ---- adapter in train_gadget.py's format
from safetensors import numpy as safe_np  # pylint: disable=g-import-not-at-top
out = os.path.join(args.out_dir, "lora")
os.makedirs(out, exist_ok=True)
tensors = {}
for pth, x in jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.LoRAParam))[0]:
  key = ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in pth if str(getattr(k, "key", k)) != "value")
  tensors[key] = np.ascontiguousarray(np.asarray(jax.device_get(x), dtype=np.float32))
safe_np.save_file(tensors, os.path.join(out, "adapter.safetensors"))
json.dump({"base_model": args.model_path, "rank": args.lora_rank, "alpha": args.lora_alpha,
           "module_path": args.lora_modules, "expert_rank": args.expert_lora_rank, "sft_steps": int(trainer.train_steps),
           "tensors": len(tensors)}, open(os.path.join(out, "adapter_config.json"), "w"), indent=1)
log_event("lora_saved", path=out, tensors=len(tensors))
trainer.close() if hasattr(trainer, "close") else None
sys.stdout.flush()
os._exit(0)
