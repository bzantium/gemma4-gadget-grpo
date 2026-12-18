"""A tiny random Gemma 4 MoE checkpoint in the Hugging Face layout of google/gemma-4-26B-A4B-it.

Same structure as the 26B-A4B (dense MLP + routed experts in every layer, k_eq_v global attention,
2 global KV heads, real 262k vocabulary so the real tokenizer and chat template work), tiny widths.
The checkpoint is written like the real one (Gemma4ForConditionalGeneration keys, plus a stray
vision key the text-only loader must skip), so `--tiny` runs the same loading path as the 26B run.

  python rl/tiny.py --out /tmp/tiny_ckpt --tokenizer google/gemma-4-26B-A4B-it
"""
import argparse
import dataclasses
import json
import os
import shutil

import numpy as np


def tiny_config(model_lib, num_layers=2, num_heads=16):
  """Tiny Gemma 4 MoE. With the default 16 heads (8 KV heads), heads and experts divide by 8, so an
  8-device tp or fsdp mesh shards them; fewer heads cut the CPU attention memory of the train step."""
  base = model_lib.ModelConfig.gemma4_26b_a4b()
  return dataclasses.replace(
      base,
      num_layers=num_layers,
      embed_dim=64,
      hidden_dim=64,
      moe_dense_hidden_dim=64,
      num_heads=num_heads,
      head_dim=16,
      num_kv_heads=num_heads // 2,
      num_global_kv_heads=2,
      global_key_size=32,
      sliding_window_size=64,
      num_experts=8,
      expert_dim=32,
      num_experts_per_tok=2,
      attention_pattern=(model_lib.AttentionType.LOCAL_SLIDING, model_lib.AttentionType.GLOBAL),
      vision_encoder=None,
      audio_encoder=None,
  )


def hf_text_config(cfg):
  """config.json text_config fields matching `cfg` (the subset the loaders and our script read)."""
  return dict(
      model_type="gemma4_text", num_hidden_layers=cfg.num_layers, hidden_size=cfg.embed_dim,
      intermediate_size=cfg.hidden_dim, num_attention_heads=cfg.num_heads, head_dim=cfg.head_dim,
      num_key_value_heads=cfg.num_kv_heads, num_global_key_value_heads=cfg.num_global_kv_heads,
      global_head_dim=cfg.global_key_size, sliding_window=cfg.sliding_window_size,
      num_experts=cfg.num_experts, moe_intermediate_size=cfg.expert_dim, top_k_experts=cfg.num_experts_per_tok,
      enable_moe_block=True, attention_k_eq_v=cfg.k_eq_v_global, vocab_size=cfg.num_embed,
      final_logit_softcapping=cfg.final_logit_softcap, tie_word_embeddings=True,
      layer_types=["full_attention" if cfg.attention_pattern[i % len(cfg.attention_pattern)].name == "GLOBAL"
                   else "sliding_attention" for i in range(cfg.num_layers)])


def make_tiny_checkpoint(out_dir, tokenizer_dir, seed=0, num_layers=2, num_heads=16):
  """Writes model.safetensors + config.json + the tokenizer files to `out_dir`; returns `out_dir`."""
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from safetensors import numpy as safe_np
  from tunix.models.gemma4 import model as model_lib
  from tunix.models.gemma4 import params_safetensors as params_lib

  if os.path.exists(os.path.join(out_dir, "model.safetensors")):
    return out_dir
  os.makedirs(out_dir, exist_ok=True)
  cfg = dataclasses.replace(tiny_config(model_lib, num_layers, num_heads), dtype=jnp.float32,
                            param_dtype=jnp.float32)
  model = model_lib.Gemma4(cfg, rngs=nnx.Rngs(seed))
  # Gemma4 zero-initialises some kernels (FeedForward): give every weight random values so the
  # export/load round trip and the forward pass see non-trivial tensors.
  rng = np.random.default_rng(seed)
  state = nnx.state(model, nnx.Param)
  def rand(x):
    if x.ndim == 1:  # norm scales, skip scale, per-expert scale
      return jnp.asarray(1.0 + 0.02 * rng.standard_normal(x.shape), x.dtype)
    return jnp.asarray(0.05 * rng.standard_normal(x.shape), x.dtype)
  nnx.update(model, jax.tree.map(rand, state))
  hf = params_lib.export_to_hf_state_dict(model, cfg, hf_variant=params_lib.HfVariant.CONDITIONAL_GENERATION)
  tensors = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float32)) for k, v in hf.items()}
  tensors["model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight"] = np.ones((1, 1), np.float32)
  safe_np.save_file(tensors, os.path.join(out_dir, "model.safetensors"))
  with open(os.path.join(out_dir, "config.json"), "w") as f:
    json.dump({"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
               "tiny": True, "text_config": hf_text_config(cfg)}, f, indent=1)
  for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
               "special_tokens_map.json", "tokenizer.model"):
    src = os.path.join(tokenizer_dir, name)
    if os.path.exists(src):
      shutil.copy(src, os.path.join(out_dir, name))
  return out_dir


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--out", required=True)
  p.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
  p.add_argument("--num_layers", type=int, default=2)
  p.add_argument("--num_heads", type=int, default=16)
  a = p.parse_args()
  tok_dir = a.tokenizer
  if not os.path.isdir(tok_dir):
    import huggingface_hub
    tok_dir = huggingface_hub.snapshot_download(
        tok_dir, allow_patterns=["*.json", "tokenizer*", "*.jinja"], ignore_patterns=["model.safetensors.index.json"])
  print(make_tiny_checkpoint(a.out, tok_dir, num_layers=a.num_layers, num_heads=a.num_heads))
