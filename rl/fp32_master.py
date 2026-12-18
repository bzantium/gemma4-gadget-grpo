"""fp32 master weights for a bf16 LoRA adapter (copied from agentic-rl-v5e rl/fp32_master.py).

qwix gives LoRA params the dtype of the weight they adapt, so a bf16 base gets a bf16 adapter.
At RL learning rates an Adam step is ~lr per element (3e-6 here) while LoRA A's entries are ~1e-2,
where bf16's spacing is ~6e-5: the update rounds to zero and A never moves (E3a, steps 0-10).

`with_fp32_master(tx)` keeps an fp32 copy of the trained params, plus the inner optimizer's state
(Adam moments) in fp32, inside the optimizer state. Each update runs `tx` on the fp32 copy, then
returns the step that moves the bf16 params onto the fp32 copy rounded to bf16. The model itself
stays bf16 everywhere, so the forward, the train step's HBM and the vanilla_v2 rollout that shares
the actor's arrays see exactly the same dtypes as before; only the optimizer state grows (two fp32
moments and one fp32 copy of ~18M LoRA params: ~0.2 GiB). The state also holds the norms of the
last fp32 step for the LoRA A and B leaves, for logging (`update_norms`).
"""
import jax
import jax.numpy as jnp
import optax




def _norm_where(tree, name):
  """Global norm of the leaves whose path contains `name` (the fp32 step, so ||delta A||)."""
  sq = [jnp.sum(jnp.square(x)) for p, x in jax.tree_util.tree_leaves_with_path(tree)
        if name in jax.tree_util.keystr(p)]
  return jnp.sqrt(sum(sq)) if sq else jnp.zeros((), jnp.float32)


def update_norms(optimizer):
  """(||dA||, ||dB||) of the last update, read from an nnx.Optimizer's state, or None."""
  out = {}
  for p, x in jax.tree_util.tree_leaves_with_path(optimizer.opt_state):
    k = jax.tree_util.keystr(p)
    for name in ("lora_a_update_norm", "lora_b_update_norm"):
      if name in k:
        out[name] = float(getattr(x, "value", x))
  return out or None


def with_fp32_master(tx: optax.GradientTransformation) -> optax.GradientTransformation:

  def init(params):
    # Every leaf must be its own buffer: the train step donates the optimizer state, and a buffer
    # shared by two leaves is "donated twice" (the first chip run crashed on two shared zeros).
    master = jax.tree.map(lambda p: jnp.array(p, jnp.float32, copy=True), params)
    return (master, tx.init(master), {"lora_a_update_norm": jnp.zeros((), jnp.float32),
                                      "lora_b_update_norm": jnp.zeros((), jnp.float32)})

  def update(updates, state, params=None):
    if params is None:
      raise ValueError("with_fp32_master needs params")
    master, inner, _ = state
    grads = jax.tree.map(lambda g: jnp.asarray(g, jnp.float32), updates)
    step, inner = tx.update(grads, inner, master)
    stats = {"lora_a_update_norm": _norm_where(step, "lora_a"),
             "lora_b_update_norm": _norm_where(step, "lora_b")}
    master = optax.apply_updates(master, step)
    # An fp32 step: optax.apply_updates / nnx.Optimizer add it to the bf16 params in fp32 and cast
    # back, so the params land on round_bf16(master) (exact up to one fp32 rounding of the sum).
    delta = jax.tree.map(lambda m, p: m - jnp.asarray(p, jnp.float32), master, params)
    return delta, (master, inner, stats)

  return optax.GradientTransformation(init, update)
